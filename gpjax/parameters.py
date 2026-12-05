import functools
import math

import equinox as eqx
import jax
import jax.core
from jax.nn import softplus
import jax.numpy as jnp
import jax.random as jr
from jax.typing import DTypeLike
from jaxtyping import Float
import numpy as np
from numpyro.distributions import biject_to, constraints
from numpyro.distributions.transforms import SoftplusLowerCholeskyTransform
import paramax
from paramax import AbstractUnwrappable

from gpjax.typing import Array

# numpyro's biject_to is a ConstraintRegistry that maps constraints to
# bijective transforms for unconstrained optimisation:
#
#   biject_to(constraints.softplus_positive) -> SoftplusTransform
#   biject_to(constraints.interval(a, b))    -> SigmoidTransform scaled to [a, b]
#   biject_to(constraints.softplus_lower_cholesky)
#       -> SoftplusLowerCholeskyTransform (fill triangular + softplus on diagonal)
#
# Each parameter class stores a constraint and resolves the bijection via
# biject_to(self._constraint).


class _DtypePreservingSoftplusLowerCholeskyTransform(SoftplusLowerCholeskyTransform):
    """Dtype-preserving variant of numpyro's SoftplusLowerCholeskyTransform.

    TEMPORARY WORKAROUND. numpyro's upstream ``__call__`` routes through
    ``vec_to_tril_matrix`` (``numpyro/distributions/util.py``) and
    ``jnp.identity(n)``, both of which allocate arrays without a dtype
    kwarg. That pulls JAX's default float (``float64`` when
    ``jax_enable_x64`` is on) and forces the whole transform to
    ``float64`` regardless of input dtype -- breaking ``float32`` round
    trips via ``lax.scatter_add`` type-mismatch errors.

    This subclass overrides only the forward pass so allocations inherit
    ``x.dtype``. The inverse is already dtype-preserving upstream.

    Remove this class once the upstream allocations accept ``dtype``.
    See https://github.com/QuantClimate/GPJax/discussions/628.
    """

    def __call__(self, x):
        n = round((math.sqrt(1 + 8 * x.shape[-1]) - 1) / 2)
        off_diag = x[..., :-n]
        diag = softplus(x[..., -n:])

        z = jnp.zeros((*off_diag.shape[:-1], n, n), dtype=x.dtype)
        row, col = jnp.tril_indices(n, k=-1)
        z = z.at[..., row, col].set(off_diag)

        return z + jnp.expand_dims(diag, axis=-1) * jnp.eye(n, dtype=x.dtype)


_dtype_preserving_lower_cholesky = _DtypePreservingSoftplusLowerCholeskyTransform()


def _triangular_size(packed_size: int) -> int:
    """Return ``m`` such that ``m * (m + 1) // 2 == packed_size``.

    Args:
        packed_size: Number of packed lower-triangular entries along the last axis.

    Returns:
        The non-negative matrix order ``m``.

    Raises:
        ValueError: If ``packed_size`` is not a triangular number ``m * (m + 1) // 2``.
    """
    if packed_size < 0:
        raise ValueError(
            "Packed length must be a triangular number m * (m + 1) // 2, "
            f"got {packed_size}."
        )
    discriminant = 1 + 8 * packed_size
    root = math.isqrt(discriminant)
    if root * root != discriminant:
        raise ValueError(
            "Packed length must be a triangular number m * (m + 1) // 2, "
            f"got {packed_size}."
        )
    return (root - 1) // 2


@functools.partial(jax.jit, static_argnums=(0, 1, 2))
def _packed_identity(
    size: int,
    batch_shape: tuple[int, ...],
    dtype: jnp.dtype,
) -> jax.Array:
    """Build the packed unconstrained representation of an identity matrix."""
    diag_value = biject_to(constraints.softplus_positive).inv(jnp.ones((), dtype=dtype))
    off_diag = jnp.zeros((*batch_shape, size * (size - 1) // 2), dtype=dtype)
    diag = jnp.full((*batch_shape, size), diag_value, dtype=dtype)
    return jnp.concatenate([off_diag, diag], axis=-1)


def val(x):
    """Return a parameter's constrained value.

    Call this wherever a parameter meets arithmetic. Models are always held in
    their wrapped form -- including the model ``fit`` returns -- so ``val`` is
    the single point at which the constraining bijection is applied.

    Safe to apply to anything: a parameter is resolved to its constrained value
    (recursively, so nested wrappers such as ``paramax.non_trainable`` are
    handled), while a plain array or float is returned unchanged.

    Args:
        x: A parameter, or any value that does not need unwrapping.

    Returns:
        The constrained value of ``x`` if it is a parameter, else ``x`` itself.

    Example:
        >>> import jax.numpy as jnp
        >>> from gpjax.parameters import PositiveReal, val
        >>> float(val(PositiveReal(jnp.array(2.0))))
        2.0
        >>> float(val(jnp.array(2.0)))
        2.0
    """
    return paramax.unwrap(x) if isinstance(x, AbstractUnwrappable) else x


class PositiveReal(AbstractUnwrappable):
    """Strictly positive parameter.

    Stored unconstrained via the inverse of the softplus transform;
    ``unwrap()`` applies softplus to recover the constrained value.

    Raises:
        ValueError: If a concrete value is not above 0. The inverse softplus
            of 0 is -inf, where the gradient is 0, so the parameter cannot
            train; a negative value gives NaN. To hold a fixed zero, use
            ``paramax.non_trainable(jnp.asarray(0.0))``.
    """

    _constraint = constraints.softplus_positive
    _unconstrained: jax.Array

    def __init__(self, value):
        value = jnp.asarray(value)
        # A tracer cannot be checked; NumPy keeps the check out of a jit trace.
        concrete = None if isinstance(value, jax.core.Tracer) else np.asarray(value)
        if concrete is not None and not np.all(concrete > 0):
            raise ValueError(
                f"{type(self).__name__} needs every value above 0; its smallest "
                f"value is {concrete.min()}. Start the parameter above 0, or "
                "freeze a zero with `paramax.non_trainable(jnp.asarray(0.0))`."
            )
        self._unconstrained = biject_to(self._constraint).inv(value)

    def unwrap(self):
        return biject_to(self._constraint)(self._unconstrained)


class NonNegativeReal(PositiveReal):
    """Parameter for a quantity that can be 0, such as a variance or a noise.

    It is the same as ``PositiveReal``: softplus cannot hold a trainable zero,
    so the start value must be above 0. To hold a fixed zero, use
    ``paramax.non_trainable(jnp.asarray(0.0))``.
    """


class Real(AbstractUnwrappable):
    """Unconstrained parameter. unwrap() returns the value unchanged."""

    _constraint = constraints.real
    value: jax.Array

    def __init__(self, value):
        self.value = jnp.asarray(value)

    def unwrap(self):
        return self.value


class SigmoidBounded(AbstractUnwrappable):
    """Parameter bounded to [low, high] via sigmoid bijection."""

    _unconstrained: jax.Array
    low: float = eqx.field(static=True)
    high: float = eqx.field(static=True)

    def __init__(self, value, *, low=0.0, high=1.0):
        value = jnp.asarray(value)
        transform = biject_to(constraints.interval(low, high))
        self._unconstrained = transform.inv(value)
        self.low = low
        self.high = high

    @property
    def _constraint(self):
        return constraints.interval(self.low, self.high)

    def unwrap(self):
        return biject_to(self._constraint)(self._unconstrained)


class LowerTriangular(AbstractUnwrappable):
    r"""Lower-triangular matrix parameter with positive diagonal (Cholesky factor).

    Stored as a flat vector; ``unwrap()`` fills a lower-triangular matrix
    with softplus applied to the diagonal entries.

    To avoid allocating and inverting a dense $m \times m$ matrix, construct
    from packed unconstrained values with :meth:`from_packed` or build an
    identity factor directly with :meth:`identity`.
    """

    _constraint = constraints.softplus_lower_cholesky
    _flat: jax.Array

    def __init__(self, value):
        value = jnp.asarray(value)
        self._flat = _dtype_preserving_lower_cholesky.inv(value)

    @classmethod
    def _from_flat(cls, flat: jax.Array) -> "LowerTriangular":
        instance = object.__new__(cls)
        object.__setattr__(instance, "_flat", flat)
        return instance

    def _matrix_shape(self) -> tuple[int, ...]:
        """Return the unwrapped matrix shape without materialising the dense matrix."""
        flat = val(self._flat)
        size = _triangular_size(flat.shape[-1])
        return (*flat.shape[:-1], size, size)

    @classmethod
    def from_packed(cls, flat: Float[Array, "... P"]) -> "LowerTriangular":
        r"""Build a ``LowerTriangular`` directly from its packed unconstrained values.

        This avoids allocating a dense $m \times m$ matrix or running the
        inverse fill-triangular transform. It is safe under ``jax.jit``,
        ``jax.grad``, and ``jax.vmap``, and preserves the input dtype.

        **Packed layout.** For an $m \times m$ lower-triangular matrix $L$,
        the last axis has length $P = m(m + 1) / 2$:

        - ``flat[..., :-m]`` holds the $m(m - 1) / 2$ strictly lower-triangular
          entries $L_{ij}$ ($i > j$) in row-major order, matching
          ``jnp.tril_indices(m, k=-1)`` (``L[1, 0], L[2, 0], L[2, 1], ...``),
          stored unconstrained.
        - ``flat[..., -m:]`` holds the $m$ diagonal entries on the
          unconstrained inverse-softplus scale,
          ``softplus_inv(L[i, i]) = log(expm1(L[i, i]))`` for
          $i = 0, \dots, m - 1$; ``unwrap()`` applies ``jax.nn.softplus`` to
          recover the strictly positive diagonal.

        Leading batch dimensions ``(*batch, P)`` are supported and unwrap to
        ``(*batch, m, m)``.

        Args:
            flat: Floating-point array of shape ``(*batch, m * (m + 1) // 2)``
                with ``ndim >= 1`` and triangular trailing length (for ``m >= 0``).

        Returns:
            A ``LowerTriangular`` parameter storing ``flat`` without copying
            when ``flat`` is already a ``jax.Array``.

        Raises:
            ValueError: If ``flat`` has ``ndim < 1``, a non-floating dtype, or
                a trailing length that is not a triangular number
                ``m * (m + 1) // 2``.

        Example:
            >>> import jax.numpy as jnp
            >>> from gpjax.parameters import LowerTriangular
            >>> diag = jnp.log(jnp.expm1(jnp.array([1.0, 2.0])))
            >>> flat = jnp.concatenate([jnp.array([0.5]), diag])
            >>> p = LowerTriangular.from_packed(flat)
            >>> bool(jnp.allclose(p.unwrap(), jnp.array([[1.0, 0.0], [0.5, 2.0]])))
            True
        """
        arr = jnp.asarray(flat)
        if arr.ndim < 1:
            raise ValueError(
                f"Packed values must have at least 1 dimension, got shape {arr.shape}."
            )
        if not jnp.issubdtype(arr.dtype, jnp.floating):
            raise ValueError(
                f"Packed values must have a floating-point dtype, got {arr.dtype}."
            )
        _triangular_size(arr.shape[-1])
        return cls._from_flat(arr)

    @classmethod
    def identity(
        cls,
        size: int,
        dtype: DTypeLike | None = None,
        *,
        batch_shape: tuple[int, ...] = (),
    ) -> "LowerTriangular":
        r"""Build a ``LowerTriangular`` representing an identity matrix directly.

        Constructs the packed unconstrained vector directly, with zeros below
        the diagonal and ``softplus_inv(1)`` on the diagonal, without
        allocating a dense $m \times m$ matrix. Safe under ``jax.jit``.

        Args:
            size: Non-negative matrix order $m$.
            dtype: Floating-point dtype for the packed storage. Defaults to
                JAX's active default float dtype (``float64`` when
                ``jax_enable_x64`` is enabled, otherwise ``float32``).
            batch_shape: Optional leading batch dimensions. For example,
                ``batch_shape=(3,)`` builds a parameter that unwraps to shape
                ``(3, size, size)``.

        Returns:
            A ``LowerTriangular`` parameter whose ``unwrap()`` equals
            ``jnp.eye(size, dtype=dtype)`` broadcast to ``(*batch_shape, size, size)``.

        Raises:
            ValueError: If ``size`` is not a non-negative integer,
                ``batch_shape`` contains negative or non-integer entries, or
                ``dtype`` is not a floating-point dtype.

        Example:
            >>> import jax.numpy as jnp
            >>> from gpjax.parameters import LowerTriangular
            >>> p = LowerTriangular.identity(3)
            >>> bool(jnp.allclose(p.unwrap(), jnp.eye(3)))
            True
        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"size must be a non-negative integer, got {size!r}.")
        if not isinstance(batch_shape, tuple) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
            for dim in batch_shape
        ):
            raise ValueError(
                "batch_shape must be a tuple of non-negative integers, "
                f"got {batch_shape!r}."
            )
        if dtype is None:
            resolved_dtype = jnp.result_type(float)
        else:
            resolved_dtype = jnp.result_type(dtype)
            if not jnp.issubdtype(resolved_dtype, jnp.floating):
                raise ValueError(
                    f"dtype must be a floating-point dtype, got {resolved_dtype}."
                )
        flat = _packed_identity(size, batch_shape, resolved_dtype)
        return cls._from_flat(flat)

    def unwrap(self):
        return _dtype_preserving_lower_cholesky(self._flat)


class CoregionalizationMatrix(eqx.Module):
    """Parameterises a PSD output-correlation matrix B = WW^T + diag(kappa)."""

    num_outputs: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    W: Real
    kappa: PositiveReal

    def __init__(self, num_outputs: int, rank: int, key: jax.Array):
        self.num_outputs = num_outputs
        self.rank = rank
        self.W = Real(jr.normal(key, (num_outputs, rank)) * 0.1)
        self.kappa = PositiveReal(jnp.ones(num_outputs))

    @property
    def B(self) -> jnp.ndarray:
        w = val(self.W)
        k = val(self.kappa)
        return w @ w.T + jnp.diag(k)


__all__ = [
    "CoregionalizationMatrix",
    "LowerTriangular",
    "NonNegativeReal",
    "PositiveReal",
    "Real",
    "SigmoidBounded",
    "val",
]
