import jax.numpy as jnp
import paramax
from paramax import AbstractUnwrappable
import pytest


def test_positive_real_unwraps_to_array():
    from gpjax.parameters import PositiveReal

    p = PositiveReal(jnp.array(2.0))
    assert isinstance(p, AbstractUnwrappable)
    val = p.unwrap()
    assert isinstance(val, jnp.ndarray)
    assert jnp.allclose(val, jnp.array(2.0), atol=1e-5)


def test_positive_real_preserves_positivity():
    from gpjax.parameters import PositiveReal

    p = PositiveReal(jnp.array(0.01))
    val = p.unwrap()
    assert val > 0


def test_non_negative_real_unwraps():
    from gpjax.parameters import NonNegativeReal

    p = NonNegativeReal(jnp.array(0.5))
    assert isinstance(p, AbstractUnwrappable)
    val = p.unwrap()
    assert jnp.allclose(val, jnp.array(0.5), atol=1e-5)


@pytest.mark.parametrize("name", ["PositiveReal", "NonNegativeReal"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), [1.0, 0.0]])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_positive_parameters_reject_a_value_not_above_zero(name, value, dtype):
    """Softplus stores 0 as -inf, where the gradient is 0, so it cannot train."""
    from gpjax import parameters

    with pytest.raises(ValueError, match="above 0"):
        getattr(parameters, name)(jnp.asarray(value, dtype=dtype))


def test_positive_real_skips_the_check_for_a_tracer():
    import jax

    from gpjax.parameters import PositiveReal

    assert jax.jit(lambda v: PositiveReal(v).unwrap())(jnp.asarray(2.0)) == 2.0


def test_real_unwraps_to_identity():
    from gpjax.parameters import Real

    p = Real(jnp.array(-3.0))
    assert isinstance(p, AbstractUnwrappable)
    val = p.unwrap()
    assert jnp.allclose(val, jnp.array(-3.0))


def test_sigmoid_bounded_unwraps_within_bounds():
    from gpjax.parameters import SigmoidBounded

    p = SigmoidBounded(jnp.array(0.5), low=0.0, high=1.0)
    assert isinstance(p, AbstractUnwrappable)
    val = p.unwrap()
    assert 0.0 <= val <= 1.0
    assert jnp.allclose(val, jnp.array(0.5), atol=1e-5)


def test_sigmoid_bounded_custom_bounds():
    from gpjax.parameters import SigmoidBounded

    p = SigmoidBounded(jnp.array(5.0), low=2.0, high=8.0)
    val = p.unwrap()
    assert 2.0 <= val <= 8.0
    assert jnp.allclose(val, jnp.array(5.0), atol=1e-5)


def test_lower_triangular_unwraps():
    from gpjax.parameters import LowerTriangular

    L = jnp.array([[1.0, 0.0], [0.5, 1.0]])
    p = LowerTriangular(L)
    assert isinstance(p, AbstractUnwrappable)
    val = p.unwrap()
    assert jnp.allclose(val, L, atol=1e-5)


def test_paramax_unwrap_on_module():
    """unwrap() on an eqx.Module containing parameters produces plain arrays."""
    import equinox as eqx

    from gpjax.parameters import PositiveReal, Real

    class Dummy(eqx.Module):
        a: PositiveReal
        b: Real

    m = Dummy(a=PositiveReal(jnp.array(2.0)), b=Real(jnp.array(-1.0)))
    unwrapped = paramax.unwrap(m)
    assert isinstance(unwrapped.a, jnp.ndarray)
    assert isinstance(unwrapped.b, jnp.ndarray)
    assert jnp.allclose(unwrapped.a, jnp.array(2.0), atol=1e-5)
    assert jnp.allclose(unwrapped.b, jnp.array(-1.0))


def test_val_unwraps_nested_wrappers():
    """_val must resolve wrappers nested *inside* a parameter, not just the outer node.

    paramax.non_trainable wraps array leaves, so freezing a parameter yields e.g.
    PositiveReal(_unconstrained=NonTrainable(...)). A single .unwrap() call would
    feed the NonTrainable object straight into the softplus bijection of the
    PositiveReal.
    """
    from gpjax.parameters import (
        PositiveReal,
        val,
    )

    p = paramax.non_trainable(PositiveReal(jnp.array(2.0)))
    assert isinstance(p._unconstrained, paramax.NonTrainable)
    assert jnp.equal(val(p), jnp.array(2.0))


def test_lower_triangular_positive_diagonal():
    """LowerTriangular enforces positive diagonal via softplus."""
    from gpjax.parameters import LowerTriangular

    L = jnp.array([[2.0, 0.0], [0.5, 3.0]])
    p = LowerTriangular(L)
    val = p.unwrap()
    assert jnp.allclose(val, L, atol=1e-5)
    assert val[0, 0] > 0
    assert val[1, 1] > 0


@pytest.mark.parametrize(
    ("factory", "storage_field"),
    [
        (
            lambda v: __import__(
                "gpjax.parameters", fromlist=["PositiveReal"]
            ).PositiveReal(v),
            "_unconstrained",
        ),
        (
            lambda v: __import__(
                "gpjax.parameters", fromlist=["NonNegativeReal"]
            ).NonNegativeReal(v),
            "_unconstrained",
        ),
        (lambda v: __import__("gpjax.parameters", fromlist=["Real"]).Real(v), "value"),
        (
            lambda v: __import__(
                "gpjax.parameters", fromlist=["SigmoidBounded"]
            ).SigmoidBounded(v, low=0.0, high=1.0),
            "_unconstrained",
        ),
    ],
)
def test_scalar_parameters_preserve_float32(factory, storage_field):
    """Regression: parameters should preserve float32 inputs (discussion #628)."""
    value = jnp.asarray(0.5, dtype=jnp.float32)
    p = factory(value)
    assert getattr(p, storage_field).dtype == jnp.float32
    assert p.unwrap().dtype == jnp.float32


def test_lower_triangular_preserves_float32():
    """Regression: LowerTriangular preserves float32 inputs (discussion #628).

    Relies on the local dtype-preserving variant of
    SoftplusLowerCholeskyTransform (temporary workaround for numpyro's
    untyped allocations in vec_to_tril_matrix).
    """
    from gpjax.parameters import LowerTriangular

    L = jnp.asarray([[1.0, 0.0], [0.5, 1.0]], dtype=jnp.float32)
    p = LowerTriangular(L)
    assert p._flat.dtype == jnp.float32
    val = p.unwrap()
    assert val.dtype == jnp.float32
    assert jnp.allclose(val, L, atol=1e-5)


def test_coregionalization_matrix():
    """CoregionalizationMatrix produces a PSD matrix."""
    import jax.random as jr

    from gpjax.parameters import CoregionalizationMatrix

    cm = CoregionalizationMatrix(num_outputs=3, rank=2, key=jr.key(0))
    B = cm.B
    assert B.shape == (3, 3)
    # PSD check: all eigenvalues >= 0
    eigvals = jnp.linalg.eigvalsh(B)
    assert jnp.all(eigvals >= -1e-6)


def _random_cholesky(key, shape, dtype):
    import jax.random as jr

    m = shape[-1]
    raw = jr.normal(key, shape, dtype=dtype)
    strictly_lower = jnp.tril(raw, k=-1)
    diag = jnp.abs(jnp.diagonal(raw, axis1=-2, axis2=-1)) + jnp.asarray(
        0.5, dtype=dtype
    )
    return strictly_lower + jnp.expand_dims(diag, axis=-1) * jnp.eye(m, dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("size", [0, 1, 2, 4, 7])
def test_lower_triangular_from_packed_matches_dense(dtype, size):
    """from_packed matches dense construction bit-for-bit and documents the layout."""
    import jax.random as jr
    import numpy as np
    from numpyro.distributions import biject_to, constraints

    from gpjax.parameters import LowerTriangular

    L = _random_cholesky(jr.key(size), (size, size), dtype)
    dense = LowerTriangular(L)

    # Verify the documented layout independently: strictly lower entries in
    # row-major order followed by inverse-softplus diagonal entries.
    row, col = jnp.tril_indices(size, k=-1)
    expected_flat = jnp.concatenate(
        [
            L[row, col],
            biject_to(constraints.softplus_positive).inv(jnp.diag(L)),
        ]
    )

    from_jax = LowerTriangular.from_packed(dense._flat)
    assert isinstance(from_jax, AbstractUnwrappable)
    assert from_jax._flat is dense._flat
    assert from_jax._flat.dtype == dtype
    assert from_jax.unwrap().dtype == dtype
    assert jnp.array_equal(from_jax._flat, dense._flat)
    assert jnp.array_equal(from_jax.unwrap(), dense.unwrap())

    from_doc_layout = LowerTriangular.from_packed(expected_flat)
    atol = 1e-5 if dtype == jnp.float32 else 1e-12
    assert jnp.allclose(from_doc_layout.unwrap(), L, atol=atol)

    from_numpy = LowerTriangular.from_packed(np.asarray(dense._flat))
    assert from_numpy._flat.dtype == dtype
    assert jnp.array_equal(from_numpy.unwrap(), dense.unwrap())


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("batch_shape", [(3,), (2, 2)])
def test_lower_triangular_from_packed_batched(dtype, batch_shape):
    """from_packed preserves leading batch dimensions (e.g. multi-class families)."""
    import jax.random as jr

    from gpjax.parameters import LowerTriangular

    L = _random_cholesky(jr.key(11), (*batch_shape, 4, 4), dtype)
    dense = LowerTriangular(L)
    packed = LowerTriangular.from_packed(dense._flat)

    assert packed._flat.shape == (*batch_shape, 10)
    assert packed._flat.dtype == dtype
    assert packed.unwrap().shape == (*batch_shape, 4, 4)
    assert packed.unwrap().dtype == dtype
    assert jnp.array_equal(packed._flat, dense._flat)
    assert jnp.array_equal(packed.unwrap(), dense.unwrap())


@pytest.mark.parametrize(
    "shape",
    [(2,), (4,), (5,), (7,), (8,), (3, 4)],
)
def test_lower_triangular_from_packed_rejects_non_triangular_length(shape):
    from gpjax.parameters import LowerTriangular

    with pytest.raises(ValueError, match="triangular"):
        LowerTriangular.from_packed(jnp.zeros(shape))


def test_lower_triangular_from_packed_rejects_scalar_and_non_floating():
    from jaxtyping import TypeCheckError

    from gpjax.parameters import LowerTriangular

    with pytest.raises((ValueError, TypeCheckError)):
        LowerTriangular.from_packed(jnp.array(1.0))
    with pytest.raises((ValueError, TypeCheckError)):
        LowerTriangular.from_packed(jnp.array([0, 1, 1]))

    # Exercise the runtime guards directly as well (beartype is dev-only).
    raw_from_packed = getattr(
        LowerTriangular.from_packed.__func__,
        "__wrapped__",
        LowerTriangular.from_packed.__func__,
    )
    with pytest.raises(ValueError, match="at least 1 dimension"):
        raw_from_packed(LowerTriangular, jnp.array(1.0))
    with pytest.raises(ValueError, match="floating-point"):
        raw_from_packed(LowerTriangular, jnp.array([0, 1, 1]))
    with pytest.raises(ValueError, match="floating-point"):
        raw_from_packed(LowerTriangular, jnp.array([True]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("size", [0, 1, 2, 5])
@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 2)])
def test_lower_triangular_identity_matches_dense(dtype, size, batch_shape):
    """LowerTriangular.identity matches dense LowerTriangular(eye) bit-for-bit."""
    from gpjax.parameters import LowerTriangular

    p = LowerTriangular.identity(size, dtype=dtype, batch_shape=batch_shape)
    eye = jnp.broadcast_to(jnp.eye(size, dtype=dtype), (*batch_shape, size, size))
    dense = LowerTriangular(eye)

    assert p._flat.shape == (*batch_shape, size * (size + 1) // 2)
    assert p._flat.dtype == dtype
    assert p.unwrap().dtype == dtype
    assert jnp.array_equal(p._flat, dense._flat)
    assert jnp.array_equal(p.unwrap(), dense.unwrap())
    atol = 1e-6 if dtype == jnp.float32 else 1e-15
    assert jnp.allclose(p.unwrap(), eye, atol=atol)


def test_lower_triangular_identity_default_dtype_respects_x64():
    import jax

    from gpjax.parameters import LowerTriangular

    with jax.enable_x64(False):
        p32 = LowerTriangular.identity(3)
        assert p32._flat.dtype == jnp.float32
        assert p32.unwrap().dtype == jnp.float32

        p_pyfloat = LowerTriangular.identity(3, dtype=float)
        assert p_pyfloat._flat.dtype == jnp.float32
        assert p_pyfloat.unwrap().dtype == jnp.float32

        for explicit_f64 in (jnp.float64, "float64"):
            with pytest.warns(UserWarning, match="float64"):
                p_trunc = LowerTriangular.identity(3, dtype=explicit_f64)
            assert p_trunc._flat.dtype == jnp.float32
            assert p_trunc.unwrap().dtype == jnp.float32

    with jax.enable_x64(True):
        p64 = LowerTriangular.identity(3)
        assert p64._flat.dtype == jnp.float64
        assert p64.unwrap().dtype == jnp.float64


def test_lower_triangular_identity_validation():
    from gpjax.parameters import LowerTriangular

    for bad_size in (-1, -3, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            LowerTriangular.identity(bad_size)

    for bad_batch in ((-1,), (2, -1), (True,)):
        with pytest.raises(ValueError, match="batch_shape"):
            LowerTriangular.identity(3, batch_shape=bad_batch)

    for bad_dtype in (jnp.int32, jnp.complex64, jnp.bool_):
        with pytest.raises(ValueError, match="floating-point"):
            LowerTriangular.identity(3, dtype=bad_dtype)


def test_lower_triangular_from_packed_and_identity_skip_dense_inverse(monkeypatch):
    """Neither from_packed nor identity invokes dense inverse or jnp.eye."""
    import gpjax.parameters as params_mod
    from gpjax.parameters import LowerTriangular

    def fail(*args, **kwargs):
        raise AssertionError("dense matrix path must not be called")

    monkeypatch.setattr(
        type(params_mod._dtype_preserving_lower_cholesky), "_inverse", fail
    )
    monkeypatch.setattr(params_mod.jnp, "eye", fail)

    p_packed = LowerTriangular.from_packed(jnp.zeros(6))
    p_batched = LowerTriangular.from_packed(jnp.zeros((3, 6)))
    p_eye = LowerTriangular.identity(4)
    p_eye_batched = LowerTriangular.identity(4, batch_shape=(3,))

    assert p_packed._flat.shape == (6,)
    assert p_batched._flat.shape == (3, 6)
    assert p_eye._flat.shape == (10,)
    assert p_eye_batched._flat.shape == (3, 10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lower_triangular_packed_jax_transforms(dtype):
    """from_packed and identity work cleanly under jit, grad, vmap, and tree_util."""
    import equinox as eqx
    import jax
    import jax.random as jr
    import jax.tree_util as jtu

    from gpjax.parameters import LowerTriangular

    L = _random_cholesky(jr.key(21), (4, 4), dtype)
    dense = LowerTriangular(L)
    flat = dense._flat

    # jit
    jitted_packed = jax.jit(LowerTriangular.from_packed)(flat)
    assert jnp.array_equal(jitted_packed._flat, dense._flat)
    assert jnp.array_equal(jitted_packed.unwrap(), dense.unwrap())

    jitted_id = jax.jit(lambda: LowerTriangular.identity(4, dtype=dtype))()
    assert jnp.array_equal(
        jitted_id.unwrap(), LowerTriangular(jnp.eye(4, dtype=dtype)).unwrap()
    )

    # grad
    grad_from_packed = jax.grad(
        lambda x: jnp.sum(LowerTriangular.from_packed(x).unwrap() ** 2)
    )(flat)
    grad_dense = eqx.filter_grad(lambda p: jnp.sum(p.unwrap() ** 2))(dense)._flat
    assert grad_from_packed.dtype == dtype
    assert jnp.allclose(grad_from_packed, grad_dense)

    # vmap
    L_batch = _random_cholesky(jr.key(22), (3, 4, 4), dtype)
    dense_batch = LowerTriangular(L_batch)
    vmapped = jax.vmap(LowerTriangular.from_packed)(dense_batch._flat)
    assert jnp.array_equal(vmapped._flat, dense_batch._flat)
    assert jnp.array_equal(vmapped.unwrap(), dense_batch.unwrap())
    vmapped_unwrapped = jax.vmap(lambda x: LowerTriangular.from_packed(x).unwrap())(
        dense_batch._flat
    )
    assert jnp.array_equal(vmapped_unwrapped, dense_batch.unwrap())

    # pytree structure identical to dense-constructed LowerTriangular
    leaves_p, treedef_p = jtu.tree_flatten(LowerTriangular.from_packed(flat))
    leaves_d, treedef_d = jtu.tree_flatten(dense)
    assert treedef_p == treedef_d
    assert len(leaves_p) == 1
    assert jnp.array_equal(leaves_p[0], leaves_d[0])
    rebuilt = jtu.tree_unflatten(treedef_p, leaves_p)
    assert jnp.array_equal(rebuilt.unwrap(), dense.unwrap())


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lower_triangular_packed_serialisation_and_non_trainable(dtype):
    """Packed LowerTriangular round-trips through Equinox serialisation, pickle, and freezing."""
    import io
    import pickle

    import equinox as eqx
    import jax.random as jr

    from gpjax.parameters import LowerTriangular, val

    L = _random_cholesky(jr.key(31), (4, 4), dtype)
    original = LowerTriangular.from_packed(LowerTriangular(L)._flat)

    # Equinox leaf serialisation using identity as skeleton
    buf = io.BytesIO()
    eqx.tree_serialise_leaves(buf, original)
    buf.seek(0)
    skeleton = LowerTriangular.identity(4, dtype=dtype)
    restored = eqx.tree_deserialise_leaves(buf, skeleton)
    assert restored._flat.dtype == dtype
    assert jnp.array_equal(restored._flat, original._flat)
    assert jnp.array_equal(restored.unwrap(), original.unwrap())

    # Pickle round-trip
    unpickled = pickle.loads(pickle.dumps(original))  # nosec B301
    assert jnp.array_equal(unpickled._flat, original._flat)
    assert jnp.array_equal(unpickled.unwrap(), original.unwrap())

    # paramax.non_trainable wrapper compatibility
    frozen = paramax.non_trainable(original)
    assert frozen._matrix_shape() == (4, 4)
    assert jnp.array_equal(val(frozen), original.unwrap())
