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
