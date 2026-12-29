import importlib
import importlib.util
import os
import sys

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest


def _load_distributions():
    """Load gpjax.distributions without triggering the full gpjax.__init__."""
    gpjax_root = os.path.join(os.path.dirname(__file__), "..", "gpjax")

    # Ensure gpjax package exists in sys.modules as a namespace so
    # submodule imports like 'from gpjax.linalg import ...' work.
    if "gpjax" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "gpjax",
            os.path.join(gpjax_root, "__init__.py"),
            submodule_search_locations=[gpjax_root],
        )
        mod = type(sys)("gpjax")
        mod.__path__ = [gpjax_root]
        mod.__package__ = "gpjax"
        mod.__spec__ = spec
        sys.modules["gpjax"] = mod

    # Now import the submodules that distributions.py actually needs.
    importlib.import_module("gpjax.typing")
    importlib.import_module("gpjax.linalg")

    # Finally import distributions itself.
    return importlib.import_module("gpjax.distributions")


_dist_mod = _load_distributions()
GaussianDistribution = _dist_mod.GaussianDistribution


def test_mean():
    mu = jnp.array([1.0, 2.0])
    cov = lx.MatrixLinearOperator(jnp.eye(2))
    d = GaussianDistribution(loc=mu, scale=cov)
    assert jnp.allclose(d.mean, mu)


def test_variance():
    mu = jnp.zeros(3)
    cov = lx.DiagonalLinearOperator(jnp.array([1.0, 4.0, 9.0]))
    d = GaussianDistribution(loc=mu, scale=cov)
    assert jnp.allclose(d.variance, jnp.array([1.0, 4.0, 9.0]))


def test_sample_shape():
    mu = jnp.zeros(2)
    cov = lx.MatrixLinearOperator(jnp.eye(2))
    d = GaussianDistribution(loc=mu, scale=cov)
    samples = d.sample(jax.random.key(0), sample_shape=(10,))
    assert samples.shape == (10, 2)


@pytest.mark.parametrize(
    "sample_shape", [(), (3,), (2, 3), (2, 2), (2, 1, 3), (0, 3), (2, 0)]
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_sample_matches_affine_normal_for_all_sample_axes(sample_shape, dtype):
    mu = jnp.array([1.0, -2.0], dtype=dtype)
    covariance = jnp.array([[2.0, 0.5], [0.5, 1.0]], dtype=dtype)
    distribution = GaussianDistribution(
        loc=mu, scale=lx.MatrixLinearOperator(covariance)
    )
    key = jax.random.key(17)
    white_noise = jax.random.normal(key, shape=(*sample_shape, 2))
    expected = mu + white_noise @ jnp.linalg.cholesky(covariance).T

    for sample in [distribution.sample, jax.jit(distribution.sample, static_argnums=1)]:
        actual = sample(key, sample_shape)
        assert actual.shape == (*sample_shape, 2)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_distribution_keeps_mean_and_variance_through_jit_and_vmap(dtype):
    def make(mean, variance):
        return GaussianDistribution(mean, lx.MatrixLinearOperator(jnp.diag(variance)))

    mean = jnp.array([0.5, -1.0], dtype=dtype)
    variance = jnp.array([2.0, 3.0], dtype=dtype)

    jitted = jax.jit(make)(mean, variance)
    assert jnp.array_equal(jitted.mean, mean)
    assert jnp.array_equal(jitted.variance, variance)

    means, variances = jnp.stack([mean, 2 * mean]), jnp.stack([variance, 2 * variance])
    batched = jax.vmap(make)(means, variances)
    assert jnp.array_equal(jax.vmap(lambda d: d.mean)(batched), means)
    assert jnp.array_equal(jax.vmap(lambda d: d.variance)(batched), variances)


def test_log_prob_standard_normal():
    mu = jnp.zeros(2)
    cov = lx.MatrixLinearOperator(jnp.eye(2))
    d = GaussianDistribution(loc=mu, scale=cov)
    lp = d.log_prob(jnp.zeros(2))
    expected = -0.5 * 2 * jnp.log(2 * jnp.pi)
    assert jnp.allclose(lp, expected, atol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_prob_keeps_diagonal_covariance(monkeypatch, dtype):
    mean = jnp.arange(3, dtype=dtype)
    variance = jnp.array([0.25, 1.0, 4.0], dtype=dtype)
    y = jnp.array([1.0, 0.0, -1.0], dtype=dtype)
    dense = GaussianDistribution(mean, lx.MatrixLinearOperator(jnp.diag(variance)))
    diagonal = GaussianDistribution(mean, lx.DiagonalLinearOperator(variance))

    def fail_as_matrix(self):
        pytest.fail("log_prob materialised a diagonal matrix")

    monkeypatch.setattr(lx.DiagonalLinearOperator, "as_matrix", fail_as_matrix)
    np.testing.assert_allclose(diagonal.log_prob(y), dense.log_prob(y), rtol=1e-6)


@pytest.mark.parametrize("sample_shape", [(), (3,), (2, 3), (0,)])
def test_sample_zero_dimensional_event(sample_shape):
    distribution = GaussianDistribution(
        loc=jnp.zeros(0), scale=lx.MatrixLinearOperator(jnp.eye(0))
    )
    for sample in [distribution.sample, jax.jit(distribution.sample, static_argnums=1)]:
        assert sample(jax.random.key(0), sample_shape).shape == (*sample_shape, 0)


def test_covariance_returns_dense():
    mu = jnp.zeros(2)
    A = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    cov = lx.MatrixLinearOperator(A)
    d = GaussianDistribution(loc=mu, scale=cov)
    assert jnp.allclose(d.covariance(), A)
