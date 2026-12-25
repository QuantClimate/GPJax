from hypothesis import (
    given,
    strategies as st,
)
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from numpyro.distributions import Bernoulli
import pytest
from scipy import stats

from gpjax.distributions import GaussianDistribution
from gpjax.metrics import crps, interval_coverage, pit


def _distribution(mean, variance):
    return GaussianDistribution(mean, lx.DiagonalLinearOperator(variance))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    ("mean", "variance", "target"),
    [(0.0, 1.0, 0.0), (1.5, 4.0, -0.5), (-2.0, 0.25, -1.75)],
)
def test_gaussian_crps_matches_scipy_reference(dtype, mean, variance, target):
    distribution = _distribution(
        jnp.asarray([mean], dtype=dtype), jnp.asarray([variance], dtype=dtype)
    )
    actual = crps(distribution, jnp.asarray([target], dtype=dtype))

    sigma = np.sqrt(variance)
    z = (target - mean) / sigma
    expected = sigma * (
        z * (2.0 * stats.norm.cdf(z) - 1.0)
        + 2.0 * stats.norm.pdf(z)
        - 1.0 / np.sqrt(np.pi)
    )

    np.testing.assert_allclose(actual, [expected], rtol=2e-6, atol=2e-6)
    assert actual.dtype == dtype


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fair", [False, True])
def test_sample_crps_matches_brute_force(dtype, fair):
    samples = jnp.asarray(
        [[-1.0, 2.0], [0.5, 1.0], [2.0, -3.0], [1.5, 0.0]], dtype=dtype
    )
    target = jnp.asarray([0.25, -0.5], dtype=dtype)
    first_term = jnp.mean(jnp.abs(samples - target), axis=0)
    pair_distances = jnp.abs(samples[:, None, :] - samples[None, :, :])
    ensemble_size = samples.shape[0]
    denominator = ensemble_size * (ensemble_size - 1) if fair else ensemble_size**2
    expected = first_term - jnp.sum(pair_distances, axis=(0, 1)) / (2 * denominator)

    actual = crps(samples, target, fair=fair)

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert actual.dtype == dtype


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_sample_crps_accepts_another_sample_axis_and_column_target(dtype):
    samples = jnp.asarray([[-1.0, 0.5, 2.0, 1.5], [2.0, 1.0, -3.0, 0.0]], dtype=dtype)
    target = jnp.asarray([[0.25], [-0.5]], dtype=dtype)

    actual = crps(samples, target, sample_axis=1)
    expected = crps(jnp.moveaxis(samples, 1, 0), target[:, 0])

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@given(
    mean=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False),
    sigma=st.floats(min_value=0.25, max_value=3.0, allow_nan=False),
    target=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
)
def test_sample_crps_agrees_with_gaussian_crps_within_monte_carlo_error(
    dtype, mean, sigma, target
):
    samples = mean + sigma * jax.random.normal(
        jax.random.key(71), shape=(16_384,), dtype=dtype
    )
    distribution = _distribution(
        jnp.asarray([mean], dtype=dtype), jnp.asarray([sigma**2], dtype=dtype)
    )

    sample_score = crps(samples, jnp.asarray(target, dtype=dtype), fair=True)
    exact_score = crps(distribution, jnp.asarray([target], dtype=dtype))[0]

    np.testing.assert_allclose(sample_score, exact_score, atol=0.03 + 0.02 * sigma)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pit_is_uniform_for_calibrated_gaussian_data(dtype):
    size = 5_000
    observations = jax.random.normal(jax.random.key(12), (size,), dtype=dtype)
    distribution = _distribution(
        jnp.zeros(size, dtype=dtype), jnp.ones(size, dtype=dtype)
    )

    values = np.asarray(pit(distribution, observations))

    assert stats.kstest(values, "uniform").pvalue > 0.01


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_interval_coverage_is_near_level_for_calibrated_data(dtype):
    size = 5_000
    observations = jax.random.normal(jax.random.key(24), (size,), dtype=dtype)
    distribution = _distribution(
        jnp.zeros(size, dtype=dtype), jnp.ones(size, dtype=dtype)
    )

    actual = interval_coverage(distribution, observations, level=0.9)

    np.testing.assert_allclose(actual, 0.9, atol=0.02)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_interval_coverage_has_exact_hand_calculated_value(dtype):
    distribution = _distribution(
        jnp.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype),
        jnp.ones(4, dtype=dtype),
    )
    observations = jnp.asarray([0.0, 2.0, 1.0, -2.0], dtype=dtype)

    actual = interval_coverage(distribution, observations, level=0.95)

    np.testing.assert_allclose(actual, 0.5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_metrics_work_under_jit(dtype):
    distribution = _distribution(
        jnp.asarray([0.0, 1.0], dtype=dtype),
        jnp.asarray([1.0, 4.0], dtype=dtype),
    )
    observations = jnp.asarray([[0.25], [0.5]], dtype=dtype)
    samples = jnp.asarray([[-1.0, 2.0], [0.0, 1.0], [1.0, -1.0]], dtype=dtype)

    np.testing.assert_allclose(
        jax.jit(crps)(distribution, observations),
        crps(distribution, observations),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        jax.jit(crps)(samples, observations[:, 0]),
        crps(samples, observations[:, 0]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        jax.jit(pit)(distribution, observations),
        pit(distribution, observations),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        jax.jit(interval_coverage)(distribution, observations),
        interval_coverage(distribution, observations),
        rtol=1e-6,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_metrics_work_under_vmap(dtype):
    means = jnp.asarray([0.0, 1.0, -1.0], dtype=dtype)
    variances = jnp.asarray([1.0, 4.0, 0.25], dtype=dtype)
    observations = jnp.asarray([0.25, 0.5, -2.0], dtype=dtype)
    samples = jnp.asarray(
        [[-1.0, 0.0, 1.0], [0.0, 1.0, -1.0], [1.0, 2.0, -2.0]], dtype=dtype
    )

    def point_distribution(mean, variance):
        return _distribution(jnp.atleast_1d(mean), jnp.atleast_1d(variance))

    gaussian_scores = jax.vmap(
        lambda mean, variance, y: crps(
            point_distribution(mean, variance), jnp.atleast_1d(y)
        )[0]
    )(means, variances, observations)
    pit_values = jax.vmap(
        lambda mean, variance, y: pit(
            point_distribution(mean, variance), jnp.atleast_1d(y)
        )[0]
    )(means, variances, observations)
    coverage_values = jax.vmap(
        lambda mean, variance, y: interval_coverage(
            point_distribution(mean, variance), jnp.atleast_1d(y)
        )
    )(means, variances, observations)
    sample_scores = jax.vmap(lambda draws, y: crps(draws, y), in_axes=(1, 0))(
        samples, observations
    )

    assert gaussian_scores.shape == (3,)
    assert pit_values.shape == (3,)
    assert coverage_values.shape == (3,)
    assert sample_scores.shape == (3,)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_zero_variance_is_treated_as_a_point_mass(dtype):
    distribution = _distribution(
        jnp.asarray([1.0, 1.0, 1.0], dtype=dtype),
        jnp.zeros(3, dtype=dtype),
    )
    observations = jnp.asarray([0.0, 1.0, 2.0], dtype=dtype)

    np.testing.assert_allclose(crps(distribution, observations), [1.0, 0.0, 1.0])
    np.testing.assert_allclose(pit(distribution, observations), [0.0, 0.5, 1.0])
    np.testing.assert_allclose(interval_coverage(distribution, observations), 1 / 3)


@pytest.mark.parametrize("metric", [crps, pit])
@pytest.mark.parametrize("variance", [0.0, 1.0])
def test_gaussian_metric_variance_gradients_are_finite(metric, variance):
    def score(var):
        distribution = _distribution(jnp.zeros(1), jnp.atleast_1d(var))
        return metric(distribution, jnp.ones(1))[0]

    gradient = jax.grad(score)(jnp.asarray(variance))

    assert jnp.isfinite(gradient)


def test_nan_variance_propagates():
    distribution = _distribution(jnp.zeros(1), jnp.asarray([jnp.nan]))
    observations = jnp.zeros(1)

    assert jnp.isnan(crps(distribution, observations)[0])
    assert jnp.isnan(pit(distribution, observations)[0])
    assert jnp.isnan(interval_coverage(distribution, observations))


def test_pit_propagates_nan_target_for_point_mass():
    distribution = _distribution(jnp.zeros(1), jnp.zeros(1))

    assert jnp.isnan(pit(distribution, jnp.asarray([jnp.nan]))[0])


def test_sample_crps_accepts_python_inputs():
    np.testing.assert_allclose(crps(jnp.zeros(3), 0.5), 0.5)
    np.testing.assert_allclose(crps([0.0, 0.0, 0.0], 0.5), 0.5)


def test_crps_rejects_non_gaussian_distribution():
    with pytest.raises(
        TypeError,
        match="crps supports a GaussianDistribution or an array of samples",
    ):
        crps(Bernoulli(probs=0.5), 1.0)


def test_sample_crps_avoids_float32_intermediate_overflow():
    largest = jnp.finfo(jnp.float32).max
    samples = jnp.asarray([[-largest], [largest]], dtype=jnp.float32)

    actual = crps(samples, jnp.zeros(1, dtype=jnp.float32))

    assert jnp.isfinite(actual[0])
    np.testing.assert_allclose(actual, [largest / 2], rtol=2e-6)


def test_invalid_inputs_raise_clear_errors():
    distribution = _distribution(jnp.zeros(2), jnp.ones(2))

    with pytest.raises(ValueError, match=r"shape \(N,\) or \(N, 1\)"):
        crps(distribution, jnp.zeros(3))
    with pytest.raises(ValueError, match="non-sample dimensions"):
        crps(jnp.zeros((4, 2)), jnp.zeros(3))
    with pytest.raises(ValueError, match="at least two samples"):
        crps(jnp.zeros((1, 2)), jnp.zeros(2), fair=True)
    with pytest.raises(ValueError, match="sample_axis"):
        crps(jnp.zeros((4, 2)), jnp.zeros(2), sample_axis=2)
    with pytest.raises(ValueError, match="between 0 and 1"):
        interval_coverage(distribution, jnp.zeros(2), level=1.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        interval_coverage(distribution, jnp.zeros(2), level=jnp.asarray(1.5))
    with pytest.raises(ValueError, match="between 0 and 1"):
        interval_coverage(distribution, jnp.zeros(2), level=np.array(95.0))


def test_jax_array_level_works_under_jit():
    distribution = _distribution(jnp.zeros(2), jnp.ones(2))
    observations = jnp.asarray([0.0, 3.0])

    actual = jax.jit(interval_coverage)(distribution, observations, jnp.asarray(0.95))

    np.testing.assert_allclose(actual, 0.5)


def test_nan_targets_propagate_without_warnings():
    distribution = _distribution(jnp.zeros(2), jnp.ones(2))
    observations = jnp.asarray([jnp.nan, 0.0])

    assert jnp.isnan(crps(distribution, observations)[0])
    assert jnp.isnan(pit(distribution, observations)[0])
    assert jnp.isnan(interval_coverage(distribution, observations))
