"""Tests for the parallel associative-scan Kalman filter and RTS smoother."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import gpjax as gpx
from gpjax.state_space._parallel import (
    parallel_filter_forward,
    parallel_kalman_filter,
    parallel_rts_smoother,
)
from gpjax.state_space.inference import (
    _sqrt_filter_forward,
    kalman_filter,
    rts_smoother,
)
from gpjax.state_space.kernels import TruncatedPeriodic, to_sde


def _make_series(n: int, seed: int = 0, dtype=jnp.float64):
    key = jr.key(seed)
    k_t, k_y = jr.split(key)
    times = jnp.sort(jr.uniform(k_t, (n,), minval=0.0, maxval=6.0, dtype=dtype))
    targets = jnp.sin(times).astype(dtype) + 0.1 * jr.normal(k_y, (n,), dtype=dtype)
    time_steps = jnp.concatenate([jnp.zeros(1, dtype=dtype), jnp.diff(times)])
    return times, targets, time_steps


@pytest.mark.parametrize(
    "kernel",
    [
        gpx.kernels.Matern12(lengthscale=1.3, variance=0.8),
        gpx.kernels.Matern32(lengthscale=1.1, variance=1.2),
        gpx.kernels.Matern52(lengthscale=0.9, variance=0.7),
        TruncatedPeriodic(
            lengthscale=1.2, variance=0.9, period=2.0, truncation_order=4
        ),
        gpx.kernels.Matern12(lengthscale=0.8, variance=0.5)
        + gpx.kernels.Matern32(lengthscale=1.5, variance=0.6),
        TruncatedPeriodic(lengthscale=1.2, variance=0.8, period=2.0, truncation_order=3)
        * gpx.kernels.Matern12(lengthscale=1.5, variance=0.7),
    ],
    ids=["Matern12", "Matern32", "Matern52", "Periodic", "Sum", "Product"],
)
def test_parallel_filter_and_smoother_match_sequential_across_kernels(kernel):
    """Parallel associative scan matches sequential square-root filter and smoother."""
    n = 25
    _, targets, time_steps = _make_series(n, seed=1)
    is_observed = jnp.ones(n, dtype=bool)
    sigma_eff = jnp.asarray(0.25)
    sde = to_sde(kernel)

    seq_fwd, seq_mll = _sqrt_filter_forward(
        sde, targets, time_steps, is_observed, sigma_eff
    )
    seq_sm_means, seq_sm_Ls, seq_gains = rts_smoother(
        sde, seq_fwd, time_steps, return_gains=True
    )
    seq_filt_covs = jax.vmap(lambda L: L @ L.T)(seq_fwd[1])
    seq_sm_covs = jax.vmap(lambda L: L @ L.T)(seq_sm_Ls)

    par_fwd, par_mll = parallel_filter_forward(
        sde, targets, time_steps, is_observed, sigma_eff
    )
    par_sm_means, par_sm_covs, par_gains = parallel_rts_smoother(
        sde, par_fwd, time_steps, return_gains=True
    )

    np.testing.assert_allclose(float(par_mll), float(seq_mll), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(
        np.asarray(par_fwd[0]), np.asarray(seq_fwd[0]), atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(par_fwd[1]), np.asarray(seq_filt_covs), atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(par_sm_means), np.asarray(seq_sm_means), atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(par_sm_covs), np.asarray(seq_sm_covs), atol=1e-9
    )
    np.testing.assert_allclose(np.asarray(par_gains), np.asarray(seq_gains), atol=1e-8)


@pytest.mark.parametrize("n", [1, 2, 3, 17, 32])
def test_parallel_handles_varying_sequence_lengths(n):
    """Associative scan works for N=1, N=2, odd N, and power-of-two N."""
    _, targets, time_steps = _make_series(n, seed=n + 3)
    is_observed = jnp.ones(n, dtype=bool)
    sigma_eff = jnp.asarray(0.3)
    sde = to_sde(gpx.kernels.Matern32(lengthscale=1.2, variance=0.9))

    seq_fwd, seq_mll = _sqrt_filter_forward(
        sde, targets, time_steps, is_observed, sigma_eff
    )
    seq_means, seq_Ls = rts_smoother(sde, seq_fwd, time_steps)
    seq_covs = jax.vmap(lambda L: L @ L.T)(seq_Ls)

    par_fwd, par_mll = parallel_filter_forward(
        sde, targets, time_steps, is_observed, sigma_eff
    )
    par_means, par_covs = parallel_rts_smoother(sde, par_fwd, time_steps)

    np.testing.assert_allclose(float(par_mll), float(seq_mll), atol=1e-9)
    np.testing.assert_allclose(np.asarray(par_means), np.asarray(seq_means), atol=1e-9)
    np.testing.assert_allclose(np.asarray(par_covs), np.asarray(seq_covs), atol=1e-9)


def test_parallel_handles_repeated_timestamps_and_missing_masks():
    """Zero dt (duplicate times) and missing masks match sequential reference."""
    times = jnp.array([0.0, 0.5, 0.5, 1.2, 2.0, 2.0, 3.1, 4.0])
    targets = jnp.array([0.4, -0.2, 0.3, 0.8, -0.5, 0.1, 0.2, -0.3])
    time_steps = jnp.concatenate([jnp.zeros(1), jnp.diff(times)])
    # Mask first, middle, and last points.
    is_observed = jnp.array([False, True, True, False, True, True, False, False])
    sigma_eff = jnp.asarray(0.2)
    sde = to_sde(gpx.kernels.Matern32(lengthscale=1.0, variance=1.1))

    seq_fwd, seq_mll = _sqrt_filter_forward(
        sde, targets, time_steps, is_observed, sigma_eff
    )
    seq_means, seq_Ls = rts_smoother(sde, seq_fwd, time_steps)
    seq_covs = jax.vmap(lambda L: L @ L.T)(seq_Ls)

    par_fwd, par_mll = parallel_filter_forward(
        sde, targets, time_steps, is_observed, sigma_eff
    )
    par_means, par_covs = parallel_rts_smoother(sde, par_fwd, time_steps)

    np.testing.assert_allclose(float(par_mll), float(seq_mll), atol=1e-9)
    np.testing.assert_allclose(np.asarray(par_means), np.asarray(seq_means), atol=1e-9)
    np.testing.assert_allclose(np.asarray(par_covs), np.asarray(seq_covs), atol=1e-9)


def test_parallel_all_unobserved_returns_prior_and_zero_mll():
    """When no step is observed, MLL is 0 and smoothed state equals the prior."""
    n = 10
    _, targets, time_steps = _make_series(n, seed=12)
    is_observed = jnp.zeros(n, dtype=bool)
    sde = to_sde(gpx.kernels.Matern32(lengthscale=1.0, variance=1.4))

    par_fwd, par_mll = parallel_filter_forward(
        sde, targets, time_steps, is_observed, jnp.asarray(0.2)
    )
    par_means, par_covs = parallel_rts_smoother(sde, par_fwd, time_steps)

    P_inf = sde.stationary_state_cov_sqrt @ sde.stationary_state_cov_sqrt.T
    np.testing.assert_allclose(float(par_mll), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(par_means), 0.0, atol=1e-12)
    for cov in par_covs:
        np.testing.assert_allclose(np.asarray(cov), np.asarray(P_inf), atol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_parallel_per_step_sigma_and_infinite_entries_match_dense_oracle(dtype):
    """Per-step sigma_eff with inf entries matches dense heteroscedastic GP."""
    n = 14
    times, targets, time_steps = _make_series(n, seed=29, dtype=dtype)
    sigmas = jnp.linspace(0.1, 0.7, n, dtype=dtype)
    sigmas_masked = sigmas.at[5].set(jnp.inf)

    kernel = gpx.kernels.Matern52(
        lengthscale=jnp.asarray(1.2, dtype=dtype),
        variance=jnp.asarray(0.9, dtype=dtype),
    )
    sde = to_sde(kernel)

    par_fwd, par_mll = parallel_filter_forward(
        sde, targets, time_steps, jnp.ones(n, dtype=bool), sigmas_masked
    )
    par_means, par_covs = parallel_rts_smoother(sde, par_fwd, time_steps)

    H = sde.observation_matrix.astype(dtype)
    obs_means = jnp.einsum("ij,nj->ni", H, par_means).squeeze(-1)
    obs_vars = jnp.einsum("ij,njk,ik->n", H, par_covs, H)

    obs_idx = jnp.delete(jnp.arange(n), 5)
    K_all = kernel.gram(times[:, None]).as_matrix().astype(dtype)
    K_oo = K_all[jnp.ix_(obs_idx, obs_idx)] + jnp.diag(sigmas[obs_idx] ** 2)
    dense_mll = jax.scipy.stats.multivariate_normal.logpdf(
        targets[obs_idx], jnp.zeros_like(targets[obs_idx]), K_oo
    )
    L_oo = jnp.linalg.cholesky(K_oo)
    K_ao = K_all[:, obs_idx]
    dense_means = K_ao @ jax.scipy.linalg.cho_solve((L_oo, True), targets[obs_idx])
    V = jax.scipy.linalg.solve_triangular(L_oo, K_ao.T, lower=True)
    dense_vars = jnp.diag(K_all) - jnp.sum(V**2, axis=0)

    tol = 5e-4 if dtype == jnp.float32 else 1e-8
    np.testing.assert_allclose(float(par_mll), float(dense_mll), atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(obs_means), np.asarray(dense_means), atol=tol)
    np.testing.assert_allclose(np.asarray(obs_vars), np.asarray(dense_vars), atol=tol)


def test_parallel_mll_gradients_match_sequential_kalman_filter():
    """Gradients through associative_scan match sequential kalman_filter."""
    n = 20
    _, targets, time_steps = _make_series(n, seed=41)
    is_observed = jnp.ones(n, dtype=bool).at[jnp.array([3, 12])].set(False)

    def seq_fn(lengthscale, variance, sigma, y):
        sde = to_sde(gpx.kernels.Matern32(lengthscale=lengthscale, variance=variance))
        return kalman_filter(sde, y, time_steps, is_observed, sigma)

    def par_fn(lengthscale, variance, sigma, y):
        sde = to_sde(gpx.kernels.Matern32(lengthscale=lengthscale, variance=variance))
        return parallel_kalman_filter(sde, y, time_steps, is_observed, sigma)

    args = (jnp.asarray(1.3), jnp.asarray(0.8), jnp.asarray(0.25), targets)
    val_s, grads_s = jax.value_and_grad(seq_fn, argnums=(0, 1, 2, 3))(*args)
    val_p, grads_p = jax.value_and_grad(par_fn, argnums=(0, 1, 2, 3))(*args)

    np.testing.assert_allclose(float(val_p), float(val_s), atol=1e-9)
    for g_p, g_s in zip(grads_p, grads_s, strict=True):
        assert bool(jnp.all(jnp.isfinite(g_p)))
        np.testing.assert_allclose(np.asarray(g_p), np.asarray(g_s), atol=1e-8)


def test_parallel_sigma_validation():
    """Invalid per-step sigma shapes raise ValueError or TypeError."""
    n = 6
    _, targets, time_steps = _make_series(n, seed=55)
    sde = to_sde(gpx.kernels.Matern12())
    mask = jnp.ones(n, dtype=bool)

    with pytest.raises((ValueError, TypeError)):
        parallel_kalman_filter(sde, targets, time_steps, mask, jnp.ones(n - 1))

    with pytest.raises((ValueError, TypeError)):
        parallel_kalman_filter(sde, targets, time_steps, mask, jnp.ones((n, 1)))
