"""Tests for block-observation and precision-site square-root Kalman inference."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import gpjax as gpx
from gpjax.state_space._block_inference import (
    block_filter_forward,
    block_rts_smoother,
    block_sqrt_update,
    site_filter_forward,
    site_sqrt_update,
)
from gpjax.state_space.kernels import to_sde
from gpjax.state_space.sde import LinearSDE


class _KroneckerTestSDE(LinearSDE):
    """Minimal separable Kronecker SDE K_spatial (x) SDE_temporal for testing."""

    spatial_root: jax.Array
    temporal_sde: LinearSDE

    def __init__(self, spatial_cov: jax.Array, temporal_sde: LinearSDE):
        dtype = jnp.result_type(
            spatial_cov.dtype, temporal_sde.stationary_state_cov_sqrt.dtype
        )
        spatial_root = jnp.linalg.cholesky(spatial_cov.astype(dtype))
        num_spatial = spatial_cov.shape[0]
        d_t = temporal_sde.state_dim
        eye_s = jnp.eye(num_spatial, dtype=dtype)
        H = jnp.kron(eye_s, temporal_sde.observation_matrix.astype(dtype))
        L_inf = jnp.kron(
            spatial_root, temporal_sde.stationary_state_cov_sqrt.astype(dtype)
        )
        super().__init__(
            drift_matrix=jnp.kron(eye_s, temporal_sde.drift_matrix.astype(dtype)),
            diffusion_matrix=jnp.kron(
                eye_s, temporal_sde.diffusion_matrix.astype(dtype)
            ),
            process_noise_spectral_density=jnp.kron(
                spatial_cov.astype(dtype),
                temporal_sde.process_noise_spectral_density.astype(dtype),
            ),
            observation_matrix=H,
            stationary_state_cov_sqrt=L_inf,
            state_dim=num_spatial * d_t,
        )
        self.spatial_root = spatial_root
        self.temporal_sde = temporal_sde

    def discretise(self, time_step):
        dtype = self.spatial_root.dtype
        A_t, L_Q_t = self.temporal_sde.discretise(time_step)
        eye_s = jnp.eye(self.spatial_root.shape[0], dtype=dtype)
        return (
            jnp.kron(eye_s, A_t.astype(dtype)),
            jnp.kron(self.spatial_root, L_Q_t.astype(dtype)),
        )


def _kronecker_problem(n_t: int = 8, n_s: int = 3, dtype=jnp.float64, seed: int = 0):
    """Build a separable space-time GP problem and its exact dense Gram matrix."""
    key = jr.key(seed)
    k_t, k_s, k_y = jr.split(key, 3)
    times = jnp.sort(jr.uniform(k_t, (n_t,), minval=0.0, maxval=4.0, dtype=dtype))
    space = jr.uniform(k_s, (n_s, 1), minval=0.0, maxval=2.0, dtype=dtype)

    k_time = gpx.kernels.Matern52(
        lengthscale=jnp.asarray(1.2, dtype=dtype),
        variance=jnp.asarray(0.9, dtype=dtype),
    )
    k_space = gpx.kernels.RBF(
        lengthscale=jnp.asarray(0.8, dtype=dtype),
        variance=jnp.asarray(1.1, dtype=dtype),
    )
    K_t = k_time.gram(times[:, None]).as_matrix().astype(dtype)
    K_s = k_space.gram(space).as_matrix().astype(dtype) + jnp.asarray(
        1e-6, dtype=dtype
    ) * jnp.eye(n_s, dtype=dtype)
    # Time-major ordering: block k holds all n_s spatial values at time t_k.
    K_full = jnp.kron(K_t, K_s)

    sde_t = to_sde(k_time)
    sde_st = _KroneckerTestSDE(K_s, sde_t)
    time_steps = jnp.concatenate([jnp.zeros(1, dtype=dtype), jnp.diff(times)])
    targets = jr.normal(k_y, (n_t, n_s), dtype=dtype)
    return sde_st, K_full, time_steps, targets


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_block_filter_and_smoother_match_dense_kronecker_gp(dtype):
    """Block-observation square-root filter and smoother match dense Kronecker GP."""
    n_t, n_s = 7, 3
    sde_st, K_full, time_steps, targets = _kronecker_problem(
        n_t=n_t, n_s=n_s, dtype=dtype, seed=2
    )
    # Correlated observation noise across spatial outputs.
    noise_cov = jnp.array(
        [[0.25, 0.05, 0.02], [0.05, 0.30, -0.04], [0.02, -0.04, 0.20]], dtype=dtype
    )
    L_R = jnp.linalg.cholesky(noise_cov)
    is_observed = jnp.ones(n_t, dtype=bool).at[3].set(False)

    fwd, mll = block_filter_forward(sde_st, targets, time_steps, is_observed, L_R)
    sm_means, sm_Ls = block_rts_smoother(sde_st, fwd, time_steps)

    H = sde_st.observation_matrix
    obs_means = jax.vmap(lambda m: H @ m)(sm_means)
    obs_covs = jax.vmap(lambda L: H @ (L @ L.T) @ H.T)(sm_Ls)

    # Dense Kronecker oracle over observed time blocks.
    obs_times = np.where(np.asarray(is_observed))[0]
    obs_indices = jnp.array(
        [t * n_s + s for t in obs_times for s in range(n_s)], dtype=jnp.int32
    )
    y_obs = targets.reshape(-1)[obs_indices]
    K_oo = K_full[jnp.ix_(obs_indices, obs_indices)] + jnp.kron(
        jnp.eye(len(obs_times), dtype=dtype), noise_cov
    )
    dense_mll = jax.scipy.stats.multivariate_normal.logpdf(
        y_obs, jnp.zeros_like(y_obs), K_oo
    )
    L_oo = jnp.linalg.cholesky(K_oo)
    K_ao = K_full[:, obs_indices]
    dense_mean = (K_ao @ jax.scipy.linalg.cho_solve((L_oo, True), y_obs)).reshape(
        n_t, n_s
    )
    V = jax.scipy.linalg.solve_triangular(L_oo, K_ao.T, lower=True)
    dense_cov = K_full - V.T @ V

    tol = 5e-4 if dtype == jnp.float32 else 1e-8
    np.testing.assert_allclose(float(mll), float(dense_mll), atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(obs_means), np.asarray(dense_mean), atol=tol)
    for k in range(n_t):
        block = dense_cov[k * n_s : (k + 1) * n_s, k * n_s : (k + 1) * n_s]
        np.testing.assert_allclose(np.asarray(obs_covs[k]), np.asarray(block), atol=tol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_site_filter_matches_dense_posterior_for_mixed_rank_sites(dtype):
    """Precision-site filter handles rank-0, rank-1, and full-rank sites exactly."""
    n_t, n_s = 6, 3
    sde_st, K_full, time_steps, _ = _kronecker_problem(
        n_t=n_t, n_s=n_s, dtype=dtype, seed=11
    )

    key = jr.key(19)
    site_vectors = jr.normal(key, (n_t, n_s), dtype=dtype)
    site_precisions_list = []
    for k in range(n_t):
        if k == 0:
            # Rank-0 (completely unobserved step).
            lam2 = jnp.zeros((n_s, n_s), dtype=dtype)
            site_vectors = site_vectors.at[k].set(jnp.zeros(n_s, dtype=dtype))
        elif k in (2, 4):
            # Rank-1 (single spatial observation at time k).
            a = jr.normal(jr.fold_in(key, k + 10), (n_s, 1), dtype=dtype)
            lam2 = a @ a.T
        else:
            # Full-rank PSD precision site.
            A = jr.normal(jr.fold_in(key, k + 20), (n_s, n_s), dtype=dtype)
            lam2 = A @ A.T + jnp.asarray(0.2, dtype=dtype) * jnp.eye(n_s, dtype=dtype)
        site_precisions_list.append(lam2)
    site_precisions = jnp.stack(site_precisions_list, axis=0)

    fwd, log_z_ss = site_filter_forward(
        sde_st, site_vectors, site_precisions, time_steps
    )
    sm_means, sm_Ls = block_rts_smoother(sde_st, fwd, time_steps)

    H = sde_st.observation_matrix
    ss_means = jax.vmap(lambda m: H @ m)(sm_means)
    ss_covs = jax.vmap(lambda L: H @ (L @ L.T) @ H.T)(sm_Ls)

    # Exact dense Gaussian identity:
    # S = (K^{-1} + Lambda_2)^{-1} = L_K (I + L_K^T Lambda_2 L_K)^{-1} L_K^T
    # m = S lambda_1
    # log Z = -0.5 log|I + L_K^T Lambda_2 L_K| + 0.5 lambda_1^T S lambda_1.
    lam1_flat = site_vectors.reshape(-1)
    lam2_block = jax.scipy.linalg.block_diag(*site_precisions_list)
    L_K = jnp.linalg.cholesky(K_full)
    M = jnp.eye(n_t * n_s, dtype=dtype) + L_K.T @ lam2_block @ L_K
    L_M = jnp.linalg.cholesky(0.5 * (M + M.T))
    # U = L_M^{-1} L_K^T => S = U^T U.
    U = jax.scipy.linalg.solve_triangular(L_M, L_K.T, lower=True)
    S_dense = U.T @ U
    m_dense = (S_dense @ lam1_flat).reshape(n_t, n_s)
    log_z_dense = -jnp.sum(jnp.log(jnp.diag(L_M))) + 0.5 * jnp.dot(
        lam1_flat, S_dense @ lam1_flat
    )

    tol = 5e-4 if dtype == jnp.float32 else 1e-8
    np.testing.assert_allclose(float(log_z_ss), float(log_z_dense), atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(ss_means), np.asarray(m_dense), atol=tol)
    for k in range(n_t):
        block = S_dense[k * n_s : (k + 1) * n_s, k * n_s : (k + 1) * n_s]
        np.testing.assert_allclose(np.asarray(ss_covs[k]), np.asarray(block), atol=tol)


def test_site_filter_gradients_are_finite_and_exact():
    """Gradients of log_Z with respect to sites and kernel parameters match dense."""
    n_t, n_s = 5, 2
    times = jnp.linspace(0.0, 3.0, n_t)
    space = jnp.array([[0.0], [1.0]])
    time_steps = jnp.concatenate([jnp.zeros(1), jnp.diff(times)])
    lam1 = jnp.array([[0.0, 0.0], [0.5, -0.3], [0.2, 0.4], [-0.1, 0.2], [0.3, -0.5]])
    lam2 = jnp.stack(
        [
            jnp.zeros((2, 2)),
            jnp.array([[1.0, 0.0], [0.0, 0.0]]),
            jnp.array([[0.8, 0.2], [0.2, 0.9]]),
            jnp.array([[0.4, -0.1], [-0.1, 0.6]]),
            jnp.array([[1.2, 0.3], [0.3, 1.1]]),
        ]
    )

    def log_z_ss(ls_t, var_t, site_vec):
        k_t = gpx.kernels.Matern32(lengthscale=ls_t, variance=var_t)
        K_s = gpx.kernels.RBF(lengthscale=1.0, variance=1.0).gram(space).as_matrix()
        sde_st = _KroneckerTestSDE(K_s + 1e-6 * jnp.eye(n_s), to_sde(k_t))
        _, log_z = site_filter_forward(sde_st, site_vec, lam2, time_steps)
        return log_z

    def log_z_dense(ls_t, var_t, site_vec):
        k_t = gpx.kernels.Matern32(lengthscale=ls_t, variance=var_t)
        K_t = k_t.gram(times[:, None]).as_matrix()
        K_s = gpx.kernels.RBF(lengthscale=1.0, variance=1.0).gram(
            space
        ).as_matrix() + 1e-6 * jnp.eye(n_s)
        K_full = jnp.kron(K_t, K_s)
        L_K = jnp.linalg.cholesky(K_full)
        lam2_blk = jax.scipy.linalg.block_diag(*[lam2[k] for k in range(n_t)])
        M = jnp.eye(n_t * n_s) + L_K.T @ lam2_blk @ L_K
        L_M = jnp.linalg.cholesky(0.5 * (M + M.T))
        U = jax.scipy.linalg.solve_triangular(L_M, L_K.T, lower=True)
        vec = site_vec.reshape(-1)
        return -jnp.sum(jnp.log(jnp.diag(L_M))) + 0.5 * jnp.sum((U @ vec) ** 2)

    args = (jnp.asarray(1.2), jnp.asarray(0.8), lam1)
    v_ss, g_ss = jax.value_and_grad(log_z_ss, argnums=(0, 1, 2))(*args)
    v_dn, g_dn = jax.value_and_grad(log_z_dense, argnums=(0, 1, 2))(*args)

    np.testing.assert_allclose(float(v_ss), float(v_dn), atol=1e-9)
    for a, b in zip(g_ss, g_dn, strict=True):
        assert bool(jnp.all(jnp.isfinite(a)))
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-8)


def test_block_and_site_single_step_updates_agree():
    """For full-rank R = Lambda_2^{-1} and y = Lambda_2^{-1} lambda_1, updates match."""
    mean_pred = jnp.array([0.4, -0.2, 0.1, 0.3])
    L_pred = jnp.linalg.cholesky(
        jnp.array(
            [
                [1.2, 0.2, 0.1, 0.0],
                [0.2, 0.8, 0.0, 0.1],
                [0.1, 0.0, 1.0, 0.3],
                [0.0, 0.1, 0.3, 0.7],
            ]
        )
    )
    H = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    y = jnp.array([0.9, -0.4])
    R = jnp.array([[0.3, 0.05], [0.05, 0.4]])
    L_R = jnp.linalg.cholesky(R)
    lam2 = jnp.linalg.inv(R)
    lam1 = lam2 @ y

    m_blk, L_blk, _ = block_sqrt_update(mean_pred, L_pred, y, H, L_R)
    m_site, L_site, _ = site_sqrt_update(mean_pred, L_pred, lam1, lam2, H)

    np.testing.assert_allclose(np.asarray(m_site), np.asarray(m_blk), atol=1e-10)
    np.testing.assert_allclose(
        np.asarray(L_site @ L_site.T), np.asarray(L_blk @ L_blk.T), atol=1e-10
    )


def test_block_filter_single_step_and_noise_validation():
    """N=1 fast path works and invalid obs_noise_sqrts shapes raise ValueError."""
    sde_st, _, time_steps, targets = _kronecker_problem(n_t=1, n_s=2, seed=7)
    L_R = 0.2 * jnp.eye(2)
    fwd, mll = block_filter_forward(
        sde_st, targets, time_steps, jnp.ones(1, dtype=bool), L_R
    )
    sm_m, sm_L, gains = block_rts_smoother(sde_st, fwd, time_steps, return_gains=True)
    assert bool(jnp.isfinite(mll))
    assert sm_m.shape == (1, sde_st.state_dim)
    assert sm_L.shape == (1, sde_st.state_dim, sde_st.state_dim)
    assert gains.shape == (0, sde_st.state_dim, sde_st.state_dim)

    with pytest.raises((ValueError, TypeError)):
        block_filter_forward(
            sde_st, targets, time_steps, jnp.ones(1, dtype=bool), jnp.ones((3, 2, 2))
        )
