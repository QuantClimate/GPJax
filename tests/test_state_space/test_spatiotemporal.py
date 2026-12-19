"""Tests for SpatioTemporalVariationalGaussian (ST-SVGP) and CVI training."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax as ox
import paramax
import pytest

import gpjax as gpx
from gpjax.natural_gradients import partition_variational
from gpjax.state_space import (
    SpatioTemporalDataset,
    SpatioTemporalPosterior,
    SpatioTemporalVariationalGaussian,
    fit_spatiotemporal,
    pack_spatiotemporal_dataset,
    spatiotemporal_elbo,
)
from gpjax.state_space.spatiotemporal import spatiotemporal_cvi_step


def _make_spatiotemporal_dense_oracle(
    *,
    n_t: int = 5,
    n_s: int = 4,
    m_s: int = 3,
    spatial_dim: int = 1,
    likelihood=None,
    jitter: float = 0.0,
    dtype=jnp.float64,
    seed: int = 0,
):
    """Build matched ST-SVGP, dense DualVariationalGaussian, and datasets."""
    key = jr.key(seed)
    k_t, k_s, k_z, k_v, k_p = jr.split(key, 5)
    times = jnp.sort(jr.uniform(k_t, (n_t,), minval=0.0, maxval=3.0, dtype=dtype))
    space = jr.uniform(k_s, (n_s, spatial_dim), minval=0.0, maxval=2.0, dtype=dtype)
    z_space = jr.uniform(k_z, (m_s, spatial_dim), minval=0.0, maxval=2.0, dtype=dtype)

    # Build a ragged subset of observations (drop a few cells across time).
    rows_x = []
    rows_y = []
    for t_idx in range(n_t):
        for s_idx in range(n_s):
            if (t_idx == 1 and s_idx == 0) or (t_idx == 3 and s_idx >= n_s - 1):
                continue
            row = jnp.concatenate([times[t_idx : t_idx + 1], space[s_idx]])
            rows_x.append(row)
            signal = jnp.sin(times[t_idx]) + jnp.cos(jnp.sum(space[s_idx]))
            rows_y.append(signal)

    X_flat = jnp.stack(rows_x, axis=0).astype(dtype)
    sig_flat = jnp.stack(rows_y, axis=0).astype(dtype)[:, None]
    if likelihood is None:
        likelihood = gpx.likelihoods.Gaussian(obs_stddev=jnp.asarray(0.25, dtype=dtype))

    if isinstance(likelihood, gpx.likelihoods.Bernoulli):
        y_flat = (sig_flat > 0.0).astype(dtype)
    elif isinstance(likelihood, gpx.likelihoods.Poisson):
        y_flat = jnp.floor(2.0 + sig_flat**2).astype(dtype)
    else:
        y_flat = sig_flat

    if dtype == jnp.float32:
        with pytest.warns(UserWarning, match="float32"):
            flat_data = gpx.Dataset(X=X_flat, y=y_flat)
    else:
        flat_data = gpx.Dataset(X=X_flat, y=y_flat)
    st_data = pack_spatiotemporal_dataset(flat_data)

    k_time = gpx.kernels.Matern52(
        lengthscale=jnp.asarray(1.2, dtype=dtype),
        variance=jnp.asarray(0.9, dtype=dtype),
    )
    k_space = gpx.kernels.RBF(
        lengthscale=jnp.asarray(0.9, dtype=dtype),
        variance=jnp.asarray(1.1, dtype=dtype),
    )
    meanf = gpx.mean_functions.Constant(constant=jnp.asarray(0.2, dtype=dtype))

    # Build matching non-zero PSD sites on the Kronecker grid t x Z_s.
    lam1 = jr.normal(k_v, (n_t, m_s), dtype=dtype)
    raw = jr.normal(k_p, (n_t, m_s, m_s), dtype=dtype)
    lam2 = (
        jnp.einsum("tij,tkj->tik", raw, raw)
        + jnp.asarray(0.1, dtype=dtype) * jnp.eye(m_s, dtype=dtype)[None]
    )

    q_st = SpatioTemporalVariationalGaussian(
        temporal_kernel=k_time,
        spatial_kernel=k_space,
        likelihood=likelihood,
        mean_function=meanf,
        time_grid=times,
        spatial_inducing=z_space,
        dual_vector=lam1,
        dual_precision=lam2,
        jitter=jitter,
    )

    # Matching dense ProductKernel DualVariationalGaussian on Kronecker inducing grid.
    k_time_dense = gpx.kernels.Matern52(
        active_dims=[0],
        lengthscale=jnp.asarray(1.2, dtype=dtype),
        variance=jnp.asarray(0.9, dtype=dtype),
    )
    k_space_dense = gpx.kernels.RBF(
        active_dims=list(range(1, 1 + spatial_dim)),
        lengthscale=jnp.asarray(0.9, dtype=dtype),
        variance=jnp.asarray(1.1, dtype=dtype),
    )
    prod_kernel = k_time_dense * k_space_dense
    dense_prior = gpx.gps.Prior(mean_function=meanf, kernel=prod_kernel, jitter=jitter)
    t_kron = jnp.repeat(times[:, None], m_s, axis=1).reshape(-1, 1)
    z_kron = jnp.tile(z_space[None, :, :], (n_t, 1, 1)).reshape(-1, spatial_dim)
    Z_kron = jnp.concatenate([t_kron, z_kron], axis=1)
    lam2_block = jax.scipy.linalg.block_diag(*[lam2[k] for k in range(n_t)])
    q_dense = gpx.variational_families.DualVariationalGaussian(
        model=dense_prior * likelihood,
        inducing_inputs=Z_kron,
        dual_vector=lam1.reshape(-1, 1),
        dual_matrix=lam2_block,
    )
    return q_st, q_dense, st_data, flat_data


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("spatial_dim", [1, 2])
def test_spatiotemporal_kl_elbo_and_predictions_match_dense_dual_svgp(
    spatial_dim, dtype
):
    """ST-SVGP matches dense ProductKernel DualVariationalGaussian on ragged data."""
    q_st, q_dense, st_data, flat_data = _make_spatiotemporal_dense_oracle(
        n_t=5,
        n_s=4,
        m_s=3,
        spatial_dim=spatial_dim,
        likelihood=gpx.likelihoods.Bernoulli(),
        jitter=0.0,
        dtype=dtype,
        seed=3 + spatial_dim,
    )

    kl_st = q_st.prior_kl()
    kl_dense = q_dense.prior_kl()
    elbo_st = spatiotemporal_elbo(q_st, st_data)
    elbo_dense = gpx.objectives.dual_elbo(q_dense, flat_data)

    tol = 5e-4 if dtype == jnp.float32 else 1e-8
    np.testing.assert_allclose(float(kl_st), float(kl_dense), atol=tol, rtol=tol)
    np.testing.assert_allclose(float(elbo_st), float(elbo_dense), atol=tol, rtol=tol)

    # Predict at arbitrary unsorted, interpolated, and extrapolated space-time inputs.
    key = jr.key(99)
    test_t = jnp.array([3.5, 1.1, -0.4, 2.2, 0.5], dtype=dtype)[:, None]
    test_s = jr.uniform(key, (5, spatial_dim), minval=-0.2, maxval=2.2, dtype=dtype)
    xtest = jnp.concatenate([test_t, test_s], axis=1)

    posterior = q_st | st_data
    assert isinstance(posterior, SpatioTemporalPosterior)
    pred_st = posterior(xtest)
    pred_dense = q_dense.predict(xtest)

    np.testing.assert_allclose(
        np.asarray(pred_st.mean), np.asarray(pred_dense.mean), atol=tol
    )
    np.testing.assert_allclose(
        np.asarray(pred_st.variance), np.asarray(pred_dense.variance), atol=tol
    )


def test_predict_grid_matches_flat_posterior_call():
    """predict_grid returns the exact same marginals as flat posterior calls."""
    q_st, _, st_data, _ = _make_spatiotemporal_dense_oracle(
        n_t=4, n_s=3, m_s=3, spatial_dim=2, jitter=1e-6, seed=11
    )
    test_times = jnp.array([-0.2, 1.0, 2.5, 3.3])
    test_space = jnp.array([[0.1, 0.2], [0.8, 1.1], [1.5, 0.4]])

    posterior = q_st.condition(st_data)
    grid_mean, grid_var = posterior.predict_grid(test_times, test_space)

    t_rep = jnp.repeat(test_times[:, None], test_space.shape[0], axis=1).reshape(-1, 1)
    s_rep = jnp.tile(test_space[None, :, :], (test_times.shape[0], 1, 1)).reshape(-1, 2)
    flat_pred = posterior(jnp.concatenate([t_rep, s_rep], axis=1))

    np.testing.assert_allclose(
        np.asarray(grid_mean).reshape(-1), np.asarray(flat_pred.mean), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(grid_var).reshape(-1), np.asarray(flat_pred.variance), atol=1e-12
    )


def test_one_cvi_step_matches_collapsed_sparse_gp_on_gaussian_data():
    """At natgrad_lr=1.0, one CVI step matches Titsias CollapsedVariationalGaussian."""
    q_st, q_dense, st_data, flat_data = _make_spatiotemporal_dense_oracle(
        n_t=5,
        n_s=5,
        m_s=3,
        spatial_dim=1,
        likelihood=gpx.likelihoods.Gaussian(obs_stddev=0.3),
        jitter=0.0,
        seed=15,
    )
    # Reset sites to zero before taking one exact CVI step.
    q_zero = SpatioTemporalVariationalGaussian(
        temporal_kernel=q_st.temporal_kernel,
        spatial_kernel=q_st.spatial_kernel,
        likelihood=q_st.likelihood,
        mean_function=q_st.mean_function,
        time_grid=gpx.parameters.val(q_st.time_grid),
        spatial_inducing=gpx.parameters.val(q_st.spatial_inducing),
        jitter=0.0,
    )
    variational, hyper = partition_variational(q_zero)
    stepped, _ = spatiotemporal_cvi_step(
        variational,
        hyper,
        st_data,
        lambda fam, d: -spatiotemporal_elbo(fam, d),
        jnp.asarray(1.0),
    )
    q_opt = eqx.combine(stepped, hyper)
    elbo_opt = spatiotemporal_elbo(q_opt, st_data)

    # Collapsed Titsias bound on the exact same Kronecker inducing grid.
    q_collapsed = gpx.variational_families.CollapsedVariationalGaussian(
        model=q_dense.model,
        inducing_inputs=gpx.parameters.val(q_dense.inducing_inputs),
    )
    titsias_bound = gpx.objectives.collapsed_elbo(q_collapsed, flat_data)
    np.testing.assert_allclose(float(elbo_opt), float(titsias_bound), atol=1e-7)

    xtest = jnp.array([[0.4, 0.5], [1.9, 1.2], [2.7, 0.1]])
    pred_st = q_opt.predict(xtest)
    pred_col = q_collapsed.predict(xtest, flat_data)
    np.testing.assert_allclose(
        np.asarray(pred_st.mean), np.asarray(pred_col.mean), atol=1e-7
    )
    np.testing.assert_allclose(
        np.asarray(pred_st.variance), np.asarray(pred_col.variance), atol=1e-7
    )


@pytest.mark.parametrize(
    "likelihood_factory",
    [
        lambda: gpx.likelihoods.Bernoulli(),
        lambda: gpx.likelihoods.Poisson(),
        lambda: gpx.likelihoods.StudentT(),
    ],
)
def test_fit_spatiotemporal_trains_non_gaussian_models(likelihood_factory):
    """fit_spatiotemporal decreases negative ELBO and produces finite predictions."""
    likelihood = likelihood_factory()
    n_t, n_s = 10, 5
    times = jnp.linspace(0.0, 4.0, n_t)
    space = jnp.linspace(0.0, 2.0, n_s).reshape(-1, 1)
    t_grid = jnp.repeat(times[:, None], n_s, axis=1).reshape(-1, 1)
    s_grid = jnp.tile(space[None, :, :], (n_t, 1, 1)).reshape(-1, 1)
    X = jnp.concatenate([t_grid, s_grid], axis=1)
    latent = 1.5 * jnp.sin(X[:, 0:1]) * jnp.cos(X[:, 1:2])

    if isinstance(likelihood, gpx.likelihoods.Bernoulli):
        y = (latent > 0.0).astype(jnp.float64)
    elif isinstance(likelihood, gpx.likelihoods.Poisson):
        y = jr.poisson(jr.key(77), jnp.exp(0.5 + 0.6 * latent)).astype(jnp.float64)
    else:
        y = latent + 0.15 * jr.normal(jr.key(78), latent.shape)

    flat_data = gpx.Dataset(X=X, y=y)
    z_space = jnp.linspace(0.0, 2.0, 4).reshape(-1, 1)
    q = SpatioTemporalVariationalGaussian(
        temporal_kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        spatial_kernel=gpx.kernels.RBF(lengthscale=0.8, variance=1.0),
        likelihood=likelihood,
        time_grid=times,
        spatial_inducing=z_space,
    )

    fitted, history = fit_spatiotemporal(
        model=q,
        train_data=flat_data,
        optim=ox.adam(0.02),
        natgrad_lr=0.4,
        num_iters=15,
        verbose=False,
    )
    assert bool(jnp.all(jnp.isfinite(history)))
    assert float(history[-1]) < float(history[0])

    pred = fitted.predict(X[:8])
    assert bool(jnp.all(jnp.isfinite(pred.mean)))
    assert bool(jnp.all(pred.variance > 0.0))


def test_spatiotemporal_validation_errors():
    """Invalid shapes, unsorted times, multi-latent likelihoods, and bad rates raise."""
    times = jnp.linspace(0.0, 2.0, 4)
    z_space = jnp.linspace(0.0, 1.0, 3).reshape(-1, 1)
    k_t = gpx.kernels.Matern32()
    k_s = gpx.kernels.RBF()

    with pytest.raises(ValueError, match="sorted"):
        SpatioTemporalVariationalGaussian(
            temporal_kernel=k_t,
            spatial_kernel=k_s,
            likelihood=gpx.likelihoods.Bernoulli(),
            time_grid=jnp.flip(times),
            spatial_inducing=z_space,
        )

    with pytest.raises(ValueError, match="single-latent"):
        SpatioTemporalVariationalGaussian(
            temporal_kernel=k_t,
            spatial_kernel=k_s,
            likelihood=gpx.likelihoods.Categorical(num_classes=3),
            time_grid=times,
            spatial_inducing=z_space,
        )

    q = SpatioTemporalVariationalGaussian(
        temporal_kernel=k_t,
        spatial_kernel=k_s,
        likelihood=gpx.likelihoods.Bernoulli(),
        time_grid=times,
        spatial_inducing=z_space,
    )
    st_data = SpatioTemporalDataset(
        time_grid=times,
        spatial_inputs=jnp.zeros((4, 2, 1)),
        targets=jnp.zeros((4, 2, 1)),
        mask=jnp.ones((4, 2), dtype=bool),
    )

    with pytest.raises(ValueError, match="natgrad_lr"):
        fit_spatiotemporal(
            model=q,
            train_data=st_data,
            optim=ox.adam(0.01),
            natgrad_lr=1.5,
            num_iters=2,
            verbose=False,
        )

    with pytest.raises(NotImplementedError, match="diagonal"):
        q.predict(jnp.zeros((3, 2)), covariance="dense")

    q_frozen = eqx.tree_at(
        lambda tree: tree.dual_vector, q, paramax.non_trainable(q.dual_vector)
    )
    with pytest.raises(ValueError, match="non_trainable"):
        fit_spatiotemporal(
            model=q_frozen,
            train_data=st_data,
            optim=ox.adam(0.01),
            natgrad_lr=0.5,
            num_iters=2,
            verbose=False,
        )
