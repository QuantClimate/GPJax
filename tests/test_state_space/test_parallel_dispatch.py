"""Tests for method='parallel' dispatch across state-space APIs and benchmarks."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax as ox
import pytest

import gpjax as gpx
from gpjax.state_space import (
    StateSpacePrior,
    fit,
    fit_lbfgs,
    fit_scipy,
    state_space_mll,
)


def _make_model_and_data(n: int = 25, seed: int = 0):
    key = jr.key(seed)
    k_x, k_e = jr.split(key)
    times = jnp.sort(jr.uniform(k_x, (n,), minval=0.0, maxval=6.0))[:, None]
    y = jnp.sin(times) + 0.15 * jr.normal(k_e, (n, 1))
    data = gpx.Dataset(X=times, y=y)
    prior = StateSpacePrior(
        mean_function=gpx.mean_functions.Constant(constant=0.2),
        kernel=gpx.kernels.Matern32(lengthscale=1.2, variance=0.9),
    )
    model = prior * gpx.likelihoods.Gaussian(obs_stddev=0.15)
    return model, data


@pytest.mark.parametrize("covariance", ["diagonal", "dense"])
def test_condition_and_predict_parallel_match_sequential(covariance):
    """Conditioned smoothed predictive matches sequential for diagonal and dense."""
    model, data = _make_model_and_data()
    mask = jnp.ones(data.n, dtype=bool).at[jnp.array([0, 7, 19])].set(False)
    xtest = jnp.array([[6.4], [1.5], [float(data.X[4, 0])], [-0.2], [3.8]])

    post_seq = model.condition(data, observation_mask=mask, method="sequential")
    post_par = model.condition(data, observation_mask=mask, method="parallel")

    np.testing.assert_allclose(
        float(post_par.log_marginal_likelihood),
        float(post_seq.log_marginal_likelihood),
        atol=1e-9,
    )

    pred_seq = post_seq(xtest, covariance=covariance)
    pred_par = post_par(xtest, covariance=covariance)
    np.testing.assert_allclose(
        np.asarray(pred_par.mean), np.asarray(pred_seq.mean), atol=1e-8
    )
    if covariance == "diagonal":
        np.testing.assert_allclose(
            np.asarray(pred_par.variance), np.asarray(pred_seq.variance), atol=1e-8
        )
    else:
        np.testing.assert_allclose(
            np.asarray(pred_par.covariance_matrix),
            np.asarray(pred_seq.covariance_matrix),
            atol=1e-8,
        )


def test_filtered_parallel_matches_sequential():
    """Causal filtered predictive in parallel mode matches sequential mode."""
    model, data = _make_model_and_data()
    xtest = jnp.array([[-0.5], [1.2], [3.3], [7.0]])

    filt_seq = model.predict_filter(xtest, data, method="sequential")
    filt_par = model.predict_filter(xtest, data, method="parallel")

    np.testing.assert_allclose(
        np.asarray(filt_par.mean), np.asarray(filt_seq.mean), atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(filt_par.variance), np.asarray(filt_seq.variance), atol=1e-9
    )


def test_fit_wrappers_parallel_match_sequential():
    """fit, fit_lbfgs, and fit_scipy agree between sequential and parallel modes."""
    model, data = _make_model_and_data(n=30, seed=5)

    fitted_s, hist_s = fit(
        model=model,
        train_data=data,
        optim=ox.adam(0.02),
        method="sequential",
        num_iters=10,
        verbose=False,
    )
    fitted_p, hist_p = fit(
        model=model,
        train_data=data,
        optim=ox.adam(0.02),
        method="parallel",
        num_iters=10,
        verbose=False,
    )
    np.testing.assert_allclose(np.asarray(hist_p), np.asarray(hist_s), atol=1e-7)
    np.testing.assert_allclose(
        float(gpx.parameters.val(fitted_p.prior.kernel.lengthscale)),
        float(gpx.parameters.val(fitted_s.prior.kernel.lengthscale)),
        atol=1e-6,
    )

    fitted_ls, loss_ls = fit_lbfgs(
        model=model, train_data=data, method="sequential", max_iters=30
    )
    fitted_lp, loss_lp = fit_lbfgs(
        model=model, train_data=data, method="parallel", max_iters=30
    )
    np.testing.assert_allclose(float(loss_lp), float(loss_ls), atol=1e-6)
    np.testing.assert_allclose(
        float(gpx.parameters.val(fitted_lp.prior.kernel.lengthscale)),
        float(gpx.parameters.val(fitted_ls.prior.kernel.lengthscale)),
        atol=1e-4,
    )

    fitted_ss, hist_ss = fit_scipy(
        model=model, train_data=data, method="sequential", max_iters=50, verbose=False
    )
    fitted_sp, hist_sp = fit_scipy(
        model=model, train_data=data, method="parallel", max_iters=50, verbose=False
    )
    np.testing.assert_allclose(float(hist_sp[-1]), float(hist_ss[-1]), atol=1e-6)
    np.testing.assert_allclose(
        float(gpx.parameters.val(fitted_sp.prior.kernel.variance)),
        float(gpx.parameters.val(fitted_ss.prior.kernel.variance)),
        atol=1e-4,
    )


def test_invalid_scan_method_raises():
    """Unknown method strings raise ValueError or TypeError at every entry point."""
    model, data = _make_model_and_data(n=10)
    with pytest.raises((ValueError, TypeError)):
        state_space_mll(model, data, method="invalid")  # type: ignore[arg-type]

    with pytest.raises((ValueError, TypeError)):
        model.condition(data, method="invalid")  # type: ignore[arg-type]

    with pytest.raises((ValueError, TypeError)):
        fit(
            model=model,
            train_data=data,
            optim=ox.adam(0.01),
            method="invalid",  # type: ignore[arg-type]
            num_iters=1,
            verbose=False,
        )
