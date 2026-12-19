"""Tests for CVI natural-gradient updates on MarkovVariationalGaussian."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax as ox
import paramax
import pytest

import gpjax as gpx
from gpjax.natural_gradients import natural_gradient_step, partition_variational
from gpjax.state_space import (
    MarkovVariationalGaussian,
    StateSpacePrior,
    fit_natgrads,
    markov_elbo,
    state_space_mll,
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_one_cvi_step_recovers_exact_conjugate_state_space_posterior(dtype):
    """At natgrad_lr=1.0, one CVI step reaches the exact Gaussian posterior."""
    n = 18
    key = jr.key(7)
    times = jnp.sort(jr.uniform(key, (n,), minval=0.0, maxval=5.0, dtype=dtype))[
        :, None
    ]
    noise = 0.25 * jr.normal(jr.fold_in(key, 1), (n, 1), dtype=dtype)
    y = jnp.sin(times).astype(dtype) + noise
    if dtype == jnp.float32:
        with pytest.warns(UserWarning, match="float32"):
            data = gpx.Dataset(X=times, y=y)
    else:
        data = gpx.Dataset(X=times, y=y)

    meanf = gpx.mean_functions.Constant(constant=jnp.asarray(0.2, dtype=dtype))
    kernel = gpx.kernels.Matern32(
        lengthscale=jnp.asarray(1.1, dtype=dtype),
        variance=jnp.asarray(0.8, dtype=dtype),
    )
    likelihood = gpx.likelihoods.Gaussian(obs_stddev=jnp.asarray(0.25, dtype=dtype))
    prior = StateSpacePrior(mean_function=meanf, kernel=kernel, jitter=0.0)
    conjugate_model = prior * likelihood

    q = MarkovVariationalGaussian(model=conjugate_model, inducing_inputs=times)
    variational, hyper = partition_variational(q)
    neg_elbo = lambda fam, d: -markov_elbo(fam, d)
    stepped, _ = natural_gradient_step(
        variational, hyper, data, neg_elbo, jnp.asarray(1.0, dtype=dtype)
    )
    q_opt = eqx.combine(stepped, hyper)

    elbo_opt = markov_elbo(q_opt, data)
    exact_mll = state_space_mll(conjugate_model, data)

    xtest = jnp.linspace(-0.5, 5.5, 11, dtype=dtype).reshape(-1, 1)
    pred_cvi = q_opt.predict(xtest)
    pred_exact = conjugate_model.predict(xtest, data)

    tol = 2e-4 if dtype == jnp.float32 else 1e-9
    np.testing.assert_allclose(float(elbo_opt), float(exact_mll), atol=tol, rtol=tol)
    np.testing.assert_allclose(
        np.asarray(pred_cvi.mean), np.asarray(pred_exact.mean), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        np.asarray(pred_cvi.variance),
        np.asarray(pred_exact.variance),
        atol=tol,
        rtol=tol,
    )


@pytest.mark.parametrize(
    "likelihood_factory",
    [
        lambda: gpx.likelihoods.Bernoulli(),
        lambda: gpx.likelihoods.Poisson(),
        lambda: gpx.likelihoods.StudentT(),
        lambda: gpx.likelihoods.GEV(),
    ],
)
def test_cvi_iterates_match_dense_dual_svgp_step_by_step(likelihood_factory):
    """CVI natural-gradient iterates match DualVariationalGaussian at Z = X."""
    n = 14
    times = jnp.linspace(0.0, 4.0, n).reshape(-1, 1)
    likelihood = likelihood_factory()
    if isinstance(likelihood, gpx.likelihoods.Bernoulli):
        y = (jnp.sin(times) > 0.0).astype(jnp.float64)
    elif isinstance(likelihood, gpx.likelihoods.Poisson):
        y = jnp.floor(2.0 + jnp.sin(times) ** 2)
    else:
        y = jnp.sin(times) + 0.1 * jnp.cos(2.0 * times)
    data = gpx.Dataset(X=times, y=y)

    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        jitter=0.0,
    )
    model = prior * likelihood

    q_markov = MarkovVariationalGaussian(model=model, inducing_inputs=times)
    q_dense = gpx.variational_families.DualVariationalGaussian(
        model=model, inducing_inputs=times
    )

    # Freeze inducing inputs on the dense model so both optimise identical parameters.
    q_dense = eqx.tree_at(
        lambda tree: tree.inducing_inputs,
        q_dense,
        paramax.non_trainable(q_dense.inducing_inputs),
    )

    fitted_markov, hist_markov = gpx.fit_natgrads(
        model=q_markov,
        objective=lambda fam, d: -markov_elbo(fam, d),
        train_data=data,
        optim=ox.adam(0.02),
        natgrad_lr=0.3,
        num_iters=8,
        verbose=False,
    )
    fitted_dense, hist_dense = gpx.fit_natgrads(
        model=q_dense,
        objective=lambda fam, d: -gpx.objectives.dual_elbo(fam, d),
        train_data=data,
        optim=ox.adam(0.02),
        natgrad_lr=0.3,
        num_iters=8,
        verbose=False,
    )

    np.testing.assert_allclose(
        np.asarray(hist_markov), np.asarray(hist_dense), atol=1e-6, rtol=1e-6
    )
    xtest = jnp.linspace(0.2, 3.8, 7).reshape(-1, 1)
    pred_m = fitted_markov.predict(xtest)
    pred_d = fitted_dense.predict(xtest)
    np.testing.assert_allclose(
        np.asarray(pred_m.mean), np.asarray(pred_d.mean), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(pred_m.variance), np.asarray(pred_d.variance), atol=1e-6
    )


def test_fit_natgrads_wrapper_trains_bernoulli_and_poisson_models():
    """state_space.fit_natgrads improves the ELBO and learns the latent trend."""
    n = 40
    times = jnp.linspace(0.0, 6.0, n).reshape(-1, 1)
    latent_true = 2.0 * jnp.sin(times)

    # Bernoulli classification on a clear signal.
    y_bern = (latent_true > 0.0).astype(jnp.float64)
    prior_b = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.5),
    )
    fitted_b, hist_b = fit_natgrads(
        model=prior_b * gpx.likelihoods.Bernoulli(),
        train_data=gpx.Dataset(X=times, y=y_bern),
        optim=ox.adam(0.02),
        natgrad_lr=0.5,
        num_iters=25,
        verbose=False,
    )
    assert float(hist_b[-1]) < float(hist_b[0])
    pred_b = fitted_b.predict(times)
    accuracy = float(jnp.mean((pred_b.mean > 0.0) == (y_bern.squeeze(-1) > 0.5)))
    assert accuracy > 0.9

    # Poisson counts on a smooth positive rate.
    key = jr.key(101)
    rate_true = jnp.exp(0.5 + 0.8 * jnp.sin(times))
    y_pois = jr.poisson(key, rate_true).astype(jnp.float64)
    prior_p = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
    )
    fitted_p, hist_p = fit_natgrads(
        model=prior_p * gpx.likelihoods.Poisson(),
        train_data=gpx.Dataset(X=times, y=y_pois),
        optim=ox.adam(0.02),
        natgrad_lr=0.3,
        num_iters=25,
        verbose=False,
    )
    assert float(hist_p[-1]) < float(hist_p[0])
    assert bool(jnp.all(jnp.isfinite(fitted_p.predict(times).mean)))


def test_fit_natgrads_observation_mask_ignores_corrupted_targets():
    """Masked sites receive zero targets and do not corrupt the fitted posterior."""
    n = 20
    times = jnp.linspace(0.0, 4.0, n).reshape(-1, 1)
    y_clean = (jnp.sin(times) > 0.0).astype(jnp.float64)
    mask = jnp.ones(n, dtype=bool).at[jnp.array([4, 10, 15])].set(False)
    y_corrupt = y_clean.at[jnp.array([4, 10, 15]), 0].set(1.0 - y_clean[[4, 10, 15], 0])

    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
    )
    model = prior * gpx.likelihoods.Bernoulli()

    fitted_a, hist_a = fit_natgrads(
        model=model,
        train_data=gpx.Dataset(X=times, y=y_clean),
        observation_mask=mask,
        optim=ox.adam(0.01),
        natgrad_lr=0.4,
        num_iters=10,
        verbose=False,
    )
    fitted_b, hist_b = fit_natgrads(
        model=model,
        train_data=gpx.Dataset(X=times, y=y_corrupt),
        observation_mask=mask,
        optim=ox.adam(0.01),
        natgrad_lr=0.4,
        num_iters=10,
        verbose=False,
    )
    np.testing.assert_allclose(np.asarray(hist_a), np.asarray(hist_b), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(fitted_a.predict(times).mean),
        np.asarray(fitted_b.predict(times).mean),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(gpx.parameters.val(fitted_a.dual_precision)[~mask]),
        0.0,
        atol=1e-12,
    )


def test_cvi_natgrads_rejects_invalid_rates_batch_size_and_frozen_sites():
    """Rate > 1, minibatching, and frozen dual sites raise ValueError."""
    times = jnp.linspace(0.0, 2.0, 8).reshape(-1, 1)
    data = gpx.Dataset(X=times, y=(jnp.sin(times) > 0.0).astype(jnp.float64))
    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(),
    )
    model = prior * gpx.likelihoods.Bernoulli()
    q = MarkovVariationalGaussian(model=model, inducing_inputs=times)

    with pytest.raises(ValueError, match="convex combination"):
        gpx.fit_natgrads(
            model=q,
            objective=lambda fam, d: -markov_elbo(fam, d),
            train_data=data,
            optim=ox.adam(0.01),
            natgrad_lr=1.5,
            num_iters=2,
            verbose=False,
        )

    with pytest.raises(ValueError, match="convex combination"):
        gpx.fit_natgrads(
            model=q,
            objective=lambda fam, d: -markov_elbo(fam, d),
            train_data=data,
            optim=ox.adam(0.01),
            natgrad_lr=ox.constant_schedule(1.2),
            num_iters=2,
            verbose=False,
        )

    with pytest.raises(ValueError, match="full-batch"):
        fit_natgrads(
            model=model,
            train_data=data,
            optim=ox.adam(0.01),
            batch_size=4,
            num_iters=2,
            verbose=False,
        )

    q_frozen = eqx.tree_at(
        lambda tree: tree.dual_vector, q, paramax.non_trainable(q.dual_vector)
    )
    with pytest.raises(ValueError, match="non_trainable"):
        gpx.fit_natgrads(
            model=q_frozen,
            objective=lambda fam, d: -markov_elbo(fam, d),
            train_data=data,
            optim=ox.adam(0.01),
            natgrad_lr=0.5,
            num_iters=2,
            verbose=False,
        )
