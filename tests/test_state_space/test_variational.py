"""Tests for MarkovVariationalGaussian, MarkovVariationalPosterior, and markov_elbo."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import gpjax as gpx
from gpjax.parameters import Real
from gpjax.state_space import (
    MarkovVariationalGaussian,
    MarkovVariationalPosterior,
    markov_elbo,
)


def _make_dual_pair(
    *,
    kernel_cls=gpx.kernels.Matern32,
    likelihood=None,
    mean_function=None,
    n=12,
    jitter=0.0,
    dtype=jnp.float64,
    active_sites=True,
    seed=0,
):
    """Build matched (MarkovVariationalGaussian, DualVariationalGaussian, Dataset)."""
    key = jr.key(seed)
    k_x, k_v, k_p = jr.split(key, 3)
    times = jnp.sort(jr.uniform(k_x, (n,), minval=0.0, maxval=4.0, dtype=dtype))[
        :, None
    ]
    if likelihood is None:
        likelihood = gpx.likelihoods.Gaussian(obs_stddev=jnp.asarray(0.3, dtype=dtype))
    if mean_function is None:
        mean_function = gpx.mean_functions.Zero()

    kernel = kernel_cls(
        lengthscale=jnp.asarray(1.2, dtype=dtype),
        variance=jnp.asarray(0.9, dtype=dtype),
    )
    prior = gpx.gps.Prior(mean_function=mean_function, kernel=kernel, jitter=jitter)
    model = prior * likelihood

    if active_sites:
        lam1 = jr.normal(k_v, (n, 1), dtype=dtype)
        lam2 = jr.uniform(k_p, (n, 1), minval=0.2, maxval=2.5, dtype=dtype)
    else:
        lam1 = jnp.zeros((n, 1), dtype=dtype)
        lam2 = jnp.zeros((n, 1), dtype=dtype)

    q_markov = MarkovVariationalGaussian(
        model=model,
        inducing_inputs=times,
        dual_vector=lam1,
        dual_precision=lam2,
    )
    q_dense = gpx.variational_families.DualVariationalGaussian(
        model=model,
        inducing_inputs=times,
        dual_vector=lam1,
        dual_matrix=jnp.diag(lam2.squeeze(-1)),
    )

    if isinstance(likelihood, gpx.likelihoods.Bernoulli):
        y = (jnp.sin(times) > 0.0).astype(dtype)
    elif isinstance(likelihood, gpx.likelihoods.Poisson):
        y = jnp.floor(2.0 + jnp.sin(times) ** 2).astype(dtype)
    else:
        y = jnp.sin(times).astype(dtype)
    if dtype == jnp.float32:
        with pytest.warns(UserWarning, match="float32"):
            data = gpx.Dataset(X=times, y=y)
    else:
        data = gpx.Dataset(X=times, y=y)
    return q_markov, q_dense, data


def test_zero_initialised_sites_match_prior_and_have_zero_kl():
    q_markov, _, data = _make_dual_pair(active_sites=False, jitter=0.0)
    means, variances, kl = q_markov.site_marginals()
    np.testing.assert_allclose(float(kl), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(means), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(variances), 0.9, atol=1e-12)

    # Gradients at zero sites stay finite.
    params, static = eqx.partition(q_markov, eqx.is_inexact_array)

    def loss(p):
        return -markov_elbo(eqx.combine(p, static), data)

    grads = jax.grad(loss)(params)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert bool(jnp.all(jnp.isfinite(leaf)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "kernel_cls",
    [gpx.kernels.Matern12, gpx.kernels.Matern32, gpx.kernels.Matern52],
)
def test_prior_kl_and_marginals_match_dense_dual_svgp(kernel_cls, dtype):
    """Exact match to DualVariationalGaussian at Z = X across kernels and dtypes."""
    q_markov, q_dense, data = _make_dual_pair(
        kernel_cls=kernel_cls,
        mean_function=gpx.mean_functions.Constant(
            constant=jnp.asarray(0.4, dtype=dtype)
        ),
        jitter=0.0,
        dtype=dtype,
    )
    m_markov, v_markov, kl_markov = q_markov.site_marginals()
    m_dense, v_dense = q_dense.marginals(data.X)
    kl_dense = q_dense.prior_kl()

    tol = 2e-4 if dtype == jnp.float32 else 1e-9
    np.testing.assert_allclose(float(kl_markov), float(kl_dense), atol=tol, rtol=tol)
    np.testing.assert_allclose(
        np.asarray(m_markov.squeeze(-1)), np.asarray(m_dense), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        np.asarray(v_markov.squeeze(-1)), np.asarray(v_dense), atol=tol, rtol=tol
    )


@pytest.mark.parametrize(
    "likelihood_factory",
    [
        lambda: gpx.likelihoods.Gaussian(obs_stddev=0.25),
        lambda: gpx.likelihoods.Bernoulli(),
        lambda: gpx.likelihoods.Poisson(),
        lambda: gpx.likelihoods.StudentT(),
        lambda: gpx.likelihoods.GEV(),
    ],
)
def test_markov_elbo_matches_dense_dual_elbo_and_generic_elbo(likelihood_factory):
    """markov_elbo equals dense dual_elbo and generic elbo across likelihoods."""
    q_markov, q_dense, data = _make_dual_pair(
        likelihood=likelihood_factory(),
        jitter=0.0,
        seed=4,
    )
    elbo_markov = markov_elbo(q_markov, data)
    elbo_dense = gpx.objectives.dual_elbo(q_dense, data)
    elbo_generic = gpx.objectives.elbo(q_markov, data)

    np.testing.assert_allclose(
        float(elbo_markov), float(elbo_dense), atol=1e-8, rtol=1e-8
    )
    np.testing.assert_allclose(
        float(elbo_markov), float(elbo_generic), atol=1e-8, rtol=1e-8
    )


def test_markov_elbo_gradients_match_dense_dual_elbo():
    """Hyperparameter and site gradients of markov_elbo match DualVariationalGaussian."""
    q_markov, _q_dense, data = _make_dual_pair(
        likelihood=gpx.likelihoods.Bernoulli(),
        jitter=0.0,
        seed=9,
    )

    def eval_markov(lengthscale, variance, lam1, lam2):
        kernel = gpx.kernels.Matern32(lengthscale=lengthscale, variance=variance)
        prior = gpx.gps.Prior(
            mean_function=gpx.mean_functions.Zero(), kernel=kernel, jitter=0.0
        )
        q = MarkovVariationalGaussian(
            model=prior * gpx.likelihoods.Bernoulli(),
            inducing_inputs=data.X,
            dual_vector=Real(lam1),
            dual_precision=Real(lam2),
        )
        return markov_elbo(q, data)

    def eval_dense(lengthscale, variance, lam1, lam2):
        kernel = gpx.kernels.Matern32(lengthscale=lengthscale, variance=variance)
        prior = gpx.gps.Prior(
            mean_function=gpx.mean_functions.Zero(), kernel=kernel, jitter=0.0
        )
        q = gpx.variational_families.DualVariationalGaussian(
            model=prior * gpx.likelihoods.Bernoulli(),
            inducing_inputs=data.X,
            dual_vector=lam1,
            dual_matrix=jnp.diag(lam2.squeeze(-1)),
        )
        return gpx.objectives.dual_elbo(q, data)

    args = (
        jnp.asarray(1.2),
        jnp.asarray(0.9),
        gpx.parameters.val(q_markov.dual_vector),
        gpx.parameters.val(q_markov.dual_precision),
    )
    val_m, grads_m = jax.value_and_grad(eval_markov, argnums=(0, 1, 2, 3))(*args)
    val_d, grads_d = jax.value_and_grad(eval_dense, argnums=(0, 1, 2, 3))(*args)

    np.testing.assert_allclose(float(val_m), float(val_d), atol=1e-8)
    for g_m, g_d in zip(grads_m, grads_d, strict=True):
        np.testing.assert_allclose(
            np.asarray(g_m), np.asarray(g_d), atol=1e-7, rtol=1e-7
        )


def test_inactive_sites_match_dropping_sites_with_finite_grads():
    """Zero-precision sites act as unobserved points and preserve finite gradients."""
    q_full, _, data = _make_dual_pair(jitter=0.0, seed=13)
    lam1 = gpx.parameters.val(q_full.dual_vector).at[jnp.array([0, 5, 11]), 0].set(0.0)
    lam2 = (
        gpx.parameters.val(q_full.dual_precision).at[jnp.array([0, 5, 11]), 0].set(0.0)
    )
    q_partial = MarkovVariationalGaussian(
        model=q_full.model,
        inducing_inputs=data.X,
        dual_vector=lam1,
        dual_precision=lam2,
    )
    q_dense_partial = gpx.variational_families.DualVariationalGaussian(
        model=q_full.model,
        inducing_inputs=data.X,
        dual_vector=lam1,
        dual_matrix=jnp.diag(lam2.squeeze(-1)),
    )

    np.testing.assert_allclose(
        float(q_partial.prior_kl()), float(q_dense_partial.prior_kl()), atol=1e-9
    )

    params, static = eqx.partition(q_partial, eqx.is_inexact_array)
    grads = jax.grad(lambda p: -markov_elbo(eqx.combine(p, static), data))(params)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert bool(jnp.all(jnp.isfinite(leaf)))


@pytest.mark.parametrize("covariance", ["diagonal", "dense"])
def test_condition_and_predict_match_dense_dual_svgp(covariance):
    """Conditioned posterior matches DualVariationalGaussian on unsorted test grids."""
    q_markov, q_dense, data = _make_dual_pair(
        mean_function=gpx.mean_functions.Constant(constant=0.3),
        jitter=1e-6,
        seed=17,
    )
    posterior = q_markov | data
    assert isinstance(posterior, MarkovVariationalPosterior)

    # Unsorted test points including extrapolation and an exact site timestamp.
    xtest = jnp.array([[4.5], [float(data.X[3, 0])], [-0.3], [1.7], [2.9]])
    pred_markov = posterior(xtest, covariance=covariance)
    pred_dense = q_dense.condition(data)(xtest, covariance=covariance)

    np.testing.assert_allclose(
        np.asarray(pred_markov.mean), np.asarray(pred_dense.mean), atol=1e-5
    )
    if covariance == "diagonal":
        assert isinstance(pred_markov.scale, lx.DiagonalLinearOperator)
        np.testing.assert_allclose(
            np.asarray(pred_markov.variance),
            np.asarray(pred_dense.variance),
            atol=1e-5,
        )
    else:
        assert isinstance(pred_markov.scale, lx.MatrixLinearOperator)
        np.testing.assert_allclose(
            np.asarray(pred_markov.covariance_matrix),
            np.asarray(pred_dense.covariance_matrix),
            atol=1e-5,
        )


def test_filtered_prediction_is_causal_and_rejects_dense():
    """Filtered posterior ignores future sites and rejects dense covariance."""
    q_markov, _, data = _make_dual_pair(jitter=1e-6, seed=19)
    posterior = q_markov.condition(data)

    xtest = jnp.array([[float(data.X[0, 0]) - 0.5], [float(data.X[5, 0])]])
    filtered = posterior.filtered(xtest)
    # Before the first site, filtered predictive equals the prior.
    np.testing.assert_allclose(float(filtered.mean[0]), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(filtered.variance[0]), 0.9 + 1e-6, atol=1e-12)

    with pytest.raises(NotImplementedError, match="diagonal"):
        posterior.filtered(xtest, covariance="dense")


def test_categorical_multi_latent_markov_variational():
    """Multi-latent likelihoods (Categorical) produce valid ELBO and predictives."""
    n = 10
    num_classes = 3
    times = jnp.linspace(0.0, 3.0, n).reshape(-1, 1)
    labels = (jnp.arange(n, dtype=jnp.float64) % num_classes).reshape(-1, 1)
    data = gpx.Dataset(X=times, y=labels)

    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
    )
    likelihood = gpx.likelihoods.Categorical(num_classes=num_classes)
    q = MarkovVariationalGaussian(
        model=prior * likelihood,
        inducing_inputs=times,
        dual_vector=0.1 * jnp.ones((n, num_classes)),
        dual_precision=0.5 * jnp.ones((n, num_classes)),
    )
    elbo_val = markov_elbo(q, data, key=jr.key(0))
    assert bool(jnp.isfinite(elbo_val))

    pred = q.predict(jnp.array([[0.5], [2.5]]))
    assert pred.mean.shape == (2 * num_classes,)


def test_observation_mask_in_markov_elbo():
    """Masked entries contribute zero expected log-likelihood in markov_elbo."""
    q_markov, _, data = _make_dual_pair(
        likelihood=gpx.likelihoods.Bernoulli(), jitter=0.0, seed=21
    )
    mask = jnp.ones(data.n, dtype=bool).at[jnp.array([1, 4, 8])].set(False)
    elbo_masked = markov_elbo(q_markov, data, observation_mask=mask)

    means, variances, kl = q_markov.site_marginals()
    ell = q_markov.model.likelihood.expected_log_likelihood(
        data.y, means, variances
    ).reshape(-1)
    expected = jnp.sum(ell[mask]) - kl
    np.testing.assert_allclose(float(elbo_masked), float(expected), atol=1e-12)


def test_validation_errors():
    """Invalid shapes, unsorted inputs, and unsupported kernels raise clearly."""
    times = jnp.linspace(0.0, 2.0, 5).reshape(-1, 1)
    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.Matern32(),
    )
    model = prior * gpx.likelihoods.Bernoulli()

    with pytest.raises((ValueError, TypeError)):
        MarkovVariationalGaussian(model=model, inducing_inputs=times.squeeze(-1))

    with pytest.raises(ValueError, match="sorted"):
        MarkovVariationalGaussian(model=model, inducing_inputs=jnp.flip(times, axis=0))

    with pytest.raises((ValueError, TypeError)):
        MarkovVariationalGaussian(
            model=model, inducing_inputs=times, dual_vector=jnp.zeros((4, 1))
        )

    with pytest.raises((ValueError, TypeError)):
        MarkovVariationalGaussian(
            model=model, inducing_inputs=times, dual_precision=jnp.zeros((5, 2))
        )

    rbf_model = (
        gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=gpx.kernels.RBF())
        * gpx.likelihoods.Bernoulli()
    )
    with pytest.raises(NotImplementedError):
        MarkovVariationalGaussian(model=rbf_model, inducing_inputs=times)

    q = MarkovVariationalGaussian(model=model, inducing_inputs=times)
    short_data = gpx.Dataset(X=times[:3], y=jnp.zeros((3, 1)))
    with pytest.raises(ValueError, match="num_inducing"):
        markov_elbo(q, short_data)
