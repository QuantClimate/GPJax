"""Marginal log-likelihood objective for state-space GPs."""

from __future__ import annotations

import jax.numpy as jnp

from gpjax.parameters import val
from gpjax.state_space.inference import kalman_filter
from gpjax.state_space.kernels import to_sde


def state_space_mll(
    posterior,
    train_data,
    *,
    observation_mask=None,
):
    """Marginal log-likelihood via the square-root Kalman filter.

    Internally:
      1. Unwraps the posterior (resolving paramax-wrapped parameters).
      2. Builds the SDE via ``to_sde(kernel)``.
      3. Centres targets with ``y - mean_function(X)``.
      4. Computes ``sigma_eff = sqrt(obs_stddev² + prior.jitter)``.
      5. Delegates to ``kalman_filter``.

    Pure-JAX. **Assumes time-sorted input.** Unsorted times yield negative Δt and
    silently incorrect (NaN/garbage) results — there is no internal sort, because
    a data-dependent reorder inside this traced objective is avoided to keep it
    jit/grad/MCMC-clean. Sorting and validation are the responsibility of the
    eager ``state_space.fit*`` wrappers (``sort_state_space_data`` warns and
    reorders; ``validate_state_space_data`` checks finiteness/shape). Callers
    invoking this objective directly (e.g. custom MCMC/optimisers) must pre-sort
    by time, e.g. via ``sort_state_space_data(X, y, mask)``.

    See plans/2026-04-21-state-space-gps-design.md §Stage 1.

    Example:
        >>> import jax.numpy as jnp
        >>> import gpjax as gpx
        >>> from gpjax.state_space import StateSpacePrior, state_space_mll
        >>> X = jnp.linspace(0.0, 5.0, 20).reshape(-1, 1)
        >>> y = jnp.sin(X)
        >>> prior = StateSpacePrior(
        ...     mean_function=gpx.mean_functions.Zero(),
        ...     kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        ... )
        >>> likelihood = gpx.likelihoods.Gaussian(obs_stddev=0.1)
        >>> posterior = prior * likelihood
        >>> train_data = gpx.Dataset(X=X, y=y)
        >>> mll = state_space_mll(posterior, train_data)
        >>> bool(jnp.isfinite(mll))
        True
    """
    prior = posterior.prior
    likelihood = posterior.likelihood

    X = train_data.X
    y = train_data.y
    times = X.squeeze(-1)
    targets = y.squeeze(-1)

    mean_at_train = prior.mean_function(X).squeeze(-1)
    centred_targets = targets - mean_at_train

    sde = to_sde(prior.kernel)
    obs_variance = val(likelihood.obs_stddev) ** 2
    sigma_eff = jnp.sqrt(obs_variance + prior.jitter)

    time_steps = jnp.concatenate([jnp.zeros(1), jnp.diff(times)])
    if observation_mask is None:
        is_observed = jnp.ones(times.shape[0], dtype=bool)
    else:
        is_observed = observation_mask

    return kalman_filter(sde, centred_targets, time_steps, is_observed, sigma_eff)


def markov_elbo(
    variational_family,
    data,
    *,
    observation_mask=None,
    key=None,
):
    r"""Evidence lower bound for a :class:`MarkovVariationalGaussian`.

    Computes the variational marginals at the site timestamps and the exact
    prior KL divergence in one $\mathcal{O}(N d^3)$ square-root filter and
    RTS smoother pass:

    .. math::

        \mathcal{L}(\boldsymbol{\lambda}, \boldsymbol{\theta})
            = \sum_{n=1}^{N}
              \mathbb{E}_{q(f(t_n))}\!\left[\log p(y_n \mid f(t_n))\right]
              - \operatorname{KL}\!\left[q(\mathbf{f}) \mid\mid p_{\theta}(\mathbf{f})\right].

    Args:
        variational_family (MarkovVariationalGaussian): The site-parameterised
            Markovian variational family whose timestamps align with ``data``.
        data (Dataset): Time-sorted training dataset of length
            ``variational_family.num_inducing``.
        observation_mask (Bool[Array, " N"] | None): Optional boolean mask over
            observations; ``False`` entries contribute zero expected
            log-likelihood.
        key (KeyArray | None): Optional PRNG key forwarded to Monte Carlo
            likelihood integrators.

    Returns:
        ScalarFloat: Scalar evidence lower bound.

    Example:
        >>> import jax.numpy as jnp
        >>> import gpjax as gpx
        >>> from gpjax.state_space import MarkovVariationalGaussian, markov_elbo
        >>>
        >>> times = jnp.linspace(0.0, 2.0, 6).reshape(-1, 1)
        >>> y = jnp.array([[0.0], [1.0], [1.0], [0.0], [1.0], [0.0]])
        >>> data = gpx.Dataset(X=times, y=y)
        >>> prior = gpx.gps.Prior(
        ...     mean_function=gpx.mean_functions.Zero(),
        ...     kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        ... )
        >>> q = MarkovVariationalGaussian(
        ...     model=prior * gpx.likelihoods.Bernoulli(),
        ...     inducing_inputs=times,
        ... )
        >>> bool(jnp.isfinite(markov_elbo(q, data)))
        True
    """
    if data.n != variational_family.num_inducing:
        raise ValueError(
            f"markov_elbo requires data.n ({data.n}) to match "
            f"variational_family.num_inducing ({variational_family.num_inducing})."
        )

    means, variances, kl = variational_family.site_marginals()
    likelihood = variational_family.model.likelihood
    expected_ll = likelihood.expected_log_likelihood(
        data.y, means, variances, key=key
    ).reshape(-1)
    effective_mask = observation_mask
    family_mask = getattr(variational_family, "observation_mask", None)
    if family_mask is not None:
        effective_mask = (
            family_mask
            if effective_mask is None
            else (jnp.asarray(effective_mask, dtype=bool) & family_mask)
        )
    if effective_mask is not None:
        mask = jnp.asarray(effective_mask, dtype=bool).reshape(-1)
        expected_ll = jnp.where(mask, expected_ll, jnp.zeros_like(expected_ll))
    return jnp.sum(expected_ll) - kl
