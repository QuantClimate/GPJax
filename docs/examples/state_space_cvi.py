# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Non-Gaussian State-Space GPs with CVI
#
# Download this notebook: {nb-download}`state_space_cvi.ipynb`
#
# Standard state-space GPs use a conjugate Gaussian likelihood. Conjugate
# Variational Inference (CVI) extends linear-time $\mathcal{O}(N)$ filtering and
# smoothing to non-Gaussian likelihoods.
#
# `MarkovVariationalGaussian` stores one diagonal Gaussian site
# $(\lambda_{1,n}, \lambda_{2,n})$ at each timestamp. Natural-gradient updates
# refine those sites, and the square-root Kalman smoother computes the exact
# marginal moments and prior KL divergence in $\mathcal{O}(N d^3)$ time.
#
# In this notebook, we:
#
# 1. fit a temporal Poisson count model with `gpjax.state_space.fit_natgrads`,
# 2. compare the linear-time solution against dense `DualVariationalGaussian`, and
# 3. predict across a held-out gap with `observation_mask`.

# %% tags=["remove-cell"]
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

ci = os.environ.get("GPJAX_DOCS_CI") == "1"

# %%
import gpjax as gpx
from gpjax.state_space import (
    MarkovVariationalGaussian,
    fit_natgrads,
    markov_elbo,
)
from jax import config
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import optax as ox

config.update("jax_enable_x64", True)

# %% [markdown]
# ## Synthetic temporal count data
#
# We generate counts from an inhomogeneous Poisson process with a smooth
# periodic rate. We also hold out a central window with `observation_mask`.

# %%
n_points = 40 if ci else 120
key = jr.key(42)
times = jnp.linspace(0.0, 10.0, n_points).reshape(-1, 1)
true_latent = 0.6 + 1.1 * jnp.sin(1.2 * times) + 0.4 * jnp.cos(0.5 * times)
true_rate = jnp.exp(true_latent)
counts = jr.poisson(key, true_rate).astype(jnp.float64)

observation_mask = ~((times.squeeze(-1) > 4.2) & (times.squeeze(-1) < 5.8))
data = gpx.Dataset(X=times, y=counts)

# %% [markdown]
# ## Linear-time CVI fitting
#
# We combine a Matérn-3/2 prior with a `Poisson` likelihood and run
# `gpjax.state_space.fit_natgrads`. Each iteration takes one damped CVI site
# update and one Adam step on the kernel hyperparameters.

# %%
prior = gpx.gps.Prior(
    mean_function=gpx.mean_functions.Zero(),
    kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
)
model = prior * gpx.likelihoods.Poisson()

num_iters = 15 if ci else 60
fitted_q, history = fit_natgrads(
    model=model,
    train_data=data,
    observation_mask=observation_mask,
    optim=ox.adam(0.03),
    natgrad_lr=0.4,
    num_iters=num_iters,
    verbose=False,
)

# %% [markdown]
# ## Posterior rate predictions
#
# Calling `fitted_q` on a dense test grid runs the merged-grid square-root
# smoother in linear time and returns latent marginals with uncertainty across
# the missing window.

# %%
test_times = jnp.linspace(0.0, 10.0, 200).reshape(-1, 1)
latent_dist = fitted_q(test_times)
latent_mean = latent_dist.mean
latent_std = jnp.sqrt(latent_dist.variance)

rate_mean = jnp.exp(latent_mean)
rate_lo = jnp.exp(latent_mean - 1.96 * latent_std)
rate_hi = jnp.exp(latent_mean + 1.96 * latent_std)

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.scatter(
    times[observation_mask],
    counts[observation_mask],
    s=16,
    alpha=0.7,
    label="Observed counts",
)
ax.axvspan(4.2, 5.8, alpha=0.12, color="grey", label="Masked gap")
ax.plot(test_times, rate_mean, lw=2, label="CVI posterior rate")
ax.fill_between(
    test_times.squeeze(-1),
    rate_lo,
    rate_hi,
    alpha=0.2,
    label="95% latent credible band",
)
ax.set_xlabel("Time")
ax.set_ylabel("Count / Rate")
ax.legend(frameon=False)
plt.tight_layout()

# %% [markdown]
# ## Equivalence to dense dual SVGP
#
# When inducing points match the training grid, `MarkovVariationalGaussian` and
# `DualVariationalGaussian` evaluate the same ELBO.

# %%
small_times = times[:16]
small_data = gpx.Dataset(X=small_times, y=counts[:16])
small_prior = gpx.gps.Prior(
    mean_function=gpx.mean_functions.Zero(),
    kernel=gpx.kernels.Matern32(lengthscale=1.2, variance=0.9),
    jitter=0.0,
)
small_model = small_prior * gpx.likelihoods.Poisson()
q_ss = MarkovVariationalGaussian(model=small_model, inducing_inputs=small_times)
q_dense = gpx.variational_families.DualVariationalGaussian(
    model=small_model, inducing_inputs=small_times
)
print(
    f"ELBO difference at initialisation: "
    f"{abs(float(markov_elbo(q_ss, small_data) - gpx.objectives.dual_elbo(q_dense, small_data))):.2e}"
)
