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
# # Spatial Extreme Value Modelling
#
# Download this notebook: {nb-download}`extreme_values.ipynb`
#
# Climate risk assessment depends on rare events such as heavy rainfall, heatwaves,
# and coastal storm surges. Standard Gaussian likelihoods model typical fluctuations
# around a mean, not the upper tail of annual maxima. To model block maxima across a
# region, we replace the Gaussian likelihood with the Generalised Extreme Value (GEV)
# distribution and let a Gaussian process (GP) model how its parameters vary in space.
#
# In this notebook we
#
# 1. introduce block maxima, the GEV distribution, return levels, and return periods,
# 2. flatten a gridded 25-year rainfall dataset with
#    [`gpjax.xarray`](../reference/xarray.md)
#    ([`from_xarray`](#gpjax.xarray.from_xarray) and
#    [`Standardise`](#gpjax.xarray.Standardise)),
# 3. fit a spatial GP with [`GEV`](#gpjax.likelihoods.GEV) using variational
#    inference and Gumbel moment starting values,
# 4. compute 10-year and 100-year return-level maps with 90% credible intervals and
#    place them onto labelled xarray grids with
#    [`GridSpec.scatter`](#gpjax.xarray.GridSpec.scatter),
# 5. compute exceedance return periods and annual exceedance probabilities for a
#    flood hazard threshold with
#    [`return_period_samples`](#gpjax.likelihoods.GEV.return_period_samples), and
# 6. extend the model to [`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV)
#    so that both the GEV location and the GEV scale vary in space.
#
# For the xarray workflow on Gaussian fields, see
# [Working with Gridded Data](xarray_workflow.py). For Gaussian models with
# input-dependent noise, see [Heteroscedastic Inference](heteroscedastic_inference.py).
# This notebook needs the optional xarray extra: `pip install "gpjax[xarray]"`.

# %% tags=["remove-cell"]
import logging

# The build host may not have the ledger fonts (Public Sans, Spectral); hide
# matplotlib's font fallback messages.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: set GPJAX_DOCS_CI=1 to shrink optimisation for fast CI builds.
ci = os.environ.get("GPJAX_DOCS_CI") == "1"

# %%
import equinox as eqx
from jax import config
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import install_import_hook
import matplotlib as mpl
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import optax as ox
import paramax
import xarray as xr

config.update("jax_enable_x64", True)

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx
    from gpjax.distributions import (
        GeneralisedExtremeValue,
        gev_return_level,
        gev_return_period,
    )
    from gpjax.parameters import val
    from gpjax.xarray import (
        Standardise,
        from_xarray,
    )

key = jr.key(42)
gpx.plotting.use_style()
cols = mpl.rcParams["axes.prop_cycle"].by_key()["color"]

# %% [markdown]
# ## Block maxima and the GEV distribution
#
# A block maximum is the largest value in a fixed period, for example the highest
# 1-day rainfall total in each calendar year (Rx1day). By the Fisher-Tippett-Gnedenko
# theorem, the distribution of block maxima converges to the Generalised Extreme Value
# family [`GeneralisedExtremeValue`](#gpjax.distributions.GeneralisedExtremeValue)
# with location $\mu \in \mathbb{R}$, scale $\sigma > 0$, and shape $\xi \in \mathbb{R}$.
# Its cumulative distribution function is
#
# $$
# G(y; \mu, \sigma, \xi) = \exp\!\left\{
#   -\left[1 + \xi \left(\frac{y - \mu}{\sigma}\right)\right]_+^{-1/\xi}
# \right\},
# $$ (eq-extreme-values-gev-cdf)
#
# where $[u]_+ = \max(u, 0)$. In the limit $\xi \to 0$,
# {eq}`eq-extreme-values-gev-cdf` becomes the Gumbel distribution,
# $G(y; \mu, \sigma, 0) = \exp\{-\exp(-(y - \mu)/\sigma)\}$.
#
# GPJax uses the climate science sign convention for the shape parameter $\xi$:
#
# - $\xi > 0$ (Fréchet): heavy upper tail, common for daily rainfall extremes.
# - $\xi = 0$ (Gumbel): exponential upper tail.
# - $\xi < 0$ (Weibull): finite upper end point at $\mu - \sigma / \xi$, common for
#   maximum temperatures.
#
# Engineers and hydrologists summarise extreme risk with two quantities:
#
# - The **$T$-year return level** $z_T$ is the threshold that an annual maximum exceeds
#   with probability $1 / T$ in any given year. Setting $G(z_T; \mu, \sigma, \xi) = 1 - 1/T$
#   gives
#
# $$
# z_T = \mu - \frac{\sigma}{\xi}
# \left\{1 - \left[-\log\!\left(1 - \frac{1}{T}\right)\right]^{-\xi}\right\}
# \qquad (\xi \neq 0),
# $$ (eq-extreme-values-return-level)
#
#   with the Gumbel limit $z_T = \mu - \sigma \log[-\log(1 - 1/T)]$. GPJax computes
#   this directly in [`gev_return_level`](#gpjax.distributions.gev_return_level).
# - The **return period** $T(z)$ of a fixed hazard threshold $z$ is the inverse of the
#   annual exceedance probability,
#
# $$
# T(z) = \frac{1}{1 - G(z; \mu, \sigma, \xi)},
# $$ (eq-extreme-values-return-period)
#
#   computed by [`gev_return_period`](#gpjax.distributions.gev_return_period).
#
# For $\xi \neq 0$, the exact GEV density is zero outside its support, so its log
# density is $-\infty$. During training, [`GEV`](#gpjax.likelihoods.GEV) and
# [`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV) use a smooth support
# continuation inside `link_function` so that gradients remain finite and point back
# into the valid support. Predictions, return levels, and return periods always use
# the exact GEV distribution.
#
# ## A synthetic regional rainfall extremes field
#
# We simulate 25 years (2000-2024) of annual maximum 1-day precipitation (`rx1day`,
# in mm) over a coastal mountain region. The data are synthetic, so the notebook
# needs no download and we can compare every inferred map against the true GEV field.
#
# The true climate field has three features that appear in real rainfall networks:
#
# 1. **Orographic lift and coastal moisture**: the location $\mu(x)$ rises with
#    elevation and near the western coast.
# 2. **Spatially varying spread**: the scale $\sigma(x)$ is larger on the wet
#    windward west and mountains (up to ~16 mm) and smaller on the drier leeward
#    east (~8 mm).
# 3. **Heavy upper tail**: a shared shape $\xi = 0.12$.
#
# We also remove a $2 \times 3$ block of stations across the eastern mountain ridge
# to represent an unmonitored upland basin.


# %%
def elevation_at(lat, lon):
    """Coastal mountain ridge, in metres."""
    return 1800.0 * np.exp(-(((lon - 6.0) / 2.8) ** 2) - ((lat - 46.5) / 2.4) ** 2)


def true_location_at(lat, lon, elevation):
    """True GEV location mu (mm): coastal moisture, orographic lift, and wave."""
    coastal = 10.0 * np.exp(-(lon - 2.0) / 5.5)
    wave = 4.0 * np.sin((lon - 2.0) / 2.5) * np.cos((lat - 42.0) / 2.5)
    return 36.0 + coastal + 0.012 * elevation + wave


def true_log_scale_at(lat, lon, elevation):
    """True GEV log-scale log(sigma): wider spread on the wet windward side."""
    return 2.05 + 0.45 * np.exp(-(((lon - 4.5) / 3.5) ** 2)) + 0.00018 * elevation


TRUE_SHAPE = 0.12


def make_climate_grid(lats, lons) -> xr.Dataset:
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    elevation = elevation_at(lat_grid, lon_grid)
    mu = true_location_at(lat_grid, lon_grid, elevation)
    sigma = np.exp(true_log_scale_at(lat_grid, lon_grid, elevation))
    return xr.Dataset(
        {
            "elevation": (("lat", "lon"), elevation, {"units": "m"}),
            "true_mu": (("lat", "lon"), mu, {"units": "mm"}),
            "true_sigma": (("lat", "lon"), sigma, {"units": "mm"}),
        },
        coords={
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
        },
    )


coarse = make_climate_grid(np.linspace(42.0, 50.0, 7), np.linspace(2.0, 14.0, 9))
years = np.arange(2000, 2025)

key, sim_key = jr.split(key)
rx1day_draws = GeneralisedExtremeValue(
    loc=jnp.asarray(coarse["true_mu"].values),
    scale=jnp.asarray(coarse["true_sigma"].values),
    concentration=TRUE_SHAPE,
).sample(sim_key, sample_shape=(len(years),))

observed = coarse[["elevation"]].copy(deep=True)
observed["rx1day"] = (
    ("year", "lat", "lon"),
    np.array(rx1day_draws),
    {"units": "mm", "long_name": "Annual maximum 1-day precipitation"},
)
observed = observed.assign_coords(year=years)

# Mask an unmonitored upland basin across all years.
gap_lat = slice(3, 5)
gap_lon = slice(4, 7)
observed["rx1day"][:, gap_lat, gap_lon] = np.nan

# %% [markdown]
# We plot the terrain together with the 25-year sample mean and sample standard
# deviation at the observed stations ({numref}`fig-extreme-values-observed-data`).
# Notice that both the typical annual maximum and its year-to-year spread are largest
# over the wet western slopes and ridge.

# %% mystnb={"figure": {"caption": "Synthetic regional precipitation network: terrain elevation (left), 25-year sample mean of annual maximum daily rainfall (centre), and 25-year sample standard deviation (right). White cells mark the unmonitored upland gap.", "name": "fig-extreme-values-observed-data"}}
fig, (ax_elev, ax_mean, ax_std) = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

coarse["elevation"].plot(
    ax=ax_elev, cmap="terrain", cbar_kwargs={"label": "Elevation [m]"}
)
ax_elev.set_title("Terrain elevation")

observed["rx1day"].mean("year").plot(
    ax=ax_mean, cmap="YlGnBu", cbar_kwargs={"label": "Sample mean [mm]"}
)
ax_mean.set_title("Observed 25-year mean Rx1day")
ax_mean.set_ylabel("")

observed["rx1day"].std("year").plot(
    ax=ax_std, cmap="magma_r", cbar_kwargs={"label": "Sample std [mm]"}
)
ax_std.set_title("Observed 25-year std Rx1day")
ax_std.set_ylabel("")

plt.show()

# %% [markdown]
# ## From labelled xarray data to a `Dataset`
#
# [`from_xarray`](#gpjax.xarray.from_xarray) flattens the `(year, lat, lon)` target
# variable into a GPJax [`Dataset`](#gpjax.dataset.Dataset). Because `elevation`
# depends only on `(lat, lon)`, `from_xarray` broadcasts it across all 25 years
# automatically and drops the NaN cells in the unmonitored basin.
#
# Latitude and longitude span degrees while elevation spans hundreds of metres.
# [`Standardise`](#gpjax.xarray.Standardise) scales every input to zero mean and unit
# standard deviation on the training cells, and the returned `GridSpec` applies the
# exact same scaling to any new prediction grid.

# %%
data, spec = from_xarray(
    observed,
    target="rx1day",
    inputs=["lat", "lon", "elevation"],
    transforms=[Standardise()],
)
print(data)
print(spec)

# %% [markdown]
# Because each observed station has 25 annual maxima, `data.X` repeats the 57 unique
# station coordinates 25 times. We extract the unique station inputs with
# [`GridSpec.inputs_for`](#gpjax.xarray.GridSpec.inputs_for) and take every second
# station as our fixed set of inducing inputs $Z$.

# %%
station_mask = np.isfinite(observed["rx1day"].isel(year=0).values)
station_inputs, _ = spec.inputs_for(observed[["elevation"]].where(station_mask))
n_stations = station_inputs.shape[0]
station_index = jnp.tile(jnp.arange(n_stations), len(years))
inducing_inputs = station_inputs[::2]

print(f"Observed stations: {n_stations}, inducing inputs: {inducing_inputs.shape[0]}")

# %% [markdown]
# ## Spatial GP with a constant-scale `GEV` likelihood
#
# We first fit the standard latent Gaussian model for spatial extremes:
#
# $$
# \begin{aligned}
# f &\sim \mathcal{GP}\big(\mu_0, k\big), \\
# y_i \mid f(x_i) &\sim \operatorname{GEV}\big(\mu = f(x_i),\, \sigma,\, \xi\big),
# \end{aligned}
# $$ (eq-extreme-values-homoscedastic-model)
#
# where the GP models the spatial location $\mu(x) = f(x)$, while the scale $\sigma$
# and shape $\xi$ are shared across the region.
#
# Two initialisation choices make variational GEV optimisation converge reliably:
#
# 1. **Gumbel moment starting values.** In the heavy tail of the GEV, gradients are
#    small when the initial location is far from the data. We compute the Gumbel
#    method-of-moments estimates
#
# $$
# \sigma_0 = \frac{s\sqrt{6}}{\pi}, \qquad \mu_0 = \bar{y} - 0.5772\,\sigma_0,
# $$ (eq-extreme-values-gumbel-start)
#
#    where $\bar{y}$ and $s$ are the sample mean and standard deviation of the training
#    observations, and place a `Constant(mu0)` mean function on the prior.
# 2. **Whitened variational family with fixed inducing inputs.**
#    [`WhitenedVariationalGaussian`](#gpjax.variational_families.WhitenedVariationalGaussian)
#    starts its latent mean directly at the prior mean function $\mu_0$ (unlike an
#    unwhitened family, which starts near zero). Marking `inducing_inputs` as
#    non-trainable with `paramax.non_trainable` prevents inducing points from drifting
#    during Adam updates.
#
# We use an anisotropic Matérn-3/2 kernel with one lengthscale per standardised input
# (`lat`, `lon`, `elevation`), and maximise the variational
# [`elbo`](#gpjax.objectives.elbo) with Adam.

# %%
sigma0 = float(jnp.std(data.y)) * np.sqrt(6.0) / np.pi
mu0 = float(jnp.mean(data.y)) - 0.5772 * sigma0
print(f"Gumbel moment start: mu0 = {mu0:.2f} mm, sigma0 = {sigma0:.2f} mm")

prior_gev = gpx.gps.Prior(
    mean_function=gpx.mean_functions.Constant(jnp.array(mu0)),
    kernel=gpx.kernels.Matern32(lengthscale=jnp.ones(3), variance=jnp.array(100.0)),
)
q_gev = gpx.variational_families.WhitenedVariationalGaussian(
    model=prior_gev * gpx.likelihoods.GEV(scale=sigma0, shape=0.0),
    inducing_inputs=inducing_inputs,
)
q_gev = eqx.tree_at(
    lambda q: q.inducing_inputs,
    q_gev,
    paramax.non_trainable(q_gev.inducing_inputs),
)

num_iters_gev = 25 if ci else 500
q_gev_fit, history_gev = gpx.fit(
    model=q_gev,
    objective=lambda q, d: -gpx.objectives.elbo(q, d),
    train_data=data,
    optim=ox.adam(0.05),
    num_iters=num_iters_gev,
    verbose=False,
)

likelihood_gev = q_gev_fit.model.likelihood
print(f"Final ELBO:     {float(-history_gev[-1]):.1f}")
print(f"Fitted scale:   {float(val(likelihood_gev.scale)):.2f} mm")
print(f"Fitted shape:   {float(val(likelihood_gev.shape)):.3f} (truth: {TRUE_SHAPE})")

# %% [markdown]
# ## Posterior return-level maps on a fine grid
#
# To map extreme rainfall across the whole region, including the unmonitored upland
# basin, we evaluate the posterior on a finer $25 \times 33$ grid.
# `spec.inputs_for(fine[["elevation"]])` encodes the fine grid with the same
# standardisation constants learned during training and returns `fine_spec`.
#
# Passing the dense latent posterior to
# [`return_level_samples`](#gpjax.likelihoods.GEV.return_level_samples) draws joint
# spatial samples of the 10-year and 100-year return levels, of shape
# `(num_samples, 2, N_fine)`. [`GridSpec.scatter`](#gpjax.xarray.GridSpec.scatter)
# places those samples directly onto a labelled `xarray.DataArray` over
# `("sample", "return_period", "lat", "lon")`. Taking quantiles along `"sample"`
# yields the posterior median and 90% credible interval at every grid cell.

# %%
fine = make_climate_grid(np.linspace(42.0, 50.0, 25), np.linspace(2.0, 14.0, 33))
x_fine, fine_spec = spec.inputs_for(fine[["elevation"]])
posterior_gev = q_gev_fit.condition(data)
latent_gev_fine = posterior_gev(x_fine)

num_samples = 200 if ci else 1000
return_periods = jnp.array([10.0, 100.0])

key, rl_gev_key = jr.split(key)
rl_gev_draws = likelihood_gev.return_level_samples(
    latent_gev_fine, return_periods, key=rl_gev_key, num_samples=num_samples
)
rl_gev = fine_spec.scatter(
    rl_gev_draws,
    name="return_level",
    dims=("sample", "return_period"),
    coords={"return_period": [10.0, 100.0]},
    attrs={"units": "mm"},
)
rl_gev_quantiles = rl_gev.quantile([0.05, 0.5, 0.95], dim="sample")

true_rl100 = xr.DataArray(
    np.asarray(
        gev_return_level(
            100.0,
            jnp.asarray(fine["true_mu"].values),
            jnp.asarray(fine["true_sigma"].values),
            TRUE_SHAPE,
        )
    ),
    coords=fine.coords,
    dims=("lat", "lon"),
    attrs={"units": "mm"},
)

mu_gev_grid = fine_spec.scatter(latent_gev_fine.mean, name="mu")
rl100_gev_median = rl_gev_quantiles.sel(return_period=100.0, quantile=0.5)
rl100_gev_width = rl_gev_quantiles.sel(
    return_period=100.0, quantile=0.95
) - rl_gev_quantiles.sel(return_period=100.0, quantile=0.05)

mu_rmse_gev = float(np.sqrt(((mu_gev_grid - fine["true_mu"]) ** 2).mean()))
rl100_rmse_gev = float(np.sqrt(((rl100_gev_median - true_rl100) ** 2).mean()))
print(f"Constant-scale GEV location RMSE:   {mu_rmse_gev:.2f} mm")
print(f"Constant-scale GEV 100-yr RL RMSE:  {rl100_rmse_gev:.2f} mm")
print(f"Mean 90% CI width (100-yr RL):      {float(rl100_gev_width.mean()):.1f} mm")

# %% [markdown]
# We plot the 10-year and 100-year return-level maps together with the error in the
# 100-year return level against the true field
# ({numref}`fig-extreme-values-gev-return-levels`). The dashed box marks the
# unmonitored upland gap.


# %%
def add_gap_box(ax):
    """Outline the unmonitored upland basin on a lat-lon map."""
    lon_min = float(observed.lon[gap_lon.start])
    lon_max = float(observed.lon[gap_lon.stop - 1])
    lat_min = float(observed.lat[gap_lat.start])
    lat_max = float(observed.lat[gap_lat.stop - 1])
    ax.add_patch(
        plt.Rectangle(
            (lon_min, lat_min),
            lon_max - lon_min,
            lat_max - lat_min,
            fill=False,
            linestyle="--",
            linewidth=1.5,
            edgecolor="black",
        )
    )


# %% mystnb={"figure": {"caption": "Posterior return-level maps from the constant-scale GEV GP: 10-year return level median (left), 100-year return level median (centre), and 100-year return level error against the true field (right). The dashed box marks the unmonitored upland gap.", "name": "fig-extreme-values-gev-return-levels"}}
rl10_gev_median = rl_gev_quantiles.sel(return_period=10.0, quantile=0.5)
error_lim = 35.0

fig, (ax10, ax100, ax_err) = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

rl10_gev_median.plot(
    ax=ax10, cmap="YlGnBu", cbar_kwargs={"label": "10-yr return level [mm]"}
)
ax10.set_title("10-year return level (median)")

rl100_gev_median.plot(
    ax=ax100, cmap="YlGnBu", cbar_kwargs={"label": "100-yr return level [mm]"}
)
ax100.set_title("100-year return level (median)")
ax100.set_ylabel("")

(rl100_gev_median - true_rl100).plot(
    ax=ax_err,
    cmap="RdBu_r",
    vmin=-error_lim,
    vmax=error_lim,
    cbar_kwargs={"label": "Median minus truth [mm]"},
)
ax_err.set_title("100-year return level error")
ax_err.set_ylabel("")

for ax in (ax10, ax100, ax_err):
    add_gap_box(ax)

plt.show()

# %% [markdown]
# The right panel of {numref}`fig-extreme-values-gev-return-levels` reveals a clear
# west-east bias. The constant-scale GEV fits a single regional scale near 10 mm, so
# it underestimates the 100-year return level on the stormy western slopes (blue) and
# overestimates it on the calmer eastern plains (red). In addition, the 90% credible
# interval is narrow because the constant scale is a point estimate without spatial
# uncertainty. Before we fix this with `HeteroscedasticGEV`, we first show how to
# query exceedance return periods for a fixed hazard threshold.
#
# ## Exceedance return periods for a hazard threshold
#
# Infrastructure planners often ask the inverse question: how often does daily
# rainfall exceed a fixed design threshold, such as $z = 100\text{ mm}$?
# [`return_period_samples`](#gpjax.likelihoods.GEV.return_period_samples) draws
# posterior samples of $T(z)$ at every grid cell. Taking `1.0 / samples` gives
# posterior samples of the annual exceedance probability $P(Y > z)$.
#
# When the shape $\xi$ is negative (a bounded upper tail), a threshold above the
# upper end point $\mu - \sigma / \xi$ produces `inf` return-period samples. Keep
# those samples: `jnp.mean(jnp.isinf(samples), axis=0)` gives the posterior
# probability that the threshold is impossible, and `1.0 / samples` turns `inf` into
# exact zeros.

# %% mystnb={"figure": {"caption": "Posterior median return period (left, logarithmic scale) and median annual exceedance probability (right) for a 100 mm daily rainfall threshold under the constant-scale GEV model.", "name": "fig-extreme-values-return-periods"}}
hazard_threshold = 100.0
key, rp_gev_key = jr.split(key)
rp_gev_draws = likelihood_gev.return_period_samples(
    latent_gev_fine, hazard_threshold, key=rp_gev_key, num_samples=num_samples
)
rp_gev = fine_spec.scatter(
    rp_gev_draws,
    name="return_period",
    dims=("sample",),
    attrs={"units": "years"},
)
rp_gev_median = rp_gev.median("sample")
exceedance_prob_pct = (100.0 / rp_gev).median("sample")

true_rp = gev_return_period(
    hazard_threshold,
    jnp.asarray(fine["true_mu"].values),
    jnp.asarray(fine["true_sigma"].values),
    TRUE_SHAPE,
)

print(
    f"Median return period of {hazard_threshold:.0f} mm: "
    f"{float(rp_gev_median.min()):.1f} yr (wettest cell) to "
    f"{float(rp_gev_median.max()):.1f} yr (driest cell)"
)
print(
    f"True return period of {hazard_threshold:.0f} mm:   "
    f"{float(true_rp.min()):.1f} yr (wettest cell) to "
    f"{float(true_rp.max()):.1f} yr (driest cell)"
)

fig, (ax_rp, ax_prob) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

rp_gev_median.plot(
    ax=ax_rp,
    cmap="viridis_r",
    norm=LogNorm(
        vmin=max(2.0, float(rp_gev_median.min())),
        vmax=float(rp_gev_median.max()),
    ),
    cbar_kwargs={"label": "Return period [years]"},
)
ax_rp.set_title(f"Median return period of {hazard_threshold:.0f} mm")
add_gap_box(ax_rp)

exceedance_prob_pct.plot(
    ax=ax_prob,
    cmap="YlOrRd",
    cbar_kwargs={"label": "Annual exceedance prob. [%]"},
)
ax_prob.set_title(f"Annual probability of exceeding {hazard_threshold:.0f} mm")
ax_prob.set_ylabel("")
add_gap_box(ax_prob)

plt.show()

# %% [markdown]
# ## Spatially varying scale with `HeteroscedasticGEV`
#
# To remove the west-east scale bias seen in
# {numref}`fig-extreme-values-gev-return-levels`, we allow the GEV scale to vary in
# space with [`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV). Two
# independent latent GPs control the location and log-scale while sharing one shape
# parameter $\xi$:
#
# $$
# \begin{aligned}
# f &\sim \mathcal{GP}\big(\mu_0, k_f\big), \qquad
# g \sim \mathcal{GP}\big(\log \sigma_0, k_g\big), \\
# y_i \mid f(x_i), g(x_i) &\sim \operatorname{GEV}\!\big(
#   \mu = f(x_i),\, \sigma = \exp(g(x_i)),\, \xi
# \big).
# \end{aligned}
# $$ (eq-extreme-values-heteroscedastic-model)
#
# Note that a spatially varying location and scale require repeated observations at
# each site (here, 25 annual maxima per station) to be well identified.
#
# GPJax provides [`HeteroscedasticVariationalFamily`](#gpjax.variational_families.HeteroscedasticVariationalFamily)
# and [`heteroscedastic_elbo`](#gpjax.objectives.heteroscedastic_elbo) as an
# unwhitened interface. For GEV likelihoods, however, two
# [`WhitenedVariationalGaussian`](#gpjax.variational_families.WhitenedVariationalGaussian)
# families are easier to train because both latents start cleanly at their Gumbel
# moment mean functions ($\mu_0$ and $\log \sigma_0$) with fixed inducing inputs.
#
# Because all 25 annual maxima at a station share the same latent moments, we evaluate
# both GPs once on the 57 unique stations (`station_inputs`) and gather each
# observation's moments with `station_index` before calling
# [`HeteroscedasticGEV.expected_log_likelihood`](#gpjax.likelihoods.HeteroscedasticGEV.expected_log_likelihood).
# This computes the exact same ELBO while avoiding redundant GP evaluations over
# repeated coordinates.


# %%
class SpatialHeteroscedasticGEV(eqx.Module):
    """Two whitened sparse GPs paired with a HeteroscedasticGEV likelihood."""

    q_f: gpx.variational_families.WhitenedVariationalGaussian
    q_g: gpx.variational_families.WhitenedVariationalGaussian
    likelihood: gpx.likelihoods.HeteroscedasticGEV


def make_whitened_family(prior, z):
    q = gpx.variational_families.WhitenedVariationalGaussian(
        model=prior * gpx.likelihoods.GEV(), inducing_inputs=z
    )
    return eqx.tree_at(
        lambda family: family.inducing_inputs,
        q,
        paramax.non_trainable(q.inducing_inputs),
    )


het_model = SpatialHeteroscedasticGEV(
    q_f=make_whitened_family(
        gpx.gps.Prior(
            mean_function=gpx.mean_functions.Constant(jnp.array(mu0)),
            kernel=gpx.kernels.Matern32(
                lengthscale=jnp.ones(3), variance=jnp.array(100.0)
            ),
        ),
        inducing_inputs,
    ),
    q_g=make_whitened_family(
        gpx.gps.Prior(
            mean_function=gpx.mean_functions.Constant(jnp.array(np.log(sigma0))),
            kernel=gpx.kernels.Matern32(
                lengthscale=jnp.ones(3), variance=jnp.array(0.25)
            ),
        ),
        inducing_inputs,
    ),
    likelihood=gpx.likelihoods.HeteroscedasticGEV(
        shape=0.0, num_points=8 if ci else 12
    ),
)


def heteroscedastic_gev_negative_elbo(model, train_data):
    dist_f = model.q_f.condition(train_data)(station_inputs, covariance="diagonal")
    dist_g = model.q_g.condition(train_data)(station_inputs, covariance="diagonal")
    expected = model.likelihood.expected_log_likelihood(
        train_data.y,
        dist_f.mean[station_index, None],
        dist_f.variance[station_index, None],
        mean_g=dist_g.mean[station_index, None],
        variance_g=dist_g.variance[station_index, None],
    )
    return (
        model.q_f.prior_kl()
        + model.q_g.prior_kl()
        - jnp.sum(expected) * train_data.full_size / train_data.n
    )


num_iters_het = 25 if ci else 600
het_fit, history_het = gpx.fit(
    model=het_model,
    objective=heteroscedastic_gev_negative_elbo,
    train_data=data,
    optim=ox.adam(0.04),
    num_iters=num_iters_het,
    verbose=False,
)

print(f"Constant-scale ELBO:       {float(-history_gev[-1]):.1f}")
print(f"Heteroscedastic GEV ELBO:  {float(-history_het[-1]):.1f}")
print(
    f"Fitted shape:              {float(val(het_fit.likelihood.shape)):.3f} "
    f"(truth: {TRUE_SHAPE})"
)

# %% [markdown]
# We now draw joint posterior return-level samples from
# [`HeteroscedasticGEV.return_level_samples`](#gpjax.likelihoods.HeteroscedasticGEV.return_level_samples).
# Each draw samples both the latent location $f$ and the latent log-scale $g$, so the
# resulting credible intervals include uncertainty from both spatial fields.

# %%
dist_f_fine = het_fit.q_f.condition(data)(x_fine)
dist_g_fine = het_fit.q_g.condition(data)(x_fine)

key, rl_het_key, rp_het_key = jr.split(key, 3)
rl_het_draws = het_fit.likelihood.return_level_samples(
    dist_f_fine,
    dist_g_fine,
    return_periods,
    key=rl_het_key,
    num_samples=num_samples,
)
rl_het = fine_spec.scatter(
    rl_het_draws,
    name="return_level",
    dims=("sample", "return_period"),
    coords={"return_period": [10.0, 100.0]},
    attrs={"units": "mm"},
)
rl_het_quantiles = rl_het.quantile([0.05, 0.5, 0.95], dim="sample")

rp_het_draws = het_fit.likelihood.return_period_samples(
    dist_f_fine,
    dist_g_fine,
    hazard_threshold,
    key=rp_het_key,
    num_samples=num_samples,
)
rp_het_median = fine_spec.scatter(
    rp_het_draws,
    name="return_period",
    dims=("sample",),
    attrs={"units": "years"},
).median("sample")

mu_het_grid = fine_spec.scatter(dist_f_fine.mean, name="mu")
sigma_het_grid = fine_spec.scatter(
    jnp.exp(dist_g_fine.mean), name="sigma", attrs={"units": "mm"}
)
rl100_het_median = rl_het_quantiles.sel(return_period=100.0, quantile=0.5)
rl100_het_width = rl_het_quantiles.sel(
    return_period=100.0, quantile=0.95
) - rl_het_quantiles.sel(return_period=100.0, quantile=0.05)

mu_rmse_het = float(np.sqrt(((mu_het_grid - fine["true_mu"]) ** 2).mean()))
sigma_rmse_het = float(np.sqrt(((sigma_het_grid - fine["true_sigma"]) ** 2).mean()))
rl100_rmse_het = float(np.sqrt(((rl100_het_median - true_rl100) ** 2).mean()))

print(
    f"Location RMSE:   {mu_rmse_gev:.2f} mm (GEV) -> "
    f"{mu_rmse_het:.2f} mm (HeteroscedasticGEV)"
)
print(f"Scale RMSE:      {sigma_rmse_het:.2f} mm (HeteroscedasticGEV)")
print(
    f"100-yr RL RMSE:  {rl100_rmse_gev:.2f} mm (GEV) -> "
    f"{rl100_rmse_het:.2f} mm (HeteroscedasticGEV)"
)
print(
    f"90% CI width:    {float(rl100_gev_width.mean()):.1f} mm (GEV) -> "
    f"{float(rl100_het_width.mean()):.1f} mm (HeteroscedasticGEV)"
)
print(
    f"100 mm return period (HeteroscedasticGEV): "
    f"{float(rp_het_median.min()):.1f} yr (wettest cell) to "
    f"{float(rp_het_median.max()):.1f} yr (driest cell)"
)

# %% [markdown]
# Comparing {numref}`fig-extreme-values-heteroscedastic-comparison` against
# {numref}`fig-extreme-values-gev-return-levels` shows the impact of modelling a
# spatially varying scale. The inferred scale recovers the west-east gradient, the
# 100-year return-level error drops sharply across the whole region, and the 90%
# credible interval widens inside the unmonitored upland gap and over the stormy
# western slopes.

# %% mystnb={"figure": {"caption": "Heteroscedastic GEV posterior on the fine grid: inferred GEV scale median (left), 100-year return level error on the same colour scale as the constant-scale model (centre), and 90% credible interval width for the 100-year return level (right).", "name": "fig-extreme-values-heteroscedastic-comparison"}}
fig, (ax_sig, ax_err, ax_ci) = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

sigma_het_grid.plot(ax=ax_sig, cmap="magma_r", cbar_kwargs={"label": "Scale [mm]"})
ax_sig.set_title("Inferred GEV scale")

(rl100_het_median - true_rl100).plot(
    ax=ax_err,
    cmap="RdBu_r",
    vmin=-error_lim,
    vmax=error_lim,
    cbar_kwargs={"label": "Median minus truth [mm]"},
)
ax_err.set_title("100-year return level error")
ax_err.set_ylabel("")

rl100_het_width.plot(
    ax=ax_ci, cmap="viridis", cbar_kwargs={"label": "90% CI width [mm]"}
)
ax_ci.set_title("100-year return level 90% CI width")
ax_ci.set_ylabel("")

for ax in (ax_sig, ax_err, ax_ci):
    add_gap_box(ax)

plt.show()

# %% [markdown]
# ## Site-level return-level curves
#
# Finally, we inspect full return-level curves across return periods from 2 to 200
# years at two contrasting sites ({numref}`fig-extreme-values-return-level-curves`):
# a wet windward upland site and a drier eastern lowland site. At both sites,
# `HeteroscedasticGEV` tracks the true curve closely across the entire tail and
# provides realistic uncertainty bands that grow with return period.

# %% mystnb={"figure": {"caption": "Return-level curves (median and 90% credible interval) at a wet windward upland site (left) and a drier eastern lowland site (right), comparing the constant-scale GEV GP, the heteroscedastic GEV GP, and the true GEV curve.", "name": "fig-extreme-values-return-level-curves"}}
curve_periods = jnp.geomspace(2.0, 200.0, 40)
sites = [
    ("Wet windward upland", 46.5, 5.0),
    ("Dry eastern lowland", 43.0, 12.5),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)

for ax, (label, site_lat, site_lon) in zip(axes, sites, strict=True):
    site_elev = float(elevation_at(site_lat, site_lon))
    site_ds = xr.Dataset(
        {"elevation": (("site",), [site_elev])},
        coords={"lat": ("site", [site_lat]), "lon": ("site", [site_lon])},
    )
    x_site, _ = spec.inputs_for(site_ds)

    key, k_gev, k_het = jr.split(key, 3)
    curve_gev = likelihood_gev.return_level_samples(
        posterior_gev(x_site), curve_periods, key=k_gev, num_samples=num_samples
    )[:, :, 0]
    curve_het = het_fit.likelihood.return_level_samples(
        het_fit.q_f.condition(data)(x_site),
        het_fit.q_g.condition(data)(x_site),
        curve_periods,
        key=k_het,
        num_samples=num_samples,
    )[:, :, 0]

    true_curve = gev_return_level(
        curve_periods,
        float(true_location_at(site_lat, site_lon, site_elev)),
        float(np.exp(true_log_scale_at(site_lat, site_lon, site_elev))),
        TRUE_SHAPE,
    )

    q_gev_site = jnp.quantile(curve_gev, jnp.array([0.05, 0.5, 0.95]), axis=0)
    q_het_site = jnp.quantile(curve_het, jnp.array([0.05, 0.5, 0.95]), axis=0)

    ax.plot(
        curve_periods, true_curve, "--", color="black", linewidth=1.8, label="Truth"
    )
    ax.plot(
        curve_periods,
        q_gev_site[1],
        color=cols[0],
        linewidth=2.0,
        label="GEV (constant scale)",
    )
    ax.fill_between(
        curve_periods, q_gev_site[0], q_gev_site[2], color=cols[0], alpha=0.2
    )
    ax.plot(
        curve_periods,
        q_het_site[1],
        color=cols[1],
        linewidth=2.0,
        label="HeteroscedasticGEV",
    )
    ax.fill_between(
        curve_periods, q_het_site[0], q_het_site[2], color=cols[1], alpha=0.25
    )

    ax.set_xscale("log")
    ax.set_xlabel("Return period [years]")
    ax.set_title(f"{label} ({site_elev:.0f} m)")
    ax.legend(loc="upper left")

axes[0].set_ylabel("Return level [mm]")
plt.show()

# %% [markdown]
# ## When to choose `GEV` vs `HeteroscedasticGEV`
#
# - Start with [`GEV`](#gpjax.likelihoods.GEV) when records are short, stations have
#   few repeated years, or the spread of maxima is roughly uniform across the domain.
# - Move to [`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV) when
#   stations have many years of block maxima and empirical spreads differ clearly
#   across regions or elevations, as in {numref}`fig-extreme-values-observed-data`.
# - To include a climate-change covariate such as global mean surface temperature in
#   the GEV location, add it as an input column with a `Linear` kernel on that column
#   and compare two climate states with paired dense samples from
#   [`return_period_samples`](#gpjax.likelihoods.GEV.return_period_samples).
#
# ## References
#
# - Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*.
#   Springer-Verlag, London.
# - Cooley, D., Nychka, D. and Naveau, P. (2007). Bayesian spatial modeling of
#   extreme precipitation return levels. *Journal of the American Statistical
#   Association*, 102(479), 824-840.
# - Davison, A. C., Padoan, S. A. and Ribatet, M. (2012). Statistical modeling of
#   spatial extremes. *Statistical Science*, 27(2), 161-186.
#
# ## System configuration

# %%
# %reload_ext watermark
# %watermark -n -u -v -iv -w -a 'Thomas Pinder'
