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
# # Spatio-Temporal Markovian GPs on Global Temperature Anomalies
#
# Download this notebook: {nb-download}`spatiotemporal_gp.ipynb`
#
# Climate records form three-dimensional space-time grids with missing cells
# from clouds, polar coverage gaps, and sensor outages. A dense GP over $N_t$
# timestamps and $R$ spatial grid cells costs $\mathcal{O}(N_t^3 R^3)$ — for
# 36 months on a $5^\circ$ global grid ($95{,}904$ cells), forming the Gram
# matrix alone needs more than $70\text{ GB}$ of memory.
#
# [`SpatioTemporalVariationalGaussian`](../reference/state_space.md) pairs a
# Markovian temporal kernel $k_t$ with a spatial kernel $k_s$ over $M_s$
# spatial inducing points. A block square-root Kalman smoother assimilates
# spatial CVI sites in $\mathcal{O}(N_t M_s^3 d_t^3)$ time — linear in time —
# while [`from_xarray_spatiotemporal`](../reference/xarray.md) keeps labelled
# `xarray` coordinates, `datetime64` axes, and `UnitSphere` geometry intact.
#
# In this notebook, we infill 36 months (2022–2024) of real global surface air
# temperature anomalies from the
# [NCEP-NCAR Reanalysis 1](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
# (Kalnay et al., 1996) across three realistic failure modes:
#
# 1. random cell dropouts (25% of every month, like cloud cover),
# 2. a three-month regional blackout across the North Atlantic and Europe
#    (Oct–Dec 2023), and
# 3. a full held-out month across the entire globe (July 2024).

# %% tags=["remove-cell"]
import logging

# The build host may not have the ledger fonts (Public Sans, Spectral); hide
# matplotlib's font fallback messages.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: set GPJAX_DOCS_CI=1 to reduce optimisation iterations while
# keeping the full global 5-degree spatial grid intact.
ci = os.environ.get("GPJAX_DOCS_CI") == "1"

# %%
from pathlib import Path

from jax import config
import jax.numpy as jnp
from jaxtyping import install_import_hook
import matplotlib.pyplot as plt
import numpy as np
import optax as ox
import paramax
import xarray as xr

config.update("jax_enable_x64", True)

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx
    from gpjax.parameters import Real, val
    from gpjax.state_space import (
        SpatioTemporalVariationalGaussian,
        fit_spatiotemporal,
    )
    from gpjax.xarray import UnitSphere, from_xarray_spatiotemporal

gpx.plotting.use_style()
rng = np.random.default_rng(42)

# %% [markdown]
# ## A 36-month global temperature anomaly cube
#
# We load monthly near-surface air temperature anomalies for January 2022 to
# December 2024, computed relative to the 1991–2020 calendar-month mean on a
# $5^\circ$ global grid ($36 \times 37 \times 72 = 95{,}904$ cells).
#
# NCEP-NCAR Reanalysis 1 data provided by the NOAA PSL, Boulder, Colorado, USA,
# from their website at <https://psl.noaa.gov>.

# %%
nc_candidates = [
    Path("docs/examples/data/ncep_air_monthly_anomaly_2022_2024.nc"),
    Path("data/ncep_air_monthly_anomaly_2022_2024.nc"),
]
nc_path = next(path for path in nc_candidates if path.exists())
reanalysis = xr.open_dataset(nc_path)
truth = reanalysis["tas_anomaly"].astype(float)
print(f"Grid shape: {dict(truth.sizes)} ({truth.size:,} space-time cells)")

# %% [markdown]
# ## Structured missing data
#
# We remove observations in three overlapping patterns so the model must borrow
# strength across both space and time:
#
# - 25% of cells at random in every month,
# - the North Atlantic and Europe ($30^\circ\text{N}$–$70^\circ\text{N}$,
#   $60^\circ\text{W}$–$40^\circ\text{E}$) for three consecutive months
#   (October–December 2023), and
# - the entire globe in July 2024.

# %%
observed = truth.copy(deep=True)
random_keep = rng.uniform(size=truth.shape) >= 0.25
observed = observed.where(random_keep)

regional_gap = (
    (truth["time"] >= np.datetime64("2023-10-01"))
    & (truth["time"] <= np.datetime64("2023-12-31"))
    & (truth["lat"] >= 30.0)
    & (truth["lat"] <= 70.0)
    & (truth["lon"] >= -60.0)
    & (truth["lon"] <= 40.0)
)
full_month_gap = truth["time"] == np.datetime64("2024-07-01")
observed = observed.where(~regional_gap & ~full_month_gap)

held_out_mask = np.isnan(observed.values)
print(
    f"Observed: {(~held_out_mask).sum():,} cells | "
    f"Held out: {held_out_mask.sum():,} cells "
    f"({100.0 * held_out_mask.mean():.1f}%)"
)

# %% [markdown]
# ## Encode on the unit sphere and place inducing points
#
# `from_xarray_spatiotemporal` encodes `datetime64` timestamps as days since
# January 2022, transforms `(lat, lon)` onto the unit sphere with `UnitSphere`
# (removing polar distortion and the antimeridian seam), and marks every `NaN`
# cell in `st_data.mask`.
#
# We place spatial inducing points uniformly on the unit sphere with a
# Fibonacci lattice and freeze them with `paramax.non_trainable` so coverage
# stays uniform over the globe during hyperparameter training.

# %%
st_data, spec = from_xarray_spatiotemporal(
    observed.rename("tas_anomaly").to_dataset(),
    target="tas_anomaly",
    time_dim="time",
    spatial_inputs=["lat", "lon"],
    transforms=[UnitSphere(lat="lat", lon="lon")],
)


def fibonacci_sphere(num_points: int) -> np.ndarray:
    """Return ``num_points`` nearly uniform points on the unit sphere."""
    idx = np.arange(num_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / num_points)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    return np.column_stack(
        [
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ]
    )


num_spatial_inducing = 48 if ci else 64
z_sphere = jnp.asarray(fibonacci_sphere(num_spatial_inducing))

# %% [markdown]
# ## Fit the spatio-temporal Markovian GP
#
# We pair a temporal Matérn-3/2 kernel (capturing month-to-month climate
# persistence) with a spatial Matérn-3/2 kernel on chord distance (in Earth
# radii) and a constant mean function. Each iteration of `fit_spatiotemporal`
# runs one exact CVI site step (`natgrad_lr=1.0`) and one Adam step on the
# kernel, mean, and noise hyperparameters.

# %%
model = SpatioTemporalVariationalGaussian(
    temporal_kernel=gpx.kernels.Matern32(lengthscale=60.0, variance=2.0),
    spatial_kernel=gpx.kernels.Matern32(lengthscale=0.5, variance=1.5),
    likelihood=gpx.likelihoods.Gaussian(obs_stddev=1.0),
    mean_function=gpx.mean_functions.Constant(),
    time_grid=st_data.time_grid,
    spatial_inducing=paramax.non_trainable(Real(z_sphere)),
)

num_iters = 10 if ci else 20
fitted, history = fit_spatiotemporal(
    model=model,
    train_data=st_data,
    optim=ox.adam(0.05),
    natgrad_lr=1.0,
    num_iters=num_iters,
    verbose=False,
)

print(
    f"Temporal lengthscale: {float(val(fitted.temporal_kernel.lengthscale)):.1f} days\n"
    f"Spatial lengthscale:  {float(val(fitted.spatial_kernel.lengthscale)):.2f} Earth radii\n"
    f"Observation std dev:  {float(val(fitted.likelihood.obs_stddev)):.2f} K"
)

# %% [markdown]
# ## Infill the complete space-time grid and score held-out gaps
#
# `spec.predict` runs the block Kalman smoother once across the 36 timestamps
# and projects onto all $2{,}664$ spatial cells per month, returning a labelled
# `xarray.Dataset`.

# %%
posterior = fitted | st_data
pred_ds = spec.predict(posterior, reanalysis)

obs_var = float(val(fitted.likelihood.obs_stddev)) ** 2
predictive_std = np.sqrt(pred_ds["variance"] + obs_var)
error = pred_ds["mean"] - truth
baseline_mean = float(observed.mean())

for label, region in [
    ("All held-out cells", held_out_mask),
    ("Regional blackout (Oct-Dec 2023)", regional_gap.values),
    ("Held-out globe (Jul 2024)", (truth["time"] == np.datetime64("2024-07-01")).broadcast_like(truth).values),
]:
    gp_rmse = float(np.sqrt(np.mean(error.values[region] ** 2)))
    base_rmse = float(np.sqrt(np.mean((baseline_mean - truth.values[region]) ** 2)))
    within_2sd = float(np.mean(np.abs(error.values[region]) <= 2.0 * predictive_std.values[region]))
    print(
        f"{label:34s} | ST-SVGP RMSE: {gp_rmse:.2f} K "
        f"(baseline: {base_rmse:.2f} K) | within 2 sd: {within_2sd:.0%}"
    )

# %% [markdown]
# ## Visualising the regional blackout (November 2023)
#
# In the middle of the three-month North Atlantic and Europe blackout, the
# model infills both the random gaps and the continental-scale hole, while the
# posterior standard deviation clearly rises inside the unobserved box.

# %%
anomaly_style = dict(
    cmap="RdBu_r",
    vmin=-4.0,
    vmax=4.0,
    cbar_kwargs={"label": "Anomaly [K]"},
)
error_style = dict(
    cmap="PuOr_r",
    vmin=-3.0,
    vmax=3.0,
    cbar_kwargs={"label": "Error [K]"},
)
std_style = dict(
    cmap="magma_r",
    cbar_kwargs={"label": "Latent std dev [K]"},
)

nov_2023 = np.datetime64("2023-11-01")
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
observed.sel(time=nov_2023).plot(ax=axes[0], **anomaly_style)
axes[0].set_title("Observed (Nov 2023 blackout)")
pred_ds["mean"].sel(time=nov_2023).plot(ax=axes[1], **anomaly_style)
axes[1].set_title("ST-SVGP predictive mean")
np.sqrt(pred_ds["variance"].sel(time=nov_2023)).plot(ax=axes[2], **std_style)
axes[2].set_title("ST-SVGP latent std dev")
for ax in axes[1:]:
    ax.set_ylabel("")
plt.show()

# %% [markdown]
# ## Visualising a completely held-out month (July 2024)
#
# Every cell in July 2024 is masked out. The Markovian smoother reconstructs
# the global anomaly pattern by borrowing strength from June and August 2024.

# %%
jul_2024 = np.datetime64("2024-07-01")
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
truth.sel(time=jul_2024).plot(ax=axes[0], **anomaly_style)
axes[0].set_title("Truth (Jul 2024, fully held out)")
pred_ds["mean"].sel(time=jul_2024).plot(ax=axes[1], **anomaly_style)
axes[1].set_title("ST-SVGP predictive mean")
error.sel(time=jul_2024).plot(ax=axes[2], **error_style)
axes[2].set_title("Predictive mean minus truth")
for ax in axes[1:]:
    ax.set_ylabel("")
plt.show()

# %% [markdown]
# ## Temporal uncertainty across the blackout and global mean trajectory
#
# At a single location inside the North Atlantic/Europe gap ($50^\circ\text{N}$,
# $10^\circ\text{W}$), the credible band widens during the three-month blackout
# and the July 2024 outage. Across the globe, the area-weighted mean anomaly
# tracks the 2023–2024 warming surge closely.

# %%
def global_mean(field: xr.DataArray) -> xr.DataArray:
    """Cosine-latitude area-weighted global mean at each timestamp."""
    weights = np.cos(np.deg2rad(field["lat"]))
    return field.weighted(weights).mean(["lat", "lon"])


cell_lat, cell_lon = 50.0, -10.0
cell_truth = truth.sel(lat=cell_lat, lon=cell_lon, method="nearest")
cell_obs = observed.sel(lat=cell_lat, lon=cell_lon, method="nearest")
cell_mean = pred_ds["mean"].sel(lat=cell_lat, lon=cell_lon, method="nearest")
cell_sd = predictive_std.sel(lat=cell_lat, lon=cell_lon, method="nearest")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.8))

t_vals = truth["time"].values
ax1.axvspan(
    np.datetime64("2023-10-01"),
    np.datetime64("2023-12-31"),
    alpha=0.14,
    color="grey",
    label="Regional blackout",
)
ax1.fill_between(
    t_vals,
    (cell_mean - 1.96 * cell_sd).values,
    (cell_mean + 1.96 * cell_sd).values,
    alpha=0.22,
    label="95% predictive band",
)
ax1.plot(t_vals, cell_truth.values, lw=1.4, ls="--", color="black", label="Truth")
ax1.plot(t_vals, cell_mean.values, lw=2.0, label="ST-SVGP mean")
ax1.scatter(t_vals, cell_obs.values, s=22, zorder=4, label="Observed")
ax1.set_title(f"Local trajectory ({cell_lat:.0f}°N, {abs(cell_lon):.0f}°W)")
ax1.set_ylabel("Temperature anomaly [K]")
ax1.legend(frameon=False, fontsize=8)

gm_truth = global_mean(truth)
gm_pred = global_mean(pred_ds["mean"])
ax2.plot(t_vals, gm_truth.values, lw=1.6, ls="--", color="black", label="Truth")
ax2.plot(t_vals, gm_pred.values, lw=2.2, label="ST-SVGP global mean")
ax2.axvline(jul_2024, color="grey", ls=":", lw=1.2, label="Held-out month (Jul 2024)")
ax2.set_title("Global area-weighted mean anomaly (2022–2024)")
ax2.set_ylabel("Global mean anomaly [K]")
ax2.legend(frameon=False, fontsize=8)

fig.autofmt_xdate()
plt.show()
