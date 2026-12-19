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
# # Spatio-Temporal Markovian GPs with xarray
#
# Download this notebook: {nb-download}`spatiotemporal_gp.ipynb`
#
# Climate and environmental datasets often form space-time grids with missing
# cells from clouds, sensor outages, or irregular sampling. A dense GP over
# $N_t$ time steps and $M_s$ spatial points costs $\mathcal{O}(N_t^3 M_s^3)$.
#
# `SpatioTemporalVariationalGaussian` combines a Markovian temporal kernel
# $k_t$ with a spatial kernel $k_s$ over $M_s$ spatial inducing points. By
# assimilating spatial CVI sites with a block square-root Kalman smoother,
# inference scales as $\mathcal{O}(N_t M_s^3 d_t^3)$ — linear in time — and
# supports both Gaussian and non-Gaussian likelihoods.
#
# In this notebook, we:
#
# 1. build a gridded `xarray.Dataset` with missing days and spatial gaps,
# 2. convert it with `gpjax.xarray.from_xarray_spatiotemporal`,
# 3. fit `SpatioTemporalVariationalGaussian` with `fit_spatiotemporal`, and
# 4. infill the full grid back into a labelled `xarray.Dataset`.

# %% tags=["remove-cell"]
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

ci = os.environ.get("GPJAX_DOCS_CI") == "1"

# %%
import gpjax as gpx
from gpjax.state_space import (
    SpatioTemporalVariationalGaussian,
    fit_spatiotemporal,
)
from gpjax.xarray import Standardise, from_xarray_spatiotemporal
from jax import config
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax as ox
import xarray as xr

config.update("jax_enable_x64", True)

# %% [markdown]
# ## Build a gridded space-time dataset with gaps
#
# We simulate a smooth temperature anomaly field across time, latitude, and
# longitude, then mask out a two-day outage and a spatial patch.

# %%
n_times = 10 if ci else 24
times = np.array(
    [np.datetime64("2024-06-01") + np.timedelta64(i, "D") for i in range(n_times)]
)
lats = np.linspace(-30.0, 30.0, 4 if ci else 6)
lons = np.linspace(-20.0, 40.0, 4 if ci else 6)

t_days = np.arange(n_times, dtype=np.float64)
T, LA, LO = np.meshgrid(t_days, lats, lons, indexing="ij")
true_field = (
    1.5 * np.sin(2.0 * np.pi * T / 14.0) * np.cos(np.deg2rad(LA))
    + 0.8 * np.cos(np.deg2rad(LO))
)
rng = np.random.default_rng(42)
observed = true_field + 0.15 * rng.standard_normal(true_field.shape)

# Mask out two full days and one spatial corner on half of the days.
observed[n_times // 2 : n_times // 2 + 2, :, :] = np.nan
observed[::2, :2, :2] = np.nan

ds = xr.Dataset(
    {"anomaly": (("time", "lat", "lon"), observed)},
    coords={"time": times, "lat": lats, "lon": lons},
)

# %% [markdown]
# ## Convert and fit the spatio-temporal model
#
# `from_xarray_spatiotemporal` converts `datetime64` coordinates into days,
# standardises latitude and longitude, and turns every `NaN` cell into a mask
# entry.

# %%
st_data, spec = from_xarray_spatiotemporal(
    ds,
    target="anomaly",
    time_dim="time",
    spatial_inputs=["lat", "lon"],
    transforms=[Standardise()],
)

# Choose a spatial inducing subset from the encoded spatial grid.
stride = 2 if not ci else 3
z_space = st_data.spatial_inputs[0, ::stride, :]

q = SpatioTemporalVariationalGaussian(
    temporal_kernel=gpx.kernels.Matern32(lengthscale=5.0, variance=1.5),
    spatial_kernel=gpx.kernels.RBF(lengthscale=1.2, variance=1.0),
    likelihood=gpx.likelihoods.Gaussian(obs_stddev=0.2),
    time_grid=st_data.time_grid,
    spatial_inducing=z_space,
)

num_iters = 5 if ci else 25
fitted, history = fit_spatiotemporal(
    model=q,
    train_data=st_data,
    optim=ox.adam(0.03),
    natgrad_lr=1.0,
    num_iters=num_iters,
    verbose=False,
)

# %% [markdown]
# ## Infill the space-time grid
#
# `spec.predict` runs the block temporal smoother once across the time grid and
# returns a labelled `xarray.Dataset` with `mean` and `variance` fields.

# %%
posterior = fitted | st_data
pred_ds = spec.predict(posterior, ds)

missing_day = n_times // 2
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True, sharey=True)
vmin, vmax = float(np.min(true_field)), float(np.max(true_field))

axes[0].pcolormesh(lons, lats, true_field[missing_day], vmin=vmin, vmax=vmax)
axes[0].set_title("Truth (held-out day)")
axes[1].pcolormesh(
    lons, lats, pred_ds["mean"].isel(time=missing_day).values, vmin=vmin, vmax=vmax
)
axes[1].set_title("ST-SVGP mean")
axes[2].pcolormesh(lons, lats, np.sqrt(pred_ds["variance"].isel(time=missing_day).values))
axes[2].set_title("ST-SVGP std dev")
for ax in axes:
    ax.set_xlabel("Longitude")
axes[0].set_ylabel("Latitude")
plt.tight_layout()

rmse = float(np.sqrt(np.mean((pred_ds["mean"].values - true_field) ** 2)))
print(f"Full-grid RMSE: {rmse:.3f}")
