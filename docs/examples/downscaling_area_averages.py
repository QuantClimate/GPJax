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
# # Downscaling Area Averages
#
# Download this notebook: {nb-download}`downscaling_area_averages.ipynb`
#
# A value on a grid is often not the value of the field at a point. The output of
# a climate model, a satellite product and a regridded analysis all give the
# *mean* of the field over a grid cell. The mean over a cell is smoother than the
# field: it is lower than the field at a peak and higher in a trough.
#
# A GP that reads each cell mean as the value at the centre of the cell learns
# this smoother field. In this notebook we tell the GP what the data are. We
#
# 1. make 10° cell means from a 2.5° temperature field,
# 2. fit one GP that reads each mean as a value at a point, and one GP that reads
#    it as an average over the cell, and
# 3. predict the 2.5° field with both, and compare each with the truth.
#
# To get a fine field from coarse cell means is called *downscaling*. The notebook
# uses the [`gpjax.xarray`](../reference/xarray.md) module, which
# [Working with Gridded Data](xarray_workflow.py) introduces. It needs the
# optional extra: `pip install "gpjax[xarray]"`.

# %% tags=["remove-cell"]
import logging

# The build host may not have the ledger fonts (Public Sans, Spectral); hide
# matplotlib's font fallback messages.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %%
from pathlib import Path

from jax import config
import jax.numpy as jnp
from jaxtyping import install_import_hook
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

config.update("jax_enable_x64", True)

with install_import_hook("gpjax", "beartype.beartype"):
    import gpjax as gpx
    from gpjax.parameters import val
    from gpjax.xarray import (
        CellAverage,
        UnitSphere,
        from_xarray,
    )

gpx.plotting.use_style()

# %% [markdown]
# ## From a fine field to cell means
#
# We use the 2024 near-surface air temperature anomaly of the
# [NCEP-NCAR Reanalysis 1](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
# (Kalnay et al., 1996), on its 2.5° grid.
# [Infilling Global Surface Temperature](infilling_surface_temperature.py)
# describes the data. This field is the truth that we try to get back.
#
# NCEP-NCAR Reanalysis 1 data provided by the NOAA PSL, Boulder, Colorado, USA,
# from their website at <https://psl.noaa.gov>.

# %%
nc_candidates = [
    Path("docs/examples/data/ncep_air_anomaly_2024.nc"),
    Path("data/ncep_air_anomaly_2024.nc"),
]
nc_path = next(path for path in nc_candidates if path.exists())
truth = xr.open_dataset(nc_path)["tas_anomaly"].astype(float)

# %% [markdown]
# Each observation is the mean of the truth over a block of 4 × 4 grid points,
# which is a cell of 10° × 10°. A grid point near a pole stands for a smaller area
# than one at the equator, so the mean weights each grid point by the cosine of
# its latitude.

# %%
area = np.cos(np.deg2rad(truth["lat"]))


def cell_means(field: xr.DataArray) -> xr.DataArray:
    """Area-weighted mean of the field over each 10° cell."""
    blocks = dict(lat=4, lon=4, boundary="trim")
    total = (field * area).coarsen(**blocks).sum()
    return total / area.broadcast_like(field).coarsen(**blocks).sum()


coarse = cell_means(truth).rename("tas").to_dataset()
coarse["tas"].attrs["units"] = "K"
print(f"2.5° grid: {dict(truth.sizes)}, 10° cells: {dict(coarse.sizes)}")

anomaly_style = dict(cmap="RdBu_r", vmin=-4.0, vmax=4.0)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
truth.plot(ax=axes[0], **anomaly_style)
axes[0].set_title("Truth, 2.5°")
coarse["tas"].plot(ax=axes[1], **anomaly_style)
axes[1].set_title("Observations: 10° cell means")
axes[1].set_ylabel("")
plt.show()

# %% [markdown]
# ## A cell mean as a value at a point
#
# The first model is the usual one. `from_xarray` gives one row for each cell,
# with the centre of the cell as its input. The
# [`UnitSphere`](#gpjax.xarray.UnitSphere) transform replaces `lat` and `lon` with
# a point on the unit sphere, so the kernel has no seam and no pole, and its
# lengthscale is in Earth radii.

# %%
point_data, point_spec = from_xarray(
    coarse, target="tas", inputs=["lat", "lon"], transforms=[UnitSphere()]
)
print(point_data)


# %%
def base_kernel() -> gpx.kernels.Matern32:
    return gpx.kernels.Matern32(lengthscale=jnp.array(0.3), variance=1.0)


def fit_model(kernel: gpx.kernels.AbstractKernel, train_data: gpx.Dataset):
    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Constant(jnp.array([0.5])), kernel=kernel
    )
    model = prior * gpx.likelihoods.Gaussian(obs_stddev=jnp.array(0.1))
    model, _ = gpx.fit_scipy(
        model=model,
        objective=lambda candidate, train_data: (
            -gpx.objectives.conjugate_mll(candidate, train_data)
        ),
        train_data=train_data,
        verbose=False,
    )
    return model


point_model = fit_model(base_kernel(), point_data)

# %% [markdown]
# ## A cell mean as an average over the cell
#
# The second model reads the same numbers as what they are. Let $A_i$ be cell
# $i$. Its observation is the mean of the latent field $f$ over the cell,
#
# $$
# y_i = \frac{1}{|A_i|} \int_{A_i} f(\mathbf{x}) \, \mathrm{d}\mathbf{x}
# + \varepsilon_i .
# $$ (eq-downscaling-observation)
#
# An integral of a GP is Gaussian, so the cell means and the field at any point
# are jointly Gaussian. If $f$ has the kernel $k$, the covariance between two
# cell means is the average of $k$ over the two cells, and the covariance between
# a cell mean and $f(\mathbf{x})$ is the average of $k(\mathbf{x}, \cdot)$ over
# the cell. We replace each integral with a sum over $Q$ quadrature points
# $\mathbf{x}_{iq}$ in the cell, with weights $w_{iq}$ that sum to one:
#
# $$
# \operatorname{Cov}[y_i, y_j] \approx \sum_{q=1}^{Q} \sum_{q'=1}^{Q}
# w_{iq} \, w_{jq'} \, k(\mathbf{x}_{iq}, \mathbf{x}_{jq'}).
# $$ (eq-downscaling-covariance)
#
# The points and the weights of a cell are its {term}`support`. A
# [`CellAverage`](#gpjax.xarray.CellAverage) makes them: here 3 × 3 points in each
# cell, weighted by the cosine of their latitude because `lat` is a latitude.
# `from_xarray` finds the bounds of each cell from the coordinates of the grid.

# %%
cell_average = CellAverage(["lat", "lon"], num_points=3, latitude="lat")
cell_data, cell_spec = from_xarray(
    coarse,
    target="tas",
    inputs=["lat", "lon"],
    transforms=[UnitSphere()],
    support=cell_average,
)
print(cell_data)
print(cell_spec)

# %% [markdown]
# Each row of `X` now holds the support of one cell: nine points on the unit
# sphere, then nine weights. The [`Averaged`](#gpjax.kernels.Averaged) kernel
# reads these rows and computes {eq}`eq-downscaling-covariance` from the kernel of
# the latent field. It needs the number of values of one point, which is three.
# Nothing else in the model changes.

# %%
averaged_kernel = gpx.kernels.Averaged(base_kernel(), n_dims=len(cell_spec.columns))
cell_model = fit_model(averaged_kernel, cell_data)

# %% [markdown]
# Both lengthscales belong to a Matérn-3/2 kernel, but they do not describe the
# same field. The first is that of the cell means. The second is that of the
# field under the cell means.

# %%
earth_radius_km = 6371.0
point_lengthscale = float(val(point_model.prior.kernel.lengthscale))
cell_lengthscale = float(val(cell_model.prior.kernel.base_kernel.lengthscale))
print(f"Lengthscale, values at points: {point_lengthscale * earth_radius_km:.0f} km")
print(f"Lengthscale, cell averages:    {cell_lengthscale * earth_radius_km:.0f} km")

# %% [markdown]
# The field has the shorter lengthscale. A mean over a cell is smoother than the
# field, so the model that reads each mean as a value learns a field that is too
# smooth.
#
# ## Predicting the fine field
#
# A model that was conditioned on cell averages predicts the field at points:
# `spec.predict` gives it ordinary points, and the `Averaged` kernel takes a point
# as a support of one point. We predict the latent field, without observation
# noise, on the 2.5° grid of the truth.


# %%
def predict(model, train_data: gpx.Dataset, spec, grid: xr.Dataset, **kwargs):
    posterior = model.condition(train_data)
    return spec.predict(
        lambda x: posterior(x, covariance="diagonal"), grid, chunk_size=2048, **kwargs
    )


fine_grid = truth.to_dataset()
from_points = predict(point_model, point_data, point_spec, fine_grid)
from_averages = predict(cell_model, cell_data, cell_spec, fine_grid)

# %% [markdown]
# We have the truth, so we can score both predictions: the root-mean-square
# error, weighted by area, and the fraction of the truth that is within two
# predictive standard deviations. For a calibrated model that fraction is about
# 95%.


# %%
def score(prediction: xr.Dataset, label: str) -> None:
    error = prediction["tas_mean"] - truth
    rmse = float(np.sqrt((error**2).weighted(area).mean()))
    within = abs(error) < 2.0 * np.sqrt(prediction["tas_variance"])
    coverage = float(within.astype(float).weighted(area).mean())
    print(f"{label}: RMSE {rmse:.3f} K, within 2 sd {coverage:.0%}")


score(from_points, "Values at points")
score(from_averages, "Cell averages   ")

# %% [markdown]
# The model of cell averages has the lower error, and the fraction of the truth
# inside its two standard deviations is nearer to 95%. The model of values at
# points is too confident: it takes each cell mean as an exact value of the field
# at the centre of the cell.
#
# The maps of the error show where the two predictions differ. Both have their
# largest errors where the truth changes over a distance that is less than one
# cell, such as along the Andes and over the Tibetan Plateau. One mean for each
# cell does not hold that detail.

# %%
error_style = dict(
    cmap="PuOr_r", vmin=-1.5, vmax=1.5, cbar_kwargs={"label": "Error [K]"}
)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
(from_points["tas_mean"] - truth).plot(ax=axes[0], **error_style)
axes[0].set_title("Error, values at points")
(from_averages["tas_mean"] - truth).plot(ax=axes[1], **error_style)
axes[1].set_title("Error, cell averages")
axes[1].set_ylabel("")
plt.show()

# %% [markdown]
# A line of constant latitude shows the difference more directly. The steps are
# the observations, each drawn across the width of its cell.

# %%
transect_lat = 45.0
truth_line = truth.sel(lat=transect_lat, method="nearest")
coarse_line = coarse["tas"].sel(lat=transect_lat, method="nearest")

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.step(
    coarse_line["lon"], coarse_line, where="mid", color="0.6", label="10° cell means"
)
truth_line.plot(ax=ax, color="black", linewidth=1.0, label="Truth")
for prediction, label in [
    (from_points, "Values at points"),
    (from_averages, "Cell averages"),
]:
    line = prediction.sel(lat=truth_line["lat"])
    (band,) = ax.plot(line["lon"], line["tas_mean"], label=label)
    spread = 2.0 * np.sqrt(line["tas_variance"])
    ax.fill_between(
        line["lon"],
        line["tas_mean"] - spread,
        line["tas_mean"] + spread,
        color=band.get_color(),
        alpha=0.2,
        linewidth=0.0,
    )
ax.set_title(f"Anomaly along {float(truth_line['lat']):.1f}°N")
ax.set_xlabel("Longitude [degrees east]")
ax.set_ylabel("Anomaly [K]")
ax.set_ylim(bottom=-2.0)
ax.legend(ncols=4, loc="lower center", fontsize="small")
plt.show()

# %% [markdown]
# At a peak the prediction from cell averages goes above the cell means, and in a
# trough it goes below them, as the truth does. The prediction from values at
# points stays near the cell means. Its band of two standard deviations is also
# the narrower one, and the truth is outside it more often.
#
# ## Does the prediction keep the cell means?
#
# A downscaled field must agree with the data it came from: its mean over each
# cell must be the observed cell mean. We average each predicted field over the
# 10° cells, in the same way that we made the observations, and compare.

# %%
for prediction, label in [
    (from_points, "Values at points"),
    (from_averages, "Cell averages   "),
]:
    difference = cell_means(prediction["tas_mean"]) - coarse["tas"]
    print(f"{label}: largest difference {float(abs(difference).max()):.3f} K")

# %% [markdown]
# The prediction from values at points does not keep the cell means: its mean
# over a cell can be some tenths of a kelvin from the observation. The prediction
# from cell averages keeps them much more closely.
#
# The model also predicts a cell mean directly, with its variance. With
# `cell_average=True`, `spec.predict` gives the model the support of each cell of
# a grid, not a point. The grid can have cells of any size.

# %%
predicted_means = predict(
    cell_model, cell_data, cell_spec, coarse, cell_average=True
)
difference = predicted_means["tas_mean"] - coarse["tas"]
print(f"Largest difference from the observations: {float(abs(difference).max()):.3f} K")
print(
    "Mean standard deviation of a 10° cell mean: "
    f"{float(np.sqrt(predicted_means['tas_variance']).mean()):.3f} K"
)

# %% [markdown]
# The predicted mean of each cell is the observation, and its standard deviation
# is almost zero. The model finds almost no noise in the cell means, which is
# correct: we made them from the truth and added no noise.
#
# This also explains the small difference that remained in the check before. The
# model's cell mean uses nine quadrature points, and the check uses the 16 grid
# points of a cell. The two rules give slightly different means of the same
# predicted field.
#
# ## Points and cells in one dataset
#
# Station records are values at points, and they are often used together with a
# gridded product. A row of `X` must have one width, so
# [`pad_supports`](#gpjax.supports.pad_supports) gives each point the nine
# points of a cell, eight of them with a weight of zero. `spec.inputs_for` encodes
# the stations in the same way as the cells, and the two datasets add:
#
# ```python
# from gpjax.supports import pad_supports
#
# station_inputs, station_spec = cell_spec.inputs_for(stations)
# station_data = gpx.Dataset(
#     X=pad_supports(station_inputs, n_dims=3, num_points=9), y=station_values
# )
# data = cell_data + station_data
# ```
#
# One homoscedastic `Gaussian` likelihood then gives the stations and the cells
# the same noise variance.
#
# ## System configuration

# %%
# %reload_ext watermark
# %watermark -n -u -v -iv -w -a 'Thomas Pinder'
