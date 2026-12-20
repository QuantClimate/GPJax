# Climate and spatial workflows

This guide maps common climate and environmental modelling tasks to GPJax tools
and example notebooks.

## Task map

| Task | GPJax tools | Example or guide |
| --- | --- | --- |
| Gridded data and chunked prediction | [`gpjax.xarray`](reference/xarray.md), [`UnitSphere`](#gpjax.xarray.UnitSphere), [`Cyclic`](#gpjax.xarray.Cyclic), [`Standardise`](#gpjax.xarray.Standardise) | [Working with Gridded Data](examples/xarray_workflow.py) |
| Global infilling and area-weighted uncertainty | [`from_xarray`](#gpjax.xarray.from_xarray), [`GridSpec`](#gpjax.xarray.GridSpec), joint posterior samples | [Infilling Global Surface Temperature](examples/infilling_surface_temperature.py) |
| Extreme events and return levels | [`GEV`](#gpjax.likelihoods.GEV), [`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV), [`gev_return_level`](#gpjax.distributions.gev_return_level), [`gev_return_period`](#gpjax.distributions.gev_return_period), [`Poisson`](#gpjax.likelihoods.Poisson) | [Spatial Extreme Value Modelling](examples/extreme_values.py), [Count Data Regression](examples/poisson.py) |
| Long climate time series | [`StateSpacePrior`](#gpjax.state_space.StateSpacePrior), [`TruncatedPeriodic`](#gpjax.state_space.TruncatedPeriodic) | [State-Space (Markovian) Gaussian Processes](examples/state_space_gps.py) |
| Coupled multi-output and vector fields | [`OILMMModel`](#gpjax.models.OILMMModel), [`create_oilmm`](#gpjax.models.create_oilmm) | [Scalable Multi-Output GPs with OILMM](examples/oilmm.py), [Ocean Current Modelling](examples/oceanmodelling.py) |
| DataFrame and scikit-learn workflow without JAX | [skgp](https://skgp.quantclimate.com/) | [skgp documentation](https://skgp.quantclimate.com/) |

## Gridded data and Dask-chunked prediction

Earth observation and reanalysis datasets usually arrive as labelled xarray
arrays with missing cells. To use the [`gpjax.xarray`](reference/xarray.md)
bridge, install the optional `xarray` extra (see
[Installation](installation.md)):

```bash
pip install "gpjax[xarray]"
```

Use [`from_xarray`](#gpjax.xarray.from_xarray) to flatten valid grid cells into
a [`Dataset`](#gpjax.dataset.Dataset) and a [`GridSpec`](#gpjax.xarray.GridSpec).
Then fit a GP with the standard GPJax API. Call
[`GridSpec.predict`](#gpjax.xarray.GridSpec.predict) to predict the posterior
mean and variance onto a new grid in fixed-size chunks. When the target grid
uses Dask arrays, prediction runs lazily across Dask chunks, so memory use does
not grow with grid size.

Pass input transforms to [`from_xarray`](#gpjax.xarray.from_xarray) so the same
coordinate transform applies during training and prediction:

- [`UnitSphere`](#gpjax.xarray.UnitSphere) converts latitude and longitude in
  degrees to 3D Cartesian points on the unit sphere. Distances then wrap
  correctly across the antimeridian and the poles.
- [`Cyclic`](#gpjax.xarray.Cyclic) maps a periodic coordinate, such as day of
  year or hour of day, onto a circle with sine and cosine features.
- [`Standardise`](#gpjax.xarray.Standardise) centres and scales continuous
  covariates using training statistics.

[`from_xarray`](#gpjax.xarray.from_xarray) also supports two common climate-data
patterns directly:

- **Non-standard calendars (`cftime`):** Time coordinates can use either NumPy
  `datetime64` or `cftime` calendars such as `noleap` and `360_day` (including
  dates past year 2262). Both encode to float days since the earliest training
  timestamp without importing `cftime` as a required dependency.
- **Multi-variable targets:** Pass a sequence of variable names (for example,
  `target=["u", "v"]`) to build a multi-output [`Dataset`](#gpjax.dataset.Dataset)
  with shape `(N, P)` for coupled models such as
  [`OILMMModel`](#gpjax.models.OILMMModel) or [`ICMKernel`](#gpjax.kernels.ICMKernel).
  [`GridSpec.to_xarray`](#gpjax.xarray.GridSpec.to_xarray) and
  [`GridSpec.predict`](#gpjax.xarray.GridSpec.predict) return `<target>_mean`,
  `<target>_variance`, and joint posterior samples for every target variable.

See [Working with Gridded Data](examples/xarray_workflow.py) for a full
end-to-end example.

## Global infilling and area-weighted uncertainty

Global temperature records contain gaps over the poles, oceans, and
cloud-covered regions. Pointwise posterior variances alone cannot give the
uncertainty of a spatial average because grid cells correlate across space.

Draw joint posterior samples on the target grid with
[`GridSpec.inputs_for`](#gpjax.xarray.GridSpec.inputs_for) and
[`GridSpec.to_xarray`](#gpjax.xarray.GridSpec.to_xarray). Then compute the
area-weighted mean on each sample to get a calibrated distribution for the
global average.

See [Infilling Global Surface Temperature](examples/infilling_surface_temperature.py)
for an applied benchmark on global surface temperature fields, including a test
of non-random missingness.

## Extreme events and return levels

Use the generalised extreme value (GEV) likelihoods to model block maxima, such
as annual maximum temperature or daily peak rainfall:

- [`GEV`](#gpjax.likelihoods.GEV) places a latent GP on the location parameter
  and shares the scale and shape parameters across inputs.
- [`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV) places latent
  GPs on both the location and log-scale parameters so tail spread can vary with
  space or time.

Compute return levels and return periods directly with
[`gev_return_level`](#gpjax.distributions.gev_return_level) and
[`gev_return_period`](#gpjax.distributions.gev_return_period). To propagate
posterior uncertainty, call
[`GEV.return_level_samples`](#gpjax.likelihoods.GEV.return_level_samples) or
[`GEV.return_period_samples`](#gpjax.likelihoods.GEV.return_period_samples) (and
the matching methods on
[`HeteroscedasticGEV`](#gpjax.likelihoods.HeteroscedasticGEV)). See
[Spatial Extreme Value Modelling](examples/extreme_values.py) for a full spatial
example comparing constant-scale and heteroscedastic GEV fits.

For extreme event counts, such as storm counts or threshold exceedances, use the
[`Poisson`](#gpjax.likelihoods.Poisson) likelihood with MCMC or variational
inference. See [Count Data Regression](examples/poisson.py).

## Long climate time series

Dense GP inference scales as $\mathcal{O}(N^3)$ in the number of observations
$N$, which becomes slow on multi-decade daily or monthly records.

For one-dimensional temporal models, [`gpjax.state_space`](reference/state_space.md)
rewrites supported kernels as linear stochastic differential equations and runs
exact Kalman filtering and smoothing in $\mathcal{O}(N)$ time:

- Build the temporal prior with
  [`StateSpacePrior`](#gpjax.state_space.StateSpacePrior).
- Combine Matérn trend components with
  [`TruncatedPeriodic`](#gpjax.state_space.TruncatedPeriodic) for seasonal
  cycles.

See [State-Space (Markovian) Gaussian Processes](examples/state_space_gps.py)
for an application to the Mauna Loa atmospheric $\text{CO}_2$ record, including
gap filling with `observation_mask`.

## Coupled multi-output and vector fields

Many environmental variables move together across sensors, depths, or velocity
components:

- **Correlated multi-output fields:** Use the Orthogonal Instantaneous Linear
  Mixing Model ([`OILMMModel`](#gpjax.models.OILMMModel), constructed with
  [`create_oilmm`](#gpjax.models.create_oilmm) in
  [`gpjax.models`](reference/models.md)). OILMM projects $p$ correlated outputs
  onto $m \le p$ independent latent GPs so inference scales linearly in $m$. See
  [Scalable Multi-Output GPs with OILMM](examples/oilmm.py) on North Atlantic
  wave heights.
- **Ocean currents and vector fields:** Build Helmholtz-decomposed or
  vector-valued kernels for two-dimensional velocity fields. See
  [Gaussian Processes for Vector Fields and Ocean Current Modelling](examples/oceanmodelling.py)
  on Gulf of Mexico surface drifter trajectories.

## DataFrame and scikit-learn workflows without JAX

If you work with tabular Polars or pandas DataFrames and want a
scikit-learn-style `.fit()` and `.predict()` interface without writing JAX code,
use [skgp](https://skgp.quantclimate.com/). `skgp` runs on GPJax and handles
feature scaling, exact and sparse Gaussian process regression, classification,
and prediction intervals directly on DataFrames.
