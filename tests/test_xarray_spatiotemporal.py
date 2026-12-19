"""Tests for the spatio-temporal xarray bridge (from_xarray_spatiotemporal)."""

import gpjax as gpx
from gpjax.state_space import (
    SpatioTemporalVariationalGaussian,
    fit_spatiotemporal,
)
from gpjax.xarray import (
    SpatioTemporalGridSpec,
    Standardise,
    UnitSphere,
    from_xarray_spatiotemporal,
)
import jax.numpy as jnp
import numpy as np
import optax as ox
import pytest

import xarray as xr


def _make_gridded_xr_dataset(*, use_datetime: bool = False):
    """Build a small 3-D (time, lat, lon) xarray.Dataset with missing gaps."""
    if use_datetime:
        times = np.array(
            [np.datetime64("2024-01-01") + np.timedelta64(2 * i, "D") for i in range(6)]
        )
        t_num = np.arange(6, dtype=np.float64) * 2.0
    else:
        times = np.linspace(0.0, 5.0, 6)
        t_num = times

    lat = np.array([-20.0, 0.0, 20.0])
    lon = np.array([10.0, 30.0])
    T, LA, LO = np.meshgrid(t_num, lat, lon, indexing="ij")
    values = (
        np.sin(0.5 * T) + 0.3 * np.cos(np.deg2rad(LA)) + 0.2 * np.sin(np.deg2rad(LO))
    )

    # Introduce missing cells: one full missing day and one missing grid cell.
    values[2, :, :] = np.nan
    values[4, 1, 0] = np.nan

    return xr.Dataset(
        {"t2m": (("time", "lat", "lon"), values)},
        coords={"time": times, "lat": lat, "lon": lon},
    )


@pytest.mark.parametrize("use_datetime", [False, True])
def test_from_xarray_spatiotemporal_round_trip_and_missing_mask(use_datetime):
    """from_xarray_spatiotemporal preserves axes, masks NaNs, and predicts grids."""
    ds = _make_gridded_xr_dataset(use_datetime=use_datetime)
    st_data, spec = from_xarray_spatiotemporal(
        ds,
        target="t2m",
        time_dim="time",
        spatial_inputs=["lat", "lon"],
        transforms=[Standardise()],
    )
    assert isinstance(spec, SpatioTemporalGridSpec)
    assert st_data.num_times == 6
    assert st_data.max_spatial == 6
    assert st_data.spatial_dim == 2

    # Missing day index 2 has all False mask; index 4 has one False cell.
    mask_np = np.asarray(st_data.mask)
    assert not mask_np[2].any()
    assert int(mask_np[4].sum()) == 5

    # Build and fit ST-SVGP using spatial inducing points from the training grid.
    z_space = st_data.spatial_inputs[0, :4, :]
    q = SpatioTemporalVariationalGaussian(
        temporal_kernel=gpx.kernels.Matern32(lengthscale=2.0, variance=1.0),
        spatial_kernel=gpx.kernels.RBF(lengthscale=1.0, variance=1.0),
        likelihood=gpx.likelihoods.Gaussian(obs_stddev=0.15),
        time_grid=st_data.time_grid,
        spatial_inducing=z_space,
    )
    fitted, history = fit_spatiotemporal(
        model=q,
        train_data=st_data,
        optim=ox.adam(0.02),
        natgrad_lr=1.0,
        num_iters=5,
        verbose=False,
    )
    assert bool(jnp.all(jnp.isfinite(history)))

    posterior = fitted | st_data
    pred_ds = spec.predict(posterior, ds)
    assert set(pred_ds.data_vars) == {"mean", "variance"}
    assert pred_ds["mean"].dims == ("time", "lat", "lon")
    assert pred_ds["mean"].shape == (6, 3, 2)
    assert np.all(np.isfinite(pred_ds["mean"].values))
    assert np.all(pred_ds["variance"].values > 0.0)
    np.testing.assert_array_equal(pred_ds["time"].values, ds["time"].values)


def test_from_xarray_spatiotemporal_with_unit_sphere_and_new_grid():
    """UnitSphere transform maps (lat, lon) to 3-D chord coordinates for prediction."""
    ds = _make_gridded_xr_dataset(use_datetime=True)
    st_data, spec = from_xarray_spatiotemporal(
        ds["t2m"],
        time_dim="time",
        spatial_inputs=["lat", "lon"],
        transforms=[UnitSphere(lat="lat", lon="lon")],
    )
    assert st_data.spatial_dim == 3
    norms = np.linalg.norm(np.asarray(st_data.spatial_inputs[0]), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    q = SpatioTemporalVariationalGaussian(
        temporal_kernel=gpx.kernels.Matern32(lengthscale=2.0, variance=1.0),
        spatial_kernel=gpx.kernels.RBF(lengthscale=0.8, variance=1.0),
        likelihood=gpx.likelihoods.Gaussian(obs_stddev=0.2),
        time_grid=st_data.time_grid,
        spatial_inducing=st_data.spatial_inputs[0],
    )
    fitted, _ = fit_spatiotemporal(
        model=q,
        train_data=st_data,
        optim=ox.adam(0.01),
        natgrad_lr=1.0,
        num_iters=3,
        verbose=False,
    )

    # Predict on a finer new space-time grid including future dates.
    new_grid = xr.Dataset(
        coords={
            "time": np.array(
                [
                    np.datetime64("2024-01-02"),
                    np.datetime64("2024-01-06"),
                    np.datetime64("2024-01-13"),
                ]
            ),
            "lat": np.array([-10.0, 10.0]),
            "lon": np.array([15.0, 25.0, 35.0]),
        }
    )
    pred = spec.predict(fitted.condition(st_data), new_grid)
    assert pred["mean"].shape == (3, 2, 3)
    assert np.all(np.isfinite(pred["mean"].values))
    assert np.all(pred["variance"].values > 0.0)


def test_from_xarray_spatiotemporal_sorts_unsorted_time_and_validates():
    """Unsorted time axis is sorted; invalid arguments raise ValueError."""
    ds = _make_gridded_xr_dataset(use_datetime=False)
    ds_rev = ds.isel(time=slice(None, None, -1))
    st_data, _ = from_xarray_spatiotemporal(
        ds_rev, target="t2m", time_dim="time", spatial_inputs=["lat", "lon"]
    )
    assert bool(jnp.all(jnp.diff(st_data.time_grid) >= 0.0))

    with pytest.raises(ValueError, match="target must be specified"):
        from_xarray_spatiotemporal(ds, time_dim="time", spatial_inputs=["lat", "lon"])

    with pytest.raises(ValueError, match="not found"):
        from_xarray_spatiotemporal(
            ds, target="missing_var", time_dim="time", spatial_inputs=["lat", "lon"]
        )

    with pytest.raises(ValueError, match="not a dimension"):
        from_xarray_spatiotemporal(
            ds, target="t2m", time_dim="wrong_time", spatial_inputs=["lat", "lon"]
        )

    with pytest.raises(ValueError, match="at least one spatial coordinate"):
        from_xarray_spatiotemporal(ds, target="t2m", time_dim="time", spatial_inputs=[])
