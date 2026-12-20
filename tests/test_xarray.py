# Copyright 2026 The thomaspinder Contributors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for the xarray bridge, exercised only through `gpjax.xarray`."""

from dataclasses import dataclass
import datetime
import subprocess
import sys

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
import xarray as xr

from gpjax.dataset import Dataset
from gpjax.distributions import GaussianDistribution
from gpjax.xarray import (
    Cyclic,
    Standardise,
    UnitSphere,
    from_xarray,
)


@pytest.fixture
def field() -> xr.Dataset:
    """A (time=2, lat=2, lon=3) temperature field with a (lat, lon) covariate."""
    times = np.array(["2020-01-01", "2020-01-03"], dtype="datetime64[ns]")
    lats = np.array([10.0, 20.0])
    lons = np.array([0.0, 1.0, 2.0])
    temperature = np.arange(12, dtype=float).reshape(2, 2, 3)
    elevation = np.array([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]])
    return xr.Dataset(
        {
            "t2m": (("time", "lat", "lon"), temperature, {"units": "K"}),
            "elevation": (("lat", "lon"), elevation),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )


def test_columns_follow_input_order(field):
    data, _ = from_xarray(field, target="t2m", inputs=["lon", "lat"])

    assert isinstance(data, Dataset)
    assert data.X.shape == (12, 2)
    assert data.y.shape == (12, 1)
    # C-order over (time, lat, lon): the first three cells walk lon at lat=10.
    np.testing.assert_array_equal(data.X[:3], [[0.0, 10.0], [1.0, 10.0], [2.0, 10.0]])
    np.testing.assert_array_equal(data.y[:, 0], np.arange(12.0))


def test_covariate_repeats_across_missing_dims(field):
    data, _ = from_xarray(field, target="t2m", inputs=["elevation"])

    # elevation(lat, lon) is the same at both times: rows 0-5 and 6-11 match.
    expected = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0] * 2
    np.testing.assert_array_equal(data.X[:, 0], expected)


def test_input_with_dim_absent_from_target_is_rejected(field):
    field["depth"] = (("lat", "lon", "level"), np.zeros((2, 3, 4)))

    with pytest.raises(ValueError, match=r"depth.*level"):
        from_xarray(field, target="t2m", inputs=["lat", "depth"])


def test_nan_cells_are_dropped_and_counted(field):
    field["t2m"][0, 0, 0] = np.nan  # a gap in the target
    field["elevation"][1, 2] = np.nan  # a gap in a covariate, at both times

    data, spec = from_xarray(field, target="t2m", inputs=["lat", "elevation"])

    assert spec.n_dropped == 3
    assert data.n == 9
    assert not np.isnan(np.asarray(data.X)).any()
    assert not np.isnan(np.asarray(data.y)).any()


def test_dropna_false_raises_on_nan(field):
    field["t2m"][0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="1 cell"):
        from_xarray(field, target="t2m", inputs=["lat"], dropna=False)


def test_all_nan_target_raises(field):
    field["t2m"][:] = np.nan

    with pytest.raises(ValueError, match="no cells"):
        from_xarray(field, target="t2m", inputs=["lat"])


def _diagonal_gaussian(mean, variance) -> GaussianDistribution:
    return GaussianDistribution(
        loc=jnp.asarray(mean), scale=lx.DiagonalLinearOperator(jnp.asarray(variance))
    )


def test_round_trip_restores_the_field_and_its_gaps(field):
    field["t2m"][0, 0, 0] = np.nan
    data, spec = from_xarray(field, target="t2m", inputs=["lat", "lon"])

    variance = np.full(data.n, 4.0)
    out = spec.to_xarray(_diagonal_gaussian(data.y[:, 0], variance))

    expected_mean = field["t2m"].rename("t2m_mean")
    xr.testing.assert_identical(out["t2m_mean"], expected_mean)
    assert np.isnan(out["t2m_variance"][0, 0, 0])
    assert float(out["t2m_variance"][1, 1, 2]) == 4.0
    assert out["t2m_variance"].attrs["units"] == "(K)^2"


def test_read_out_rejects_a_distribution_from_another_grid(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lat"])

    with pytest.raises(ValueError, match=r"5 points.*expects 12"):
        spec.to_xarray(_diagonal_gaussian(np.zeros(5), np.ones(5)))


@pytest.fixture
def two_cell_field() -> xr.Dataset:
    return xr.Dataset(
        {"t2m": (("site",), [1.0, 2.0], {"units": "K"})},
        coords={"site": [0.0, 1.0]},
    )


def test_samples_are_joint_draws_with_a_sample_dim(two_cell_field):
    _, spec = from_xarray(two_cell_field, target="t2m", inputs=["site"])
    covariance = np.array([[1.0, 0.9], [0.9, 1.0]])
    dist = GaussianDistribution(
        loc=jnp.array([3.0, -1.0]),
        scale=lx.MatrixLinearOperator(
            jnp.asarray(covariance), lx.positive_semidefinite_tag
        ),
    )

    out = spec.to_xarray(dist, num_samples=20_000, key=jr.key(0))

    draws = out["t2m"]
    assert draws.dims == ("sample", "site")
    assert draws.attrs["units"] == "K"
    assert draws.attrs["description"] == "joint posterior predictive draws"
    np.testing.assert_allclose(draws.mean("sample"), [3.0, -1.0], atol=0.03)
    np.testing.assert_allclose(np.cov(draws.values.T), covariance, atol=0.03)


def test_samples_from_diagonal_covariance_are_refused(two_cell_field):
    _, spec = from_xarray(two_cell_field, target="t2m", inputs=["site"])
    dist = _diagonal_gaussian(np.zeros(2), np.ones(2))

    with pytest.raises(ValueError, match='covariance="dense"'):
        spec.to_xarray(dist, num_samples=10, key=jr.key(0))


def test_samples_require_a_key(two_cell_field):
    _, spec = from_xarray(two_cell_field, target="t2m", inputs=["site"])
    dist = _diagonal_gaussian(np.zeros(2), np.ones(2))

    with pytest.raises(ValueError, match="key"):
        spec.to_xarray(dist, num_samples=10)


def test_datetimes_become_days_since_the_first_timestamp(field):
    data, _ = from_xarray(field, target="t2m", inputs=["time"])

    # 2020-01-01 -> 0 days, 2020-01-03 -> 2 days; six cells at each time.
    np.testing.assert_array_equal(data.X[:, 0], [0.0] * 6 + [2.0] * 6)


def test_non_numeric_input_is_rejected(field):
    field["station"] = (("lat",), np.array(["north", "south"]))

    with pytest.raises(TypeError, match="station"):
        from_xarray(field, target="t2m", inputs=["station"])


def test_timedelta_input_is_rejected():
    # A forecast lead time, as cfgrib opens it for ECMWF data.
    step = np.array([6, 12], dtype="timedelta64[h]").astype("timedelta64[ns]")
    dataset = xr.Dataset({"t2m": (("step",), [1.0, 2.0])}, coords={"step": step})

    with pytest.raises(TypeError, match=r"'step'.*timedelta64"):
        from_xarray(dataset, target="t2m", inputs=["step"])


def test_inputs_for_the_training_grid_reproduces_training_inputs(field):
    inputs = ["time", "lat", "elevation"]
    data, spec = from_xarray(field, target="t2m", inputs=inputs)

    test_inputs, _ = spec.inputs_for(field)

    np.testing.assert_array_equal(test_inputs, data.X)


def test_inputs_for_reuses_the_training_time_origin(field):
    _, spec = from_xarray(field, target="t2m", inputs=["time"])
    later = xr.Dataset(
        coords={"time": np.array(["2020-01-03", "2020-01-05"], dtype="datetime64[ns]")}
    )

    test_inputs, _ = spec.inputs_for(later)

    np.testing.assert_array_equal(test_inputs[:, 0], [2.0, 4.0])


def test_inputs_for_masks_nan_inputs_and_reads_out_nan_there(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lat", "lon", "elevation"])
    grid = field.drop_vars("t2m")
    grid["elevation"][0, 1] = np.nan

    test_inputs, test_spec = spec.inputs_for(grid)
    out = test_spec.to_xarray(
        _diagonal_gaussian(np.ones(test_inputs.shape[0]), np.ones(test_inputs.shape[0]))
    )

    assert test_inputs.shape == (5, 3)
    assert out["t2m_mean"].dims == ("lat", "lon")
    assert out["t2m_mean"].attrs["units"] == "K"
    assert np.isnan(out["t2m_mean"][0, 1])
    assert int(out["t2m_mean"].count()) == 5


def test_inputs_for_rejects_a_time_input_that_is_now_numeric(field):
    _, spec = from_xarray(field, target="t2m", inputs=["time"])
    numeric_time = xr.Dataset(coords={"time": [0.0, 1.0]})

    with pytest.raises(TypeError, match="time"):
        spec.inputs_for(numeric_time)


def test_inputs_for_rejects_a_numeric_input_that_is_now_datetime(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lat"])
    dated = xr.Dataset(coords={"lat": np.array(["2020-01-01"], dtype="datetime64[ns]")})

    with pytest.raises(TypeError, match="lat"):
        spec.inputs_for(dated)


def test_every_missing_name_is_reported(field):
    with pytest.raises(ValueError, match=r"'t3m'.*'altitude'"):
        from_xarray(field, target="t3m", inputs=["lat", "altitude"])


def test_inputs_for_reports_a_missing_input(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lat", "elevation"])

    with pytest.raises(ValueError, match="elevation"):
        spec.inputs_for(field.drop_vars("elevation"))


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (["lat", "lat"], "duplicate"),
        (["lat", "t2m"], "target"),
        ([], "at least one"),
    ],
)
def test_ambiguous_inputs_are_rejected(field, inputs, message):
    with pytest.raises(ValueError, match=message):
        from_xarray(field, target="t2m", inputs=inputs)


def test_a_named_dataarray_is_accepted(field):
    data, _ = from_xarray(field["t2m"], target="t2m", inputs=["lat", "lon"])

    assert data.X.shape == (12, 2)


def test_an_unnamed_dataarray_is_rejected(field):
    with pytest.raises(ValueError, match="name"):
        from_xarray(field["t2m"].rename(None), target="t2m", inputs=["lat"])


def test_the_dataset_is_a_plain_pytree_under_jit(field):
    data, _ = from_xarray(field, target="t2m", inputs=["lat", "lon"])

    total = jax.jit(lambda dataset: dataset.y.sum())(data)

    assert float(total) == 66.0


def test_importing_gpjax_does_not_import_xarray():
    probe = "import sys, gpjax; assert 'xarray' not in sys.modules"

    subprocess.run([sys.executable, "-c", probe], check=True)


def test_spec_repr_summarises_the_grid(field):
    field["t2m"][0, 0, 0] = np.nan
    _, spec = from_xarray(field, target="t2m", inputs=["lat", "lon"])

    assert repr(spec) == (
        "GridSpec(target='t2m', inputs=('lat', 'lon'), "
        "grid={'time': 2, 'lat': 2, 'lon': 3}, kept=11, dropped=1)"
    )


def test_fit_on_a_coarse_grid_and_predict_on_a_finer_one():
    import gpjax as gpx

    def smooth_field(lat, lon):
        return np.sin(lat / 20.0) + np.cos(lon / 25.0)

    def gridded(lats, lons) -> xr.Dataset:
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        return xr.Dataset(
            {"t2m": (("lat", "lon"), smooth_field(lat_grid, lon_grid))},
            coords={"lat": lats, "lon": lons},
        )

    coarse = gridded(np.linspace(-60.0, 60.0, 7), np.linspace(0.0, 120.0, 7))
    fine = gridded(np.linspace(-50.0, 50.0, 11), np.linspace(10.0, 110.0, 13))
    data, spec = from_xarray(coarse, target="t2m", inputs=["lat", "lon"])

    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=gpx.kernels.RBF(lengthscale=jnp.array([20.0, 20.0])),
    )
    model = prior * gpx.likelihoods.Gaussian(obs_stddev=jnp.array(0.01))
    model, _ = gpx.fit_scipy(
        model=model,
        objective=lambda model, data: -gpx.objectives.conjugate_mll(model, data),
        train_data=data,
        max_iters=50,
        verbose=False,
    )

    posterior = model.condition(data)
    test_inputs, test_spec = spec.inputs_for(fine.drop_vars("t2m"))
    out = test_spec.to_xarray(posterior(test_inputs))

    assert out["t2m_mean"].sizes == {"lat": 11, "lon": 13}
    np.testing.assert_allclose(out["t2m_mean"], fine["t2m"], atol=0.1)

    chunked = spec.predict(
        lambda x: posterior(x, covariance="diagonal"),
        fine.drop_vars("t2m"),
        chunk_size=50,
    )
    xr.testing.assert_allclose(chunked, out)


def test_samples_from_a_tagged_diagonal_covariance_are_refused(two_cell_field):
    _, spec = from_xarray(two_cell_field, target="t2m", inputs=["site"])
    tagged = lx.TaggedLinearOperator(
        lx.DiagonalLinearOperator(jnp.ones(2)), lx.diagonal_tag
    )
    dist = GaussianDistribution(loc=jnp.zeros(2), scale=tagged)

    with pytest.raises(ValueError, match='covariance="dense"'):
        spec.to_xarray(dist, num_samples=10, key=jr.key(0))


def test_inputs_for_keeps_the_training_dim_order(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lon", "lat"])

    _, test_spec = spec.inputs_for(field)
    out = test_spec.to_xarray(_diagonal_gaussian(np.zeros(6), np.ones(6)))

    assert out["t2m_mean"].dims == ("lat", "lon")


def test_inputs_for_keeps_non_dimension_coords(field):
    field = field.assign_coords(region=("lat", ["south", "north"]))
    _, spec = from_xarray(field, target="t2m", inputs=["lat", "lon"])

    _, test_spec = spec.inputs_for(field)
    out = test_spec.to_xarray(_diagonal_gaussian(np.zeros(6), np.ones(6)))

    assert list(out["region"].values) == ["south", "north"]


def test_an_all_nat_datetime_input_raises_clearly(field):
    field["time"] = np.array(["NaT", "NaT"], dtype="datetime64[ns]")

    with pytest.raises(ValueError, match="no cells"):
        from_xarray(field, target="t2m", inputs=["time"])


@pytest.mark.parametrize(
    "values",
    [
        np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"),
        np.array([6, 12], dtype="timedelta64[h]"),
        np.array(["warm", "cold"]),
    ],
)
def test_a_non_numeric_target_is_rejected(values):
    dataset = xr.Dataset({"label": (("site",), values)}, coords={"site": [0.0, 1.0]})

    with pytest.raises(TypeError, match="label"):
        from_xarray(dataset, target="label", inputs=["site"])


def test_a_bare_string_for_inputs_is_rejected(field):
    with pytest.raises(TypeError, match="list"):
        from_xarray(field, target="t2m", inputs="lat")


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
def test_inputs_of_any_numeric_dtype_become_floats(dtype):
    dataset = xr.Dataset(
        {"t2m": (("site",), [1.0, 2.0])},
        coords={"site": np.array([0, 1], dtype=dtype)},
    )

    data, _ = from_xarray(dataset, target="t2m", inputs=["site"])

    np.testing.assert_array_equal(data.X[:, 0], [0.0, 1.0])
    assert data.X.dtype == jnp.float64


# --- Input transforms -------------------------------------------------------


def test_standardise_gives_columns_with_zero_mean_and_unit_std(field):
    data, spec = from_xarray(
        field, target="t2m", inputs=["lat", "elevation"], transforms=[Standardise()]
    )

    np.testing.assert_allclose(data.X.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(data.X.std(axis=0), 1.0)
    (standardise,) = spec.transforms
    assert standardise.loc == {"lat": 15.0, "elevation": 350.0}


def test_standardise_scales_a_new_grid_with_the_training_statistics(field):
    data, spec = from_xarray(
        field, target="t2m", inputs=["elevation"], transforms=[Standardise()]
    )
    (standardise,) = spec.transforms
    grid = xr.Dataset(
        {"elevation": ("site", [350.0, 350.0 + standardise.scale["elevation"]])}
    )

    test_inputs, _ = spec.inputs_for(grid)

    np.testing.assert_allclose(test_inputs[:, 0], [0.0, 1.0])
    # elevation(lat, lon) alone spans 6 cells: the first time step of training.
    training_inputs, _ = spec.inputs_for(field.drop_vars("t2m"))
    np.testing.assert_allclose(training_inputs, data.X[:6])


def test_standardise_changes_only_the_named_columns(field):
    data, _ = from_xarray(
        field,
        target="t2m",
        inputs=["lat", "elevation"],
        transforms=[Standardise(["elevation"])],
    )

    np.testing.assert_array_equal(np.unique(data.X[:, 0]), [10.0, 20.0])
    np.testing.assert_allclose(data.X[:, 1].std(), 1.0)


def test_standardise_rejects_a_constant_input(field):
    field["flat"] = (("lat", "lon"), np.ones((2, 3)))

    with pytest.raises(ValueError, match=r"cannot standardise \['flat'\]"):
        from_xarray(field, target="t2m", inputs=["flat"], transforms=[Standardise()])


def test_standardise_rejects_a_bare_string():
    with pytest.raises(TypeError, match=r"\['lat'\]"):
        Standardise("lat")


def test_unit_sphere_replaces_lat_and_lon_with_unit_vectors():
    lons = np.array([0.0, 90.0, 360.0])
    field = xr.Dataset(
        {"t2m": (("lat", "lon"), np.zeros((2, 3)))},
        coords={"lat": [0.0, 90.0], "lon": lons, "level": 1.0},
    )
    field["height"] = (("lat", "lon"), np.arange(6.0).reshape(2, 3))

    data, spec = from_xarray(
        field, target="t2m", inputs=["height", "lat", "lon"], transforms=[UnitSphere()]
    )

    assert spec.columns == ("height", "sphere_x", "sphere_y", "sphere_z")
    xyz = np.asarray(data.X[:, 1:])
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1.0)
    # On the equator: lon 0 -> +x, lon 90 -> +y, and lon 360 is lon 0 again.
    np.testing.assert_allclose(xyz[:3], [[1, 0, 0], [0, 1, 0], [1, 0, 0]], atol=1e-12)
    # At the pole every longitude is the same point.
    np.testing.assert_allclose(xyz[3:], [[0, 0, 1]] * 3, atol=1e-12)


def test_unit_sphere_rejects_latitude_outside_the_degree_range(field):
    field = field.assign_coords(lat=[10.0, 100.0])

    with pytest.raises(ValueError, match=r"outside \[-90, 90\]"):
        from_xarray(
            field, target="t2m", inputs=["lat", "lon"], transforms=[UnitSphere()]
        )


def test_cyclic_maps_values_one_period_apart_to_the_same_point(field):
    data, spec = from_xarray(
        field, target="t2m", inputs=["lon"], transforms=[Cyclic("lon", period=2.0)]
    )

    assert spec.columns == ("lon_sin", "lon_cos")
    # lon is 0, 1, 2 along each row: 0 and 2 are one period apart.
    np.testing.assert_allclose(data.X[0], data.X[2], atol=1e-12)
    np.testing.assert_allclose(data.X[1], [0.0, -1.0], atol=1e-12)


def test_cyclic_on_a_datetime_input_uses_days_since_the_origin(field):
    data, _ = from_xarray(
        field, target="t2m", inputs=["time"], transforms=[Cyclic("time", period=8.0)]
    )

    # The second timestamp is 2 days, a quarter period, after the first.
    np.testing.assert_allclose(data.X[0], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(data.X[-1], [1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("period", [0.0, -1.0])
def test_cyclic_rejects_a_non_positive_period(period):
    with pytest.raises(ValueError, match="period must be positive"):
        Cyclic("time", period=period)


def test_a_transform_reports_a_missing_column(field):
    with pytest.raises(ValueError, match=r"UnitSphere needs columns \['lon'\]"):
        from_xarray(field, target="t2m", inputs=["lat"], transforms=[UnitSphere()])


def test_a_transform_may_not_overwrite_another_column(field):
    field["lon_sin"] = (("lat", "lon"), np.zeros((2, 3)))

    with pytest.raises(ValueError, match=r"\['lon_sin'\].*already taken"):
        from_xarray(
            field,
            target="t2m",
            inputs=["lon", "lon_sin"],
            transforms=[Cyclic("lon", period=360.0)],
        )


def test_transforms_run_in_order_and_the_spec_names_the_columns(field):
    data, spec = from_xarray(
        field,
        target="t2m",
        inputs=["lat", "lon", "elevation"],
        transforms=[UnitSphere(), Standardise(["elevation"])],
    )

    assert data.X.shape == (12, 4)
    assert spec.columns == ("sphere_x", "sphere_y", "sphere_z", "elevation")
    assert "columns=('sphere_x', 'sphere_y', 'sphere_z', 'elevation')" in repr(spec)


# --- Chunked prediction ------------------------------------------------------


def _toy_predict_fn(inputs):
    """A deterministic stand-in for a posterior: one mean and variance per row."""
    return _diagonal_gaussian(inputs.sum(axis=1), inputs[:, 0] ** 2 + 1.0)


@pytest.fixture
def gappy_grid(field) -> xr.Dataset:
    """The field's inputs, with one NaN covariate cell and lat attrs."""
    grid = field.drop_vars("t2m")
    grid["elevation"][1, 2] = np.nan
    grid["lat"].attrs = {"units": "degrees_north"}
    return grid


@pytest.mark.parametrize("chunk_size", [1, 5, 12, 100])
def test_predict_matches_inputs_for_then_to_xarray(field, gappy_grid, chunk_size):
    _, spec = from_xarray(
        field,
        target="t2m",
        inputs=["time", "lat", "elevation"],
        transforms=[Standardise()],
    )
    test_inputs, test_spec = spec.inputs_for(gappy_grid)
    expected = test_spec.to_xarray(_toy_predict_fn(test_inputs))

    out = spec.predict(_toy_predict_fn, gappy_grid, chunk_size=chunk_size)

    xr.testing.assert_allclose(out, expected)
    assert np.isnan(out["t2m_mean"][:, 1, 2]).all()
    assert out["t2m_mean"].attrs == {"units": "K"}
    assert out["t2m_variance"].attrs == {"units": "(K)^2"}


def test_predict_compiles_once_for_every_chunk(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lat", "lon"])
    traces = []

    def predict_fn(inputs):
        traces.append(inputs.shape)
        return _toy_predict_fn(inputs)

    spec.predict(predict_fn, field.drop_vars("t2m"), chunk_size=5)

    assert traces == [(5, 2)]


def test_predict_keeps_a_dask_grid_lazy(field, gappy_grid):
    pytest.importorskip("dask")
    _, spec = from_xarray(field, target="t2m", inputs=["time", "lat", "elevation"])
    calls = []

    def predict_fn(inputs):
        calls.append(inputs.shape)
        return _toy_predict_fn(inputs)

    lazy = spec.predict(predict_fn, gappy_grid.chunk({"lat": 1}), chunk_size=4)

    assert lazy["t2m_mean"].chunks is not None
    assert calls == []
    eager = spec.predict(_toy_predict_fn, gappy_grid, chunk_size=4)
    xr.testing.assert_allclose(lazy.compute(), eager)


def test_predict_keeps_a_dask_grid_of_coordinates_lazy(field):
    pytest.importorskip("dask")
    _, spec = from_xarray(field, target="t2m", inputs=["lat", "lon"])
    calls = []

    def predict_fn(inputs):
        calls.append(inputs.shape)
        return _toy_predict_fn(inputs)

    # `chunk` makes Dask arrays of the data variables only. The inputs are index
    # coordinates, which stay NumPy arrays, so the blocks come from `obj`.
    grid = field.chunk({"lat": 1})
    assert grid["lat"].chunks is None
    lazy = spec.predict(predict_fn, grid, chunk_size=4)

    assert lazy["t2m_mean"].chunks == ((1, 1), (3,))
    assert calls == []
    eager = spec.predict(_toy_predict_fn, field, chunk_size=4)
    xr.testing.assert_allclose(lazy.compute(), eager)


@pytest.mark.parametrize("chunk_size", [0, -3])
def test_predict_rejects_a_non_positive_chunk_size(field, chunk_size):
    _, spec = from_xarray(field, target="t2m", inputs=["lat"])

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        spec.predict(_toy_predict_fn, field, chunk_size=chunk_size)


def test_predict_rejects_a_predict_fn_of_the_wrong_shape(field):
    _, spec = from_xarray(field, target="t2m", inputs=["lat"])

    def one_value(inputs):
        return _diagonal_gaussian(inputs.sum(keepdims=True)[0], jnp.ones(1))

    with pytest.raises(ValueError, match="one value per input"):
        spec.predict(one_value, field, chunk_size=4)


def test_scatter_places_per_cell_values_on_the_grid(field):
    field["t2m"][0, 0, 0] = np.nan
    data, spec = from_xarray(field, target="t2m", inputs=["lat", "lon"])
    values = np.arange(2 * 3 * data.n, dtype=float).reshape(2, 3, data.n)

    out = spec.scatter(
        values,
        name="return_level",
        dims=("sample", "return_period"),
        coords={"return_period": [10.0, 50.0, 100.0]},
        attrs={"units": "K"},
    )

    assert isinstance(out, xr.DataArray)
    assert out.name == "return_level"
    assert out.dims == ("sample", "return_period", "time", "lat", "lon")
    np.testing.assert_array_equal(out["return_period"], [10.0, 50.0, 100.0])
    np.testing.assert_array_equal(out["lat"], field["lat"])
    assert out.attrs == {"units": "K"}
    assert np.isnan(out.values[:, :, 0, 0, 0]).all()
    np.testing.assert_array_equal(out.values[..., spec.mask], values)


def test_scatter_rejects_values_that_do_not_match_the_grid(field):
    data, spec = from_xarray(field, target="t2m", inputs=["lat"])
    with pytest.raises(ValueError, match=r"5 values.*expects 12"):
        spec.scatter(np.zeros(5), name="x")
    with pytest.raises(ValueError, match="dims"):
        spec.scatter(np.zeros((3, data.n)), name="x")
    with pytest.raises(ValueError, match="dims"):
        spec.scatter(np.zeros(data.n), name="x", dims=("sample",))


# --- Multi-variable targets --------------------------------------------------


@pytest.fixture
def wind_field() -> xr.Dataset:
    """A (time=2, lat=2, lon=3) wind field with u10, v10, and elevation."""
    times = np.array(["2020-01-01", "2020-01-03"], dtype="datetime64[ns]")
    lats = np.array([10.0, 20.0])
    lons = np.array([0.0, 1.0, 2.0])
    u10 = np.arange(12, dtype=float).reshape(2, 2, 3)
    v10 = (np.arange(12, dtype=float) * -2.0 + 5.0).reshape(2, 2, 3)
    elevation = np.array([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]])
    return xr.Dataset(
        {
            "u10": (("time", "lat", "lon"), u10, {"units": "m/s", "long_name": "u"}),
            "v10": (("time", "lat", "lon"), v10, {"units": "m s-1", "long_name": "v"}),
            "elevation": (("lat", "lon"), elevation),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )


def _toy_multi_predict_fn(inputs):
    """Deterministic two-output posterior returning blocked-order moments."""
    mean_u = inputs.sum(axis=1)
    mean_v = -2.0 * inputs[:, 0] + 3.0
    var_u = inputs[:, 0] ** 2 + 1.0
    var_v = inputs[:, -1] ** 2 + 2.0
    return _diagonal_gaussian(
        jnp.concatenate([mean_u, mean_v]),
        jnp.concatenate([var_u, var_v]),
    )


def test_multi_target_from_xarray_shapes_order_and_attrs(wind_field):
    data, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lon", "lat"])

    assert isinstance(data, Dataset)
    assert data.X.shape == (12, 2)
    assert data.y.shape == (12, 2)
    assert data.multi_output
    assert data.num_outputs == 2
    np.testing.assert_array_equal(data.y[:, 0], np.arange(12.0))
    np.testing.assert_array_equal(data.y[:, 1], np.arange(12.0) * -2.0 + 5.0)
    assert spec.targets == ("u10", "v10")
    assert spec.num_outputs == 2
    assert spec.targets_attrs == {
        "u10": {"units": "m/s", "long_name": "u"},
        "v10": {"units": "m s-1", "long_name": "v"},
    }
    assert repr(spec) == (
        "GridSpec(targets=('u10', 'v10'), inputs=('lon', 'lat'), "
        "grid={'time': 2, 'lat': 2, 'lon': 3}, kept=12, dropped=0)"
    )


def test_single_element_target_sequence_matches_string_target(field):
    data_str, spec_str = from_xarray(field, target="t2m", inputs=["lat", "lon"])
    data_seq, spec_seq = from_xarray(field, target=["t2m"], inputs=["lat", "lon"])

    np.testing.assert_array_equal(data_seq.X, data_str.X)
    np.testing.assert_array_equal(data_seq.y, data_str.y)
    assert spec_seq.target == "t2m"
    assert spec_seq.targets == ("t2m",)
    assert spec_seq.target_attrs == {"units": "K"}
    assert spec_seq.targets_attrs == {"t2m": {"units": "K"}}
    assert spec_seq.num_outputs == 1
    assert repr(spec_seq) == repr(spec_str)


def test_single_target_properties_reject_multi_target_spec(wind_field):
    _, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])

    with pytest.raises(ValueError, match=r"spec\.targets"):
        _ = spec.target
    with pytest.raises(ValueError, match=r"spec\.targets_attrs"):
        _ = spec.target_attrs


def test_multi_target_transposes_reordered_dims_to_first_target(wind_field):
    # Store v10 with dims in reverse order relative to u10.
    v10_transposed = wind_field["v10"].transpose("lon", "lat", "time")
    dataset = wind_field.assign(v10=v10_transposed)

    data, spec = from_xarray(dataset, target=["u10", "v10"], inputs=["lat", "lon"])

    assert spec.dims == ("time", "lat", "lon")
    np.testing.assert_array_equal(data.y[:, 0], wind_field["u10"].values.ravel())
    np.testing.assert_array_equal(data.y[:, 1], wind_field["v10"].values.ravel())


def test_multi_target_drops_cells_where_any_target_or_input_is_nan(wind_field):
    wind_field["u10"][0, 0, 0] = np.nan
    wind_field["v10"][1, 1, 2] = np.nan
    wind_field["elevation"][0, 2] = np.nan  # drops 2 time slices

    data, spec = from_xarray(
        wind_field, target=["u10", "v10"], inputs=["lat", "elevation"]
    )

    assert spec.n_dropped == 4
    assert data.n == 8
    assert data.y.shape == (8, 2)
    assert not np.isnan(np.asarray(data.X)).any()
    assert not np.isnan(np.asarray(data.y)).any()
    assert not spec.mask[0, 0, 0]
    assert not spec.mask[1, 1, 2]
    assert not spec.mask[0, 0, 2]
    assert not spec.mask[1, 0, 2]


def test_multi_target_dropna_false_raises_on_nan_in_any_target(wind_field):
    wind_field["v10"][1, 0, 1] = np.nan

    with pytest.raises(ValueError, match="1 cell"):
        from_xarray(
            wind_field, target=["u10", "v10"], inputs=["lat", "lon"], dropna=False
        )


def test_multi_target_raises_when_union_of_nans_removes_all_cells(wind_field):
    wind_field["u10"][0, :, :] = np.nan
    wind_field["v10"][1, :, :] = np.nan

    with pytest.raises(ValueError, match="no cells"):
        from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])


@pytest.mark.parametrize(
    ("target", "inputs", "message"),
    [
        ([], ["lat"], "at least one"),
        (["u10", "u10"], ["lat"], "duplicate"),
        (["u10", "v10"], ["lat", "v10"], "target 'v10'"),
        (["u10", "v10"], ["u10", "v10"], r"\['u10', 'v10'\]"),
        (["u10", "missing_var"], ["lat"], "missing_var"),
        (["u10", "elevation"], ["lat"], "same grid"),
    ],
)
def test_multi_target_validation_errors(wind_field, target, inputs, message):
    with pytest.raises(ValueError, match=message):
        from_xarray(wind_field, target=target, inputs=inputs)


def test_multi_target_rejects_disjoint_target_dims(wind_field):
    wind_field["pressure"] = (("time", "lat", "level"), np.zeros((2, 2, 3)))

    with pytest.raises(ValueError, match=r"pressure.*same grid"):
        from_xarray(wind_field, target=["u10", "pressure"], inputs=["lat"])


def test_multi_target_rejects_non_numeric_target(wind_field):
    wind_field["regime"] = (
        ("time", "lat", "lon"),
        np.full((2, 2, 3), "calm"),
    )

    with pytest.raises(TypeError, match="regime"):
        from_xarray(wind_field, target=["u10", "regime"], inputs=["lat"])


def test_dataarray_rejects_multiple_targets_and_accepts_single_sequence(field):
    with pytest.raises(ValueError, match="DataArray"):
        from_xarray(field["t2m"], target=["t2m", "v10"], inputs=["lat"])

    data, spec = from_xarray(field["t2m"], target=["t2m"], inputs=["lat", "lon"])
    assert data.y.shape == (12, 1)
    assert spec.target == "t2m"


def test_multi_target_to_xarray_round_trips_blocked_moments(wind_field):
    wind_field["u10"][0, 0, 0] = np.nan
    wind_field["v10"][1, 1, 2] = np.nan
    # Remove units from v10 to verify per-target variance units handling.
    wind_field["v10"].attrs = {"long_name": "v"}
    data, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])

    blocked_mean = jnp.concatenate([data.y[:, 0], data.y[:, 1]])
    blocked_var = jnp.concatenate([jnp.full(data.n, 2.0), jnp.full(data.n, 5.0)])
    out = spec.to_xarray(_diagonal_gaussian(blocked_mean, blocked_var))

    assert set(out.data_vars) == {
        "u10_mean",
        "u10_variance",
        "v10_mean",
        "v10_variance",
    }
    expected_u = wind_field["u10"].where(spec.mask).rename("u10_mean")
    expected_v = wind_field["v10"].where(spec.mask).rename("v10_mean")
    xr.testing.assert_identical(out["u10_mean"], expected_u)
    xr.testing.assert_identical(out["v10_mean"], expected_v)
    assert np.isnan(out["u10_variance"][0, 0, 0])
    assert np.isnan(out["u10_variance"][1, 1, 2])
    assert float(out["u10_variance"][0, 0, 1]) == 2.0
    assert float(out["v10_variance"][0, 0, 1]) == 5.0
    assert out["u10_variance"].attrs == {"units": "(m/s)^2", "long_name": "u"}
    assert out["v10_variance"].attrs == {"long_name": "v"}


def test_multi_target_to_xarray_rejects_wrong_distribution_length(wind_field):
    data, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])

    # Single-output length (12) instead of 2 * 12 = 24.
    with pytest.raises(ValueError, match=r"12 points.*expects 24.*2 targets"):
        spec.to_xarray(_diagonal_gaussian(np.zeros(data.n), np.ones(data.n)))


def test_multi_target_samples_preserve_spatial_and_cross_output_correlation():
    dataset = xr.Dataset(
        {
            "u10": (("site",), [1.0, 2.0], {"units": "m/s"}),
            "v10": (("site",), [3.0, 4.0], {"units": "m s-1"}),
        },
        coords={"site": [0.0, 1.0]},
    )
    _, spec = from_xarray(dataset, target=["u10", "v10"], inputs=["site"])

    # Blocked order: [u_0, u_1, v_0, v_1].
    mean = jnp.array([1.0, -2.0, 5.0, 10.0])
    covariance = np.array(
        [
            [1.0, 0.8, -0.6, -0.4],
            [0.8, 1.0, -0.4, -0.6],
            [-0.6, -0.4, 1.5, 0.9],
            [-0.4, -0.6, 0.9, 1.5],
        ]
    )
    dist = GaussianDistribution(
        loc=mean,
        scale=lx.MatrixLinearOperator(
            jnp.asarray(covariance), lx.positive_semidefinite_tag
        ),
    )

    out = spec.to_xarray(dist, num_samples=25_000, key=jr.key(0))

    assert set(out.data_vars) == {"u10", "v10"}
    assert out["u10"].dims == ("sample", "site")
    assert out["v10"].dims == ("sample", "site")
    assert out["u10"].attrs == {
        "units": "m/s",
        "description": "joint posterior predictive draws",
    }
    assert out["v10"].attrs == {
        "units": "m s-1",
        "description": "joint posterior predictive draws",
    }
    stacked = np.concatenate([out["u10"].values, out["v10"].values], axis=1)
    np.testing.assert_allclose(stacked.mean(axis=0), np.asarray(mean), atol=0.04)
    np.testing.assert_allclose(np.cov(stacked.T), covariance, atol=0.04)


def test_multi_target_samples_refuse_diagonal_covariance_and_missing_key(wind_field):
    data, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])
    dist = _diagonal_gaussian(np.zeros(2 * data.n), np.ones(2 * data.n))

    with pytest.raises(ValueError, match="key"):
        spec.to_xarray(dist, num_samples=5)
    with pytest.raises(ValueError, match='covariance="dense"'):
        spec.to_xarray(dist, num_samples=5, key=jr.key(0))


def test_multi_target_inputs_for_preserves_targets_and_attrs(wind_field):
    _, spec = from_xarray(
        wind_field,
        target=["u10", "v10"],
        inputs=["time", "lat", "elevation"],
        transforms=[Standardise()],
    )
    grid = wind_field.drop_vars(["u10", "v10"])
    grid["elevation"][0, 1] = np.nan

    test_inputs, test_spec = spec.inputs_for(grid)

    assert test_inputs.shape == (10, 3)
    assert test_spec.targets == ("u10", "v10")
    assert test_spec.targets_attrs == spec.targets_attrs
    test_spec.targets_attrs["u10"]["extra"] = 1
    assert "extra" not in spec.targets_attrs["u10"]


@pytest.mark.parametrize("chunk_size", [1, 5, 12, 100])
def test_multi_target_predict_matches_inputs_for_then_to_xarray(wind_field, chunk_size):
    _, spec = from_xarray(
        wind_field,
        target=["u10", "v10"],
        inputs=["time", "lat", "elevation"],
        transforms=[Standardise()],
    )
    grid = wind_field.drop_vars(["u10", "v10"])
    grid["elevation"][1, 2] = np.nan

    test_inputs, test_spec = spec.inputs_for(grid)
    expected = test_spec.to_xarray(_toy_multi_predict_fn(test_inputs))

    out = spec.predict(_toy_multi_predict_fn, grid, chunk_size=chunk_size)

    xr.testing.assert_allclose(out, expected)
    assert np.isnan(out["u10_mean"][:, 1, 2]).all()
    assert np.isnan(out["v10_mean"][:, 1, 2]).all()
    assert out["u10_mean"].attrs == {"units": "m/s", "long_name": "u"}
    assert out["u10_variance"].attrs == {"units": "(m/s)^2", "long_name": "u"}
    assert out["v10_mean"].attrs == {"units": "m s-1", "long_name": "v"}
    assert out["v10_variance"].attrs == {"units": "(m s-1)^2", "long_name": "v"}


def test_multi_target_predict_compiles_once_for_every_chunk(wind_field):
    _, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])
    traces = []

    def predict_fn(inputs):
        traces.append(inputs.shape)
        return _toy_multi_predict_fn(inputs)

    spec.predict(predict_fn, wind_field.drop_vars(["u10", "v10"]), chunk_size=5)

    assert traces == [(5, 2)]


def test_multi_target_predict_rejects_wrong_shape(wind_field):
    _, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])

    # Single-output predict_fn returns length chunk_size instead of 2 * chunk_size.
    with pytest.raises(ValueError, match=r"2 targets.*blocked order"):
        spec.predict(_toy_predict_fn, wind_field, chunk_size=4)

    # Interleaved 2D array (chunk_size, 2) must not be silently flattened.
    class _TwoDResult:
        def __init__(self, inputs):
            self.mean = jnp.zeros((inputs.shape[0], 2))
            self.variance = jnp.ones((inputs.shape[0], 2))

    with pytest.raises(ValueError, match=r"2 targets.*blocked order"):
        spec.predict(_TwoDResult, wind_field, chunk_size=4)


def test_multi_target_predict_keeps_dask_grid_lazy(wind_field):
    pytest.importorskip("dask")
    _, spec = from_xarray(
        wind_field, target=["u10", "v10"], inputs=["time", "lat", "elevation"]
    )
    grid = wind_field.drop_vars(["u10", "v10"])
    grid["elevation"][1, 2] = np.nan
    calls = []

    def predict_fn(inputs):
        calls.append(inputs.shape)
        return _toy_multi_predict_fn(inputs)

    lazy = spec.predict(predict_fn, grid.chunk({"lat": 1}), chunk_size=3)

    for var in ("u10_mean", "u10_variance", "v10_mean", "v10_variance"):
        assert lazy[var].chunks is not None
    assert calls == []

    eager = spec.predict(_toy_multi_predict_fn, grid, chunk_size=3)
    xr.testing.assert_allclose(lazy.compute(), eager)


def test_multi_target_predict_keeps_dask_coordinate_grid_lazy(wind_field):
    pytest.importorskip("dask")
    _, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])
    calls = []

    def predict_fn(inputs):
        calls.append(inputs.shape)
        return _toy_multi_predict_fn(inputs)

    grid = wind_field.chunk({"lat": 1})
    assert grid["lat"].chunks is None
    lazy = spec.predict(predict_fn, grid, chunk_size=4)

    assert lazy["u10_mean"].chunks == ((1, 1), (3,))
    assert lazy["v10_variance"].chunks == ((1, 1), (3,))
    assert calls == []

    eager = spec.predict(_toy_multi_predict_fn, wind_field, chunk_size=4)
    xr.testing.assert_allclose(lazy.compute(), eager)


def test_multi_target_predict_handles_all_nan_dask_block(wind_field):
    pytest.importorskip("dask")
    _, spec = from_xarray(
        wind_field, target=["u10", "v10"], inputs=["lat", "elevation"]
    )
    grid = wind_field.drop_vars(["u10", "v10"])
    grid["elevation"][0, :] = np.nan  # entire first lat block is NaN

    lazy = spec.predict(_toy_multi_predict_fn, grid.chunk({"lat": 1}), chunk_size=2)
    computed = lazy.compute()
    eager = spec.predict(_toy_multi_predict_fn, grid, chunk_size=2)

    xr.testing.assert_allclose(computed, eager)
    assert np.isnan(computed["u10_mean"][0, :]).all()
    assert np.isnan(computed["v10_mean"][0, :]).all()


def test_scatter_works_on_multi_target_spec(wind_field):
    wind_field["u10"][0, 0, 0] = np.nan
    data, spec = from_xarray(wind_field, target=["u10", "v10"], inputs=["lat", "lon"])
    values = np.arange(2 * data.n, dtype=float).reshape(2, data.n)

    out = spec.scatter(
        values,
        name="wind_components",
        dims=("target",),
        coords={"target": list(spec.targets)},
        attrs={"units": "m/s"},
    )

    assert out.dims == ("target", "time", "lat", "lon")
    assert list(out["target"].values) == ["u10", "v10"]
    assert np.isnan(out.values[:, 0, 0, 0]).all()
    np.testing.assert_array_equal(out.values[..., spec.mask], values)


def _coupled_wind_grids() -> tuple[xr.Dataset, xr.Dataset]:
    """Coarse noisy training grid and fine noise-free test grid of two coupled fields."""
    rng = np.random.default_rng(0)

    def make_grid(lats, lons, noise_std: float) -> xr.Dataset:
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        latent_a = np.sin(lat_grid / 25.0)
        latent_b = np.cos(lon_grid / 30.0)
        u10 = 1.2 * latent_a + 0.6 * latent_b
        v10 = -0.7 * latent_a + 1.1 * latent_b
        if noise_std > 0.0:
            u10 = u10 + rng.normal(0.0, noise_std, size=u10.shape)
            v10 = v10 + rng.normal(0.0, noise_std, size=v10.shape)
        return xr.Dataset(
            {
                "u10": (("lat", "lon"), u10, {"units": "m/s"}),
                "v10": (("lat", "lon"), v10, {"units": "m/s"}),
            },
            coords={"lat": lats, "lon": lons},
        )

    coarse = make_grid(
        np.linspace(-60.0, 60.0, 7), np.linspace(0.0, 120.0, 7), noise_std=0.02
    )
    fine = make_grid(
        np.linspace(-50.0, 50.0, 9), np.linspace(10.0, 110.0, 11), noise_std=0.0
    )
    return coarse, fine


def test_oilmm_end_to_end_multi_target_workflow():
    import gpjax as gpx

    coarse, fine = _coupled_wind_grids()
    data, spec = from_xarray(
        coarse,
        target=["u10", "v10"],
        inputs=["lat", "lon"],
        transforms=[Standardise()],
    )

    model = gpx.models.create_oilmm_from_data(
        dataset=data,
        num_latent_gps=2,
        key=jr.key(0),
        kernel=gpx.kernels.RBF(),
    )
    model, _ = gpx.fit_scipy(
        model=model,
        objective=lambda m, d: -gpx.models.oilmm_mll(m, d),
        train_data=data,
        max_iters=100,
        verbose=False,
    )

    posterior = model.condition(data)
    fine_inputs = fine.drop_vars(["u10", "v10"])
    test_inputs, test_spec = spec.inputs_for(fine_inputs)
    out = test_spec.to_xarray(posterior(test_inputs, covariance="diagonal"))

    assert out["u10_mean"].sizes == {"lat": 9, "lon": 11}
    assert out["v10_mean"].sizes == {"lat": 9, "lon": 11}
    assert out["u10_mean"].attrs == {"units": "m/s"}
    assert out["v10_variance"].attrs == {"units": "(m/s)^2"}
    np.testing.assert_allclose(out["u10_mean"], fine["u10"], atol=0.15)
    np.testing.assert_allclose(out["v10_mean"], fine["v10"], atol=0.15)

    chunked = spec.predict(
        lambda x: posterior(x, covariance="diagonal"),
        fine_inputs,
        chunk_size=30,
    )
    xr.testing.assert_allclose(chunked, out)

    dense_dist = posterior(test_inputs, covariance="dense")
    draws = test_spec.to_xarray(dense_dist, num_samples=64, key=jr.key(1))
    assert draws["u10"].dims == ("sample", "lat", "lon")
    assert draws["v10"].dims == ("sample", "lat", "lon")
    assert np.isfinite(draws["u10"].values).all()
    assert np.isfinite(draws["v10"].values).all()
    np.testing.assert_allclose(draws["u10"].mean("sample"), out["u10_mean"], atol=0.1)
    np.testing.assert_allclose(draws["v10"].mean("sample"), out["v10_mean"], atol=0.1)


def test_icm_multioutput_gaussian_end_to_end_workflow():
    import gpjax as gpx

    coarse, fine = _coupled_wind_grids()
    data, spec = from_xarray(
        coarse,
        target=["u10", "v10"],
        inputs=["lat", "lon"],
        transforms=[Standardise()],
    )

    coregionalization = gpx.parameters.CoregionalizationMatrix(
        num_outputs=2, rank=2, key=jr.key(2)
    )
    kernel = gpx.kernels.ICMKernel(
        base_kernel=gpx.kernels.RBF(lengthscale=jnp.array([1.0, 1.0])),
        coregionalization_matrix=coregionalization,
    )
    prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
    model = prior * gpx.likelihoods.MultiOutputGaussian(
        num_outputs=2, obs_stddev=jnp.array([0.05, 0.05])
    )
    model, _ = gpx.fit_scipy(
        model=model,
        objective=lambda m, d: -gpx.objectives.conjugate_mll(m, d),
        train_data=data,
        max_iters=100,
        verbose=False,
    )

    posterior = model.condition(data)
    fine_inputs = fine.drop_vars(["u10", "v10"])
    test_inputs, test_spec = spec.inputs_for(fine_inputs)
    pred_dist = posterior(test_inputs)
    out = test_spec.to_xarray(pred_dist)

    assert out["u10_mean"].sizes == {"lat": 9, "lon": 11}
    assert out["v10_mean"].sizes == {"lat": 9, "lon": 11}
    assert out["u10_mean"].attrs == {"units": "m/s"}
    assert out["v10_variance"].attrs == {"units": "(m/s)^2"}
    np.testing.assert_allclose(out["u10_mean"], fine["u10"], atol=0.15)
    np.testing.assert_allclose(out["v10_mean"], fine["v10"], atol=0.15)

    chunked = spec.predict(posterior, fine_inputs, chunk_size=30)
    xr.testing.assert_allclose(chunked, out)

    draws = test_spec.to_xarray(pred_dist, num_samples=64, key=jr.key(3))
    assert draws["u10"].dims == ("sample", "lat", "lon")
    assert draws["v10"].dims == ("sample", "lat", "lon")
    assert np.isfinite(draws["u10"].values).all()
    assert np.isfinite(draws["v10"].values).all()
    np.testing.assert_allclose(draws["u10"].mean("sample"), out["u10_mean"], atol=0.1)
    np.testing.assert_allclose(draws["v10"].mean("sample"), out["v10_mean"], atol=0.1)


# --- cftime calendars --------------------------------------------------------

_NOLEAP_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


@dataclass(frozen=True)
class _FakeCFTime:
    """Minimal duck-typed cftime datetime for tests without cftime installed."""

    year: int
    month: int
    day: int
    hour: int = 0
    minute: int = 0
    second: int = 0
    calendar: str = "noleap"

    def _day_number(self) -> int:
        if self.calendar == "360_day":
            return self.year * 360 + (self.month - 1) * 30 + (self.day - 1)
        if self.calendar == "noleap":
            return (
                self.year * 365
                + sum(_NOLEAP_MONTH_DAYS[: self.month - 1])
                + (self.day - 1)
            )
        raise ValueError(f"unsupported fake calendar {self.calendar!r}")

    def _subday(self) -> datetime.timedelta:
        return datetime.timedelta(
            hours=self.hour, minutes=self.minute, seconds=self.second
        )

    def _key(self) -> tuple[int, int, int, int, int, int]:
        return (
            self.year,
            self.month,
            self.day,
            self.hour,
            self.minute,
            self.second,
        )

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, _FakeCFTime) or other.calendar != self.calendar:
            raise TypeError("cannot compare dates from different calendars")
        return self._key() < other._key()

    def __sub__(self, other: object) -> datetime.timedelta:
        if not isinstance(other, _FakeCFTime) or other.calendar != self.calendar:
            raise TypeError("cannot subtract dates from different calendars")
        return datetime.timedelta(days=self._day_number() - other._day_number()) + (
            self._subday() - other._subday()
        )


def _cftime_dataset(times, lats=(10.0, 20.0)) -> xr.Dataset:
    time_array = np.empty(len(times), dtype=object)
    time_array[:] = list(times)
    values = np.arange(len(times) * len(lats), dtype=float).reshape(
        len(times), len(lats)
    )
    return xr.Dataset(
        {"t2m": (("time", "lat"), values, {"units": "K"})},
        coords={"time": time_array, "lat": np.asarray(lats, dtype=float)},
    )


@pytest.mark.parametrize(
    ("calendar", "expected_year_days"),
    [("noleap", 365.0), ("360_day", 360.0)],
)
def test_cftime_inputs_become_fractional_days_since_earliest(
    calendar, expected_year_days
):
    # Unsorted times with sub-day offsets and a one-year span.
    t_mid = _FakeCFTime(2500, 1, 2, hour=12, calendar=calendar)
    t_start = _FakeCFTime(2500, 1, 1, calendar=calendar)
    t_next_year = _FakeCFTime(2501, 1, 1, hour=6, calendar=calendar)
    dataset = _cftime_dataset([t_mid, t_start, t_next_year], lats=(10.0,))

    data, spec = from_xarray(dataset, target="t2m", inputs=["time"])

    assert spec.time_origins["time"] == t_start
    np.testing.assert_allclose(data.X[:, 0], [1.5, 0.0, expected_year_days + 0.25])


def test_cftime_missing_entries_are_dropped_when_dropna_true():
    t0 = _FakeCFTime(2000, 1, 1, calendar="noleap")
    t1 = _FakeCFTime(2000, 1, 3, calendar="noleap")
    dataset = _cftime_dataset([t0, None, t1, np.nan], lats=(10.0, 20.0))

    data, spec = from_xarray(dataset, target="t2m", inputs=["time", "lat"])

    assert spec.time_origins["time"] == t0
    assert spec.n_dropped == 4
    assert data.n == 4
    np.testing.assert_array_equal(data.X[:, 0], [0.0, 0.0, 2.0, 2.0])


def test_cftime_missing_entries_raise_when_dropna_false():
    t0 = _FakeCFTime(2000, 1, 1, calendar="360_day")
    dataset = _cftime_dataset([t0, None], lats=(10.0,))

    with pytest.raises(ValueError, match="1 cell"):
        from_xarray(dataset, target="t2m", inputs=["time"], dropna=False)


@pytest.mark.parametrize("missing", [[None, None], [None, np.nan]])
def test_cftime_all_missing_input_raises_clearly(missing):
    dataset = _cftime_dataset(missing, lats=(10.0,))

    with pytest.raises(ValueError, match="no cells"):
        from_xarray(dataset, target="t2m", inputs=["time"])
    with pytest.raises(ValueError, match="2 cell"):
        from_xarray(dataset, target="t2m", inputs=["time"], dropna=False)


def test_cftime_mixed_calendars_in_training_are_rejected():
    times = [
        _FakeCFTime(2000, 1, 1, calendar="noleap"),
        _FakeCFTime(2000, 1, 2, calendar="360_day"),
    ]
    dataset = _cftime_dataset(times, lats=(10.0,))

    with pytest.raises(ValueError, match=r"noleap.*360_day"):
        from_xarray(dataset, target="t2m", inputs=["time"])


def test_cftime_mixed_with_non_cftime_in_training_is_rejected():
    times = [_FakeCFTime(2000, 1, 1, calendar="noleap"), "2000-01-02"]
    dataset = _cftime_dataset(times, lats=(10.0,))

    with pytest.raises(TypeError, match="time"):
        from_xarray(dataset, target="t2m", inputs=["time"])


def test_cftime_target_is_rejected():
    times = np.empty(2, dtype=object)
    times[:] = [
        _FakeCFTime(2000, 1, 1, calendar="noleap"),
        _FakeCFTime(2000, 1, 2, calendar="noleap"),
    ]
    dataset = xr.Dataset({"stamp": (("site",), times)}, coords={"site": [0.0, 1.0]})

    with pytest.raises(TypeError, match="stamp"):
        from_xarray(dataset, target="stamp", inputs=["site"])


def test_cftime_inputs_for_and_to_xarray_round_trip_preserves_coords():
    t0 = _FakeCFTime(2000, 1, 1, calendar="noleap")
    t1 = _FakeCFTime(2000, 1, 3, calendar="noleap")
    train = _cftime_dataset([t0, t1], lats=(10.0, 20.0))
    _, spec = from_xarray(train, target="t2m", inputs=["time", "lat"])

    t_before = _FakeCFTime(1999, 12, 31, calendar="noleap")
    t_after = _FakeCFTime(2000, 1, 5, hour=12, calendar="noleap")
    grid = _cftime_dataset([t_before, None, t_after], lats=(10.0,)).drop_vars("t2m")

    test_inputs, test_spec = spec.inputs_for(grid)
    out = test_spec.to_xarray(
        _diagonal_gaussian(
            np.arange(test_inputs.shape[0], dtype=float),
            np.ones(test_inputs.shape[0]),
        )
    )

    np.testing.assert_allclose(test_inputs[:, 0], [-1.0, 4.5])
    assert list(out.coords["time"].values) == [t_before, None, t_after]
    assert np.isnan(out["t2m_mean"][1, 0])
    assert float(out["t2m_mean"][0, 0]) == 0.0
    assert float(out["t2m_mean"][2, 0]) == 1.0


@pytest.mark.parametrize(
    ("calendar", "period"),
    [("noleap", 365.0), ("360_day", 360.0)],
)
def test_cftime_with_cyclic_and_standardise_transforms(calendar, period):
    t0 = _FakeCFTime(2000, 1, 1, calendar=calendar)
    t_mid = _FakeCFTime(2000, 7, 1, calendar=calendar)
    t_year = _FakeCFTime(2001, 1, 1, calendar=calendar)
    dataset = _cftime_dataset([t0, t_mid, t_year], lats=(10.0, 20.0))

    data_cyc, spec_cyc = from_xarray(
        dataset,
        target="t2m",
        inputs=["time", "lat"],
        transforms=[Cyclic("time", period=period), Standardise(["lat"])],
    )

    assert spec_cyc.columns == ("time_sin", "time_cos", "lat")
    # t0 and t_year are one calendar year apart, so their cyclic encodings match.
    np.testing.assert_allclose(data_cyc.X[0, :2], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(data_cyc.X[4, :2], [0.0, 1.0], atol=1e-12)

    data_std, spec_std = from_xarray(
        dataset, target="t2m", inputs=["time"], transforms=[Standardise(["time"])]
    )
    np.testing.assert_allclose(data_std.X.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(data_std.X.std(axis=0), 1.0)
    reproduced, _ = spec_std.inputs_for(dataset.drop_vars("t2m"))
    # time has length 3; training repeated each time step over the 2 latitudes.
    np.testing.assert_allclose(reproduced, data_std.X[::2])


def test_cftime_predict_works_on_eager_and_dask_grids():
    pytest.importorskip("dask")
    t0 = _FakeCFTime(2000, 1, 1, calendar="360_day")
    t1 = _FakeCFTime(2000, 1, 2, calendar="360_day")
    t2 = _FakeCFTime(2000, 1, 4, calendar="360_day")
    train = _cftime_dataset([t0, t1, t2], lats=(10.0, 20.0))
    _, spec = from_xarray(
        train,
        target="t2m",
        inputs=["time", "lat"],
        transforms=[Cyclic("time", period=360.0), Standardise(["lat"])],
    )

    # Include an all-missing time slice so one Dask block has only None entries.
    grid = _cftime_dataset([t0, None, t2], lats=(10.0, 20.0))
    test_inputs, test_spec = spec.inputs_for(grid.drop_vars("t2m"))
    expected = test_spec.to_xarray(_toy_predict_fn(test_inputs))

    eager = spec.predict(_toy_predict_fn, grid.drop_vars("t2m"), chunk_size=2)
    xr.testing.assert_allclose(eager, expected)
    assert list(eager.coords["time"].values) == [t0, None, t2]
    assert np.isnan(eager["t2m_mean"][1]).all()

    calls = []

    def predict_fn(inputs):
        calls.append(inputs.shape)
        return _toy_predict_fn(inputs)

    lazy = spec.predict(predict_fn, grid.chunk({"time": 1}), chunk_size=2)
    assert lazy["t2m_mean"].chunks == ((1, 1, 1), (2,))
    assert calls == []
    computed = lazy.compute()
    xr.testing.assert_allclose(computed, expected)
    assert list(computed.coords["time"].values) == [t0, None, t2]


def test_cftime_mismatched_calendar_is_rejected_in_inputs_for_and_predict():
    train = _cftime_dataset(
        [
            _FakeCFTime(2000, 1, 1, calendar="noleap"),
            _FakeCFTime(2000, 1, 2, calendar="noleap"),
        ],
        lats=(10.0,),
    )
    _, spec = from_xarray(train, target="t2m", inputs=["time"])
    other_calendar = _cftime_dataset(
        [_FakeCFTime(2000, 1, 1, calendar="360_day")], lats=(10.0,)
    )

    with pytest.raises(ValueError, match=r"360_day.*noleap"):
        spec.inputs_for(other_calendar)
    with pytest.raises(ValueError, match=r"360_day.*noleap"):
        spec.predict(_toy_predict_fn, other_calendar)


def test_cftime_vs_datetime64_and_numeric_mismatches_raise_type_error(field):
    cftime_train = _cftime_dataset(
        [
            _FakeCFTime(2000, 1, 1, calendar="noleap"),
            _FakeCFTime(2000, 1, 2, calendar="noleap"),
        ],
        lats=(10.0,),
    )
    _, cftime_spec = from_xarray(cftime_train, target="t2m", inputs=["time"])

    dt64_grid = xr.Dataset(
        coords={"time": np.array(["2000-01-01"], dtype="datetime64[ns]")}
    )
    numeric_grid = xr.Dataset(coords={"time": [0.0, 1.0]})
    string_grid = xr.Dataset(coords={"time": np.array(["bad"], dtype=object)})

    with pytest.raises(TypeError, match=r"cftime.*datetime64"):
        cftime_spec.inputs_for(dt64_grid)
    with pytest.raises(TypeError, match=r"cftime.*datetime64"):
        cftime_spec.predict(_toy_predict_fn, dt64_grid)
    with pytest.raises(TypeError, match="time"):
        cftime_spec.inputs_for(numeric_grid)
    with pytest.raises(TypeError, match="time"):
        cftime_spec.predict(_toy_predict_fn, numeric_grid)
    with pytest.raises(TypeError, match="time"):
        cftime_spec.inputs_for(string_grid)

    _, dt64_spec = from_xarray(field, target="t2m", inputs=["time"])
    with pytest.raises(TypeError, match=r"datetime64.*cftime"):
        dt64_spec.inputs_for(cftime_train)

    _, numeric_spec = from_xarray(field, target="t2m", inputs=["lat"])
    cftime_lat = xr.Dataset(
        coords={
            "lat": np.array([_FakeCFTime(2000, 1, 1, calendar="noleap")], dtype=object)
        }
    )
    with pytest.raises(TypeError, match=r"lat.*cftime"):
        numeric_spec.inputs_for(cftime_lat)


def test_gpjax_xarray_works_without_cftime_installed():
    probe = (
        "import sys; sys.modules['cftime'] = None; "
        "import gpjax.xarray; assert hasattr(gpjax.xarray, 'from_xarray')"
    )

    subprocess.run([sys.executable, "-c", probe], check=True)


@pytest.mark.parametrize(
    ("calendar", "year_days"),
    [("noleap", 365.0), ("360_day", 360.0)],
)
def test_real_cftime_end_to_end_including_post_2262_and_dask(calendar, year_days):
    pytest.importorskip("cftime")
    pytest.importorskip("dask")

    # Multi-century dates past the np.datetime64[ns] 2262 limit.
    times = xr.date_range(
        "2500-01-01", periods=4, freq="90D", calendar=calendar, use_cftime=True
    )
    lats = np.array([10.0, 20.0])
    train = xr.Dataset(
        {"t2m": (("time", "lat"), np.arange(8.0).reshape(4, 2), {"units": "K"})},
        coords={"time": times, "lat": lats},
    )
    data, spec = from_xarray(
        train,
        target="t2m",
        inputs=["time", "lat"],
        transforms=[Cyclic("time", period=year_days), Standardise(["lat"])],
    )

    assert spec.time_origins["time"] == times[0]
    assert data.X.shape == (8, 3)

    later_times = xr.date_range(
        "2501-01-01", periods=3, freq="90D", calendar=calendar, use_cftime=True
    )
    pred_grid = xr.Dataset(
        {"mask_var": (("time", "lat"), np.ones((3, 2)))},
        coords={"time": later_times, "lat": lats},
    )
    test_inputs, test_spec = spec.inputs_for(pred_grid)
    # 2501-01-01 is exactly one calendar year after 2500-01-01.
    np.testing.assert_allclose(test_inputs[0, :2], [0.0, 1.0], atol=1e-12)

    out = test_spec.to_xarray(_toy_predict_fn(test_inputs))
    xr.testing.assert_identical(out.coords["time"], pred_grid.coords["time"])

    eager = spec.predict(_toy_predict_fn, pred_grid, chunk_size=2)
    xr.testing.assert_allclose(eager, out)
    xr.testing.assert_identical(eager.coords["time"], pred_grid.coords["time"])

    lazy = spec.predict(_toy_predict_fn, pred_grid.chunk({"time": 2}), chunk_size=2)
    assert lazy["t2m_mean"].chunks == ((2, 1), (2,))
    computed = lazy.compute()
    xr.testing.assert_allclose(computed, out)
    xr.testing.assert_identical(computed.coords["time"], pred_grid.coords["time"])


def test_real_cftime_calendar_aliases_and_mismatches(field):
    cftime = pytest.importorskip("cftime")

    train = xr.Dataset(
        {"t2m": (("time",), [1.0, 2.0])},
        coords={
            "time": np.array(
                [
                    cftime.DatetimeNoLeap(2000, 1, 1),
                    cftime.DatetimeNoLeap(2000, 1, 2, 12),
                ],
                dtype=object,
            )
        },
    )
    data, spec = from_xarray(train, target="t2m", inputs=["time"])
    np.testing.assert_allclose(data.X[:, 0], [0.0, 1.5])

    # "365_day" normalises to "noleap" in cftime, so prediction succeeds.
    alias_grid = xr.Dataset(
        coords={
            "time": np.array(
                [cftime.datetime(2000, 1, 3, calendar="365_day")], dtype=object
            )
        }
    )
    alias_inputs, _ = spec.inputs_for(alias_grid)
    np.testing.assert_allclose(alias_inputs[:, 0], [2.0])

    wrong_cal = xr.Dataset(
        coords={"time": np.array([cftime.Datetime360Day(2000, 1, 3)], dtype=object)}
    )
    with pytest.raises(ValueError, match=r"360_day.*noleap"):
        spec.inputs_for(wrong_cal)

    dt64_grid = xr.Dataset(
        coords={"time": np.array(["2000-01-03"], dtype="datetime64[ns]")}
    )
    with pytest.raises(TypeError, match=r"cftime.*datetime64"):
        spec.inputs_for(dt64_grid)

    _, dt64_spec = from_xarray(field, target="t2m", inputs=["time"])
    with pytest.raises(TypeError, match=r"datetime64.*cftime"):
        dt64_spec.inputs_for(train)


def test_cftime_and_multi_variable_targets_work_together():
    times = np.array(
        [_FakeCFTime(2000, 1, 1), _FakeCFTime(2000, 1, 4)],
        dtype=object,
    )
    lats = np.array([10.0, 20.0])
    ds = xr.Dataset(
        {
            "u10": (("time", "lat"), np.array([[1.0, 2.0], [3.0, 4.0]])),
            "v10": (("time", "lat"), np.array([[-1.0, -2.0], [-3.0, -4.0]])),
        },
        coords={"time": times, "lat": lats},
    )
    data, spec = from_xarray(ds, target=["u10", "v10"], inputs=["time", "lat"])
    assert data.y.shape == (4, 2)
    np.testing.assert_allclose(np.asarray(data.X[:, 0]), [0.0, 0.0, 3.0, 3.0])

    future = xr.Dataset(
        coords={
            "time": np.array([_FakeCFTime(2000, 1, 6)], dtype=object),
            "lat": lats,
        }
    )
    X_future, _ = spec.inputs_for(future)
    np.testing.assert_allclose(np.asarray(X_future[:, 0]), [5.0, 5.0])

    def predict_fn(x):
        n = x.shape[0]
        mean = jnp.concatenate([x[:, 0], -x[:, 0]])
        return GaussianDistribution(
            loc=mean, scale=lx.DiagonalLinearOperator(jnp.ones(2 * n))
        )

    out = spec.predict(predict_fn, future, chunk_size=2)
    np.testing.assert_allclose(out["u10_mean"].values, [[5.0, 5.0]])
    np.testing.assert_allclose(out["v10_mean"].values, [[-5.0, -5.0]])
