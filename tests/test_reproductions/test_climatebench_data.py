"""Tests of the data preparation of the ClimateBench reproduction.

The tests use small synthetic fields; they never read the ClimateBench data.
"""

import numpy as np
import pytest
from reproductions.climatebench.data import (
    Standardisation,
    fit_emission_patterns,
    join_along_time,
    new_scenario_inputs,
    rows_with_all_inputs,
    standardise_greenhouse_gases,
    training_inputs,
    training_targets,
)

import xarray as xr

_NUMBER_OF_LATITUDES = 4
_NUMBER_OF_LONGITUDES = 6


def _tolerance(dtype) -> dict[str, float]:
    if dtype == np.float32:
        return {"rtol": 1e-4, "atol": 1e-5}
    return {"rtol": 1e-10, "atol": 1e-10}


def _field(values: np.ndarray) -> xr.DataArray:
    return xr.DataArray(values, dims=("time", "latitude", "longitude"))


def _random_field(seed: int, number_of_years: int, dtype=np.float64) -> xr.DataArray:
    generator = np.random.default_rng(seed)
    values = generator.normal(
        size=(number_of_years, _NUMBER_OF_LATITUDES, _NUMBER_OF_LONGITUDES)
    )
    return _field((values + 3.0).astype(dtype))


def _scenario_inputs(seed: int, number_of_years: int) -> xr.Dataset:
    generator = np.random.default_rng(seed)
    return xr.Dataset(
        {
            "CO2": ("time", generator.uniform(0.0, 5000.0, number_of_years)),
            "CH4": ("time", generator.uniform(0.0, 0.8, number_of_years)),
            "BC": _random_field(seed + 1, number_of_years),
            "SO2": _random_field(seed + 2, number_of_years),
        }
    )


def _scenario_outputs(seed: int, number_of_years: int, number_of_members: int):
    generator = np.random.default_rng(seed)
    values = generator.normal(
        size=(
            number_of_years,
            number_of_members,
            _NUMBER_OF_LATITUDES,
            _NUMBER_OF_LONGITUDES,
        )
    )
    return xr.Dataset(
        {"tas": (("time", "member", "lat", "lon"), values)},
        coords={
            "time": np.arange(number_of_years),
            "member": np.arange(number_of_members),
        },
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_training_principal_components_have_mean_zero_and_variance_one(dtype):
    number_of_years = 30
    _, components = fit_emission_patterns(
        _random_field(0, number_of_years, dtype), number_of_patterns=3
    )

    assert components.shape == (number_of_years, 3)
    tolerance = _tolerance(dtype)
    np.testing.assert_allclose(components.mean(axis=0), 0.0, **tolerance)
    np.testing.assert_allclose(
        components.T @ components / (number_of_years - 1), np.eye(3), **tolerance
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_eigenvalues_are_those_of_the_sample_covariance(dtype):
    field = _random_field(1, 30, dtype)
    patterns, _ = fit_emission_patterns(field, number_of_patterns=3)

    rows = field.values.astype(np.float64).reshape(30, -1)
    covariance_eigenvalues = np.linalg.eigvalsh(np.cov(rows, rowvar=False, ddof=1))
    np.testing.assert_allclose(
        patterns.eigenvalues, covariance_eigenvalues[::-1][:3], **_tolerance(dtype)
    )


def test_patterns_and_components_rebuild_a_field_of_low_rank():
    generator = np.random.default_rng(2)
    number_of_years, number_of_cells = 25, _NUMBER_OF_LATITUDES * _NUMBER_OF_LONGITUDES
    weights = generator.normal(size=(number_of_years, 2))
    shapes = generator.normal(size=(2, number_of_cells))
    time_mean = generator.normal(size=number_of_cells)
    rows = time_mean + weights @ shapes
    field = _field(
        rows.reshape(number_of_years, _NUMBER_OF_LATITUDES, _NUMBER_OF_LONGITUDES)
    )

    patterns, components = fit_emission_patterns(field, number_of_patterns=2)

    rebuilt = components * np.sqrt(patterns.eigenvalues) @ patterns.patterns
    np.testing.assert_allclose(rebuilt, rows - rows.mean(axis=0), atol=1e-10)


def test_projection_does_not_remove_the_training_time_mean():
    """``eofs.Eof.projectField`` does not centre, so neither does the reproduction."""
    field = _random_field(3, 30)
    patterns, components = fit_emission_patterns(field, number_of_patterns=3)

    projected = patterns.principal_components(field)

    time_mean = field.values.reshape(30, -1).mean(axis=0)
    offset = time_mean @ patterns.patterns.T / np.sqrt(patterns.eigenvalues)
    np.testing.assert_allclose(projected - components, np.tile(offset, (30, 1)))


def test_cells_missing_in_all_years_are_skipped():
    """A field with its first latitude missing gives the patterns of the other latitudes."""
    field = _random_field(4, 30)
    with_missing_latitude = field.copy()
    with_missing_latitude[:, 0, :] = np.nan

    patterns, components = fit_emission_patterns(with_missing_latitude, 2)
    reference_patterns, reference_components = fit_emission_patterns(
        field.isel(latitude=slice(1, None)), 2
    )

    missing = np.arange(_NUMBER_OF_LONGITUDES)
    assert np.isnan(patterns.patterns[:, missing]).all()
    np.testing.assert_allclose(
        patterns.patterns[:, _NUMBER_OF_LONGITUDES:], reference_patterns.patterns
    )
    np.testing.assert_allclose(patterns.eigenvalues, reference_patterns.eigenvalues)
    np.testing.assert_allclose(components, reference_components)
    np.testing.assert_allclose(
        patterns.principal_components(with_missing_latitude),
        reference_patterns.principal_components(field.isel(latitude=slice(1, None))),
    )


def test_a_training_cell_missing_in_some_years_is_skipped_as_eofs_skips_it():
    """``eofs`` removes the time mean first, so one missing year makes the cell missing in all years."""
    field = _random_field(5, 30)
    field[3, 1, 1] = np.nan

    patterns, components = fit_emission_patterns(field, 2)

    cell = 1 * _NUMBER_OF_LONGITUDES + 1
    assert np.isnan(patterns.patterns[:, cell]).all()
    assert np.isfinite(np.delete(patterns.patterns, cell, axis=1)).all()
    assert np.isfinite(components).all()


def test_projecting_a_field_with_a_cell_missing_in_some_years_is_an_error():
    patterns, _ = fit_emission_patterns(_random_field(5, 30), 2)
    new_field = _random_field(6, 10)
    new_field[3, 1, 1] = np.nan
    with pytest.raises(ValueError, match="missing in some years but not in all"):
        patterns.principal_components(new_field)


def test_training_inputs_join_the_scenarios_in_the_reference_column_order():
    first, second = _scenario_inputs(10, 12), _scenario_inputs(20, 8)

    inputs, patterns = training_inputs([first, second], number_of_patterns=5)

    assert inputs.shape == (20, 12)
    np.testing.assert_array_equal(
        inputs[:, 0], np.concatenate([first["CO2"].values, second["CO2"].values])
    )
    np.testing.assert_array_equal(
        inputs[:, 1], np.concatenate([first["CH4"].values, second["CH4"].values])
    )
    joined = join_along_time([first, second])
    _, black_carbon_components = fit_emission_patterns(joined["BC"], 5)
    _, sulphur_dioxide_components = fit_emission_patterns(joined["SO2"], 5)
    np.testing.assert_allclose(inputs[:, 2:7], black_carbon_components)
    np.testing.assert_allclose(inputs[:, 7:12], sulphur_dioxide_components)

    new_inputs = new_scenario_inputs(_scenario_inputs(30, 6), patterns)
    assert new_inputs.shape == (6, 12)


def test_training_targets_equal_the_reference_join_then_member_average():
    scenarios = [_scenario_outputs(40, 5, 3), _scenario_outputs(50, 4, 1)]

    targets = training_targets(scenarios, "tas")

    # The reference joins along time first; absent members become NaN, and the
    # average over members skips them.
    reference = join_along_time(scenarios)["tas"].mean("member")
    np.testing.assert_allclose(targets, reference.values.reshape(9, -1))


def test_rows_with_a_missing_input_are_found():
    inputs = np.array([[1.0, 2.0], [np.nan, 2.0], [3.0, np.nan], [4.0, 5.0]])
    np.testing.assert_array_equal(
        rows_with_all_inputs(inputs), [True, False, False, True]
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_standardisation_of_columns_uses_one_degree_of_freedom(dtype):
    values = np.array([[1.0, 10.0], [2.0, 30.0], [6.0, 20.0]], dtype=dtype)

    standardisation = Standardisation.of_columns(values)
    standardised = standardisation.apply(values)

    tolerance = _tolerance(dtype)
    np.testing.assert_allclose(standardised.mean(axis=0), 0.0, **tolerance)
    np.testing.assert_allclose(standardised.std(axis=0, ddof=1), 1.0, **tolerance)
    np.testing.assert_allclose(
        standardisation.invert(standardised), values, **tolerance
    )


def test_standardisation_of_all_values_is_one_scalar_with_no_degree_of_freedom():
    values = np.array([[1.0, 2.0], [4.0, 9.0]])

    standardisation = Standardisation.of_all_values(values)

    assert standardisation.mean.shape == ()
    np.testing.assert_allclose(standardisation.mean, 4.0)
    np.testing.assert_allclose(standardisation.standard_deviation, np.std(values))


def test_only_the_greenhouse_gas_columns_are_standardised():
    generator = np.random.default_rng(6)
    inputs = generator.normal(size=(10, 12))
    standardisation = Standardisation.of_columns(inputs[:, :2])

    standardised = standardise_greenhouse_gases(inputs, standardisation)

    np.testing.assert_allclose(
        standardised[:, :2], standardisation.apply(inputs[:, :2])
    )
    np.testing.assert_array_equal(standardised[:, 2:], inputs[:, 2:])
