"""The inputs and the outputs of the ClimateBench Gaussian process baseline.

This module does the preprocessing of ``baseline_models/ClimateBenchGP_tas.ipynb``
and ``baseline_models/utils.py`` in https://github.com/duncanwp/ClimateBench,
with NumPy and xarray in place of ``eofs`` and pandas.

**Inputs.** Each year is one row of 12 inputs, in this column order:

- column 0: ``CO2``, the cumulative anthropogenic CO2 emissions since 1850.
- column 1: ``CH4``, the anthropogenic CH4 emissions of the year.
- columns 2 to 6: the first 5 principal components of the black carbon
  emission field (``BC``).
- columns 7 to 11: the first 5 principal components of the sulphur dioxide
  emission field (``SO2``).

The model standardises the ``CO2`` and ``CH4`` columns with the mean and the
standard deviation of the training rows. The reference first divides ``CO2`` by
9500 and ``CH4`` by 0.8; standardisation removes that scale, so this module
does not do it.

**Outputs.** Each year is one row of the values of one climate variable in all
grid cells (96 latitudes by 144 longitudes, 13 824 cells), averaged over the
ensemble members of the scenario.

**Data files.** Each scenario has two netCDF files, ``inputs_<scenario>.nc``
and ``outputs_<scenario>.nc``, in the ClimateBench data record on Zenodo
(https://doi.org/10.5281/zenodo.7064308, licence CC BY 4.0).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import xarray as xr

TRAINING_SCENARIOS = (
    "ssp126",
    "ssp370",
    "ssp585",
    "historical",
    "hist-GHG",
    "hist-aer",
)
"""The scenarios that the reference trains on (``train_files`` in the notebook)."""

TEST_SCENARIO = "ssp245"
"""The scenario that the benchmark tests on."""

NUMBER_OF_PRINCIPAL_COMPONENTS = 5
"""The number of principal components of each aerosol emission field."""

GREENHOUSE_GAS_COLUMNS = slice(0, 2)
"""The input columns of ``CO2`` and ``CH4``, which the model standardises."""


def open_scenario(data_directory: Path, scenario: str) -> tuple[xr.Dataset, xr.Dataset]:
    """Open the input file and the output file of one scenario.

    Reading the files needs a netCDF backend for xarray, for example
    ``netCDF4`` or ``h5netcdf``. GPJax does not install one.

    Args:
        data_directory: The directory that holds the ClimateBench netCDF files.
        scenario: The name of the scenario, for example ``"ssp245"``.

    Returns:
        The inputs (emissions) and the outputs (climate fields) of the scenario.
    """
    inputs = xr.open_dataset(Path(data_directory) / f"inputs_{scenario}.nc")
    outputs = xr.open_dataset(Path(data_directory) / f"outputs_{scenario}.nc")
    return inputs, outputs


def _year_rows(field: xr.DataArray) -> np.ndarray:
    """The values of a field as an array with one row for each year."""
    values = field.transpose("time", ...).values.astype(np.float64)
    return values.reshape(values.shape[0], -1)


def _missing_cells(rows: np.ndarray) -> np.ndarray:
    """The cells that are missing in all rows; a cell missing in some rows only is an error."""
    missing = np.isnan(rows)
    if not np.array_equal(missing.any(axis=0), missing.all(axis=0)):
        raise ValueError("A grid cell is missing in some years but not in all years.")
    return missing.all(axis=0)


@dataclass(frozen=True)
class EmissionPatterns:
    """The leading spatial patterns of one emission field in the training years.

    Climate science calls each pattern an empirical orthogonal function and the
    time series of its weight a principal component. The patterns are the right
    singular vectors of the field after the time mean of each grid cell is
    removed. This is ``eofs.standard.Eof`` with no weights, ``center=True`` and
    ``ddof=1``, as the reference uses it. As in ``eofs``, the time mean of a
    cell that is missing in one training year is NaN, so that cell is missing
    in all years and has no weight in the patterns.

    Attributes:
        patterns: Shape ``(K, C)``: the ``K`` leading patterns over the ``C``
            grid cells. A cell that is missing in the field is NaN.
        eigenvalues: Shape ``(K,)``: the variance of each principal component
            in the training years, ``s_k² / (T - 1)``, where ``s_k`` is a
            singular value and ``T`` the number of training years.
    """

    patterns: np.ndarray
    eigenvalues: np.ndarray

    def principal_components(self, field: xr.DataArray) -> np.ndarray:
        """Project a field onto the patterns: the principal components of new years.

        This is ``Eof.projectField(field, neofs=K, eofscaling=1)`` of ``eofs``,
        which the reference uses for the test scenario. ``eofs`` does not remove
        the training time mean before it projects, so the principal components
        of the training field from this method differ from those of
        :func:`fit_emission_patterns` by a constant row. The reference has this
        difference; this method keeps it.

        Args:
            field: The emission field, with a ``time`` dimension and the same
                grid as the training field.

        Returns:
            Shape ``(T, K)``: the field times each pattern, divided by the
            square root of the pattern's eigenvalue.
        """
        rows = _year_rows(field)
        missing = _missing_cells(rows)
        if not np.array_equal(missing, np.isnan(self.patterns[0])):
            raise ValueError("The field and the patterns have different missing cells.")
        valid = ~missing
        return rows[:, valid] @ self.patterns[:, valid].T / np.sqrt(self.eigenvalues)


def fit_emission_patterns(
    field: xr.DataArray, number_of_patterns: int = NUMBER_OF_PRINCIPAL_COMPONENTS
) -> tuple[EmissionPatterns, np.ndarray]:
    """Find the leading patterns of an emission field and their principal components.

    Args:
        field: The emission field in the training years, with a ``time``
            dimension.
        number_of_patterns: The number of patterns ``K`` to keep.

    Returns:
        The patterns, and the principal components of the training years with
        shape ``(T, K)``. Each principal component has mean zero and variance
        one (``Eof.pcs(npcs=K, pcscaling=1)`` of ``eofs``).
    """
    rows = _year_rows(field)
    number_of_years = rows.shape[0]
    anomalies = rows - rows.mean(axis=0)
    valid = ~_missing_cells(anomalies)
    left, singular_values, right = np.linalg.svd(
        anomalies[:, valid], full_matrices=False
    )
    eigenvalues = singular_values[:number_of_patterns] ** 2 / (number_of_years - 1)
    patterns = np.full((number_of_patterns, rows.shape[1]), np.nan)
    patterns[:, valid] = right[:number_of_patterns]
    principal_components = (
        left[:, :number_of_patterns]
        * singular_values[:number_of_patterns]
        / np.sqrt(eigenvalues)
    )
    return EmissionPatterns(patterns, eigenvalues), principal_components


@dataclass(frozen=True)
class AerosolPatterns:
    """The emission patterns of black carbon and of sulphur dioxide.

    Attributes:
        black_carbon: The patterns of the ``BC`` field.
        sulphur_dioxide: The patterns of the ``SO2`` field.
    """

    black_carbon: EmissionPatterns
    sulphur_dioxide: EmissionPatterns


def join_along_time(datasets: Sequence[xr.Dataset]) -> xr.Dataset:
    """Join datasets along ``time`` as the reference does, with ``xr.concat``.

    The options are the defaults of ``xr.concat`` when the reference was
    written. xarray plans to change these defaults, so they are explicit here.
    """
    return xr.concat(
        list(datasets),
        dim="time",
        data_vars="all",
        coords="different",
        compat="equals",
        join="outer",
    )


def training_inputs(
    scenarios: Sequence[xr.Dataset],
    number_of_patterns: int = NUMBER_OF_PRINCIPAL_COMPONENTS,
) -> tuple[np.ndarray, AerosolPatterns]:
    """The input rows of the training scenarios, and the aerosol patterns they give.

    The reference joins the scenarios along ``time`` and then finds the
    patterns of the joined fields (``create_predictor_data`` in ``utils.py``).

    Args:
        scenarios: The input datasets of the training scenarios, in order.
        number_of_patterns: The number of principal components of each
            aerosol field.

    Returns:
        The inputs with shape ``(T, 2 + 2K)`` in the column order of this
        module, not yet standardised, and the aerosol patterns.
    """
    joined = join_along_time(scenarios)
    black_carbon, black_carbon_components = fit_emission_patterns(
        joined["BC"], number_of_patterns
    )
    sulphur_dioxide, sulphur_dioxide_components = fit_emission_patterns(
        joined["SO2"], number_of_patterns
    )
    inputs = np.column_stack(
        [
            joined["CO2"].values.astype(np.float64),
            joined["CH4"].values.astype(np.float64),
            black_carbon_components,
            sulphur_dioxide_components,
        ]
    )
    return inputs, AerosolPatterns(black_carbon, sulphur_dioxide)


def new_scenario_inputs(scenario: xr.Dataset, patterns: AerosolPatterns) -> np.ndarray:
    """The input rows of a new scenario, with the training patterns.

    Args:
        scenario: The input dataset of the scenario.
        patterns: The aerosol patterns of the training scenarios.

    Returns:
        The inputs with shape ``(T, 2 + 2K)`` in the column order of this
        module, not yet standardised (``get_test_data`` in ``utils.py``).
    """
    return np.column_stack(
        [
            scenario["CO2"].values.astype(np.float64),
            scenario["CH4"].values.astype(np.float64),
            patterns.black_carbon.principal_components(scenario["BC"]),
            patterns.sulphur_dioxide.principal_components(scenario["SO2"]),
        ]
    )


def member_mean(outputs: xr.Dataset, variable: str) -> xr.DataArray:
    """One climate variable of a scenario, averaged over the ensemble members.

    Args:
        outputs: The output dataset of the scenario.
        variable: The name of the variable, for example ``"tas"``.

    Returns:
        The variable with dimensions ``(time, lat, lon)``.
    """
    return outputs[variable].mean("member").transpose("time", "lat", "lon")


def training_targets(scenarios: Sequence[xr.Dataset], variable: str) -> np.ndarray:
    """The output rows of the training scenarios.

    The reference joins the scenarios along ``time`` and then averages over
    ``member``. The scenarios do not all have the same number of members, so
    the join fills the absent members with NaN and the average skips them.
    The average of each scenario on its own, joined after, gives the same
    rows.

    Args:
        scenarios: The output datasets of the training scenarios, in the order
            of their inputs.
        variable: The name of the variable, for example ``"tas"``.

    Returns:
        Shape ``(T, C)``: one row for each year, one column for each grid cell.
    """
    return np.concatenate(
        [_year_rows(member_mean(outputs, variable)) for outputs in scenarios]
    )


def rows_with_all_inputs(inputs: np.ndarray) -> np.ndarray:
    """The rows that have no missing input; the reference drops all other rows.

    Args:
        inputs: Shape ``(T, D)``.

    Returns:
        Shape ``(T,)``: true for each row with no NaN.
    """
    return ~np.isnan(inputs).any(axis=1)


@dataclass(frozen=True)
class Standardisation:
    """Subtract a mean and divide by a standard deviation, and the inverse.

    Attributes:
        mean: The mean to subtract; a scalar or one value for each column.
        standard_deviation: The standard deviation to divide by, with the
            shape of ``mean``.
    """

    mean: np.ndarray
    standard_deviation: np.ndarray

    @classmethod
    def of_columns(cls, values: np.ndarray) -> "Standardisation":
        """The mean and standard deviation of each column, with ``ddof=1``.

        This is pandas' default, which the reference uses for ``CO2`` and
        ``CH4``.
        """
        return cls(values.mean(axis=0), values.std(axis=0, ddof=1))

    @classmethod
    def of_all_values(cls, values: np.ndarray) -> "Standardisation":
        """One mean and one standard deviation of all values, with ``ddof=0``.

        This is NumPy's default, which the reference uses for the outputs.
        """
        return cls(np.asarray(values.mean()), np.asarray(values.std()))

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Standardise ``values``."""
        return (values - self.mean) / self.standard_deviation

    def invert(self, values: np.ndarray) -> np.ndarray:
        """Undo :meth:`apply`."""
        return values * self.standard_deviation + self.mean


def standardise_greenhouse_gases(
    inputs: np.ndarray, standardisation: Standardisation
) -> np.ndarray:
    """Standardise the ``CO2`` and ``CH4`` columns; keep the principal components.

    Args:
        inputs: Shape ``(T, 2 + 2K)`` in the column order of this module.
        standardisation: The standardisation of the two columns, from the
            training rows.

    Returns:
        A copy of ``inputs`` with the two columns standardised.
    """
    standardised = inputs.copy()
    standardised[:, GREENHOUSE_GAS_COLUMNS] = standardisation.apply(
        inputs[:, GREENHOUSE_GAS_COLUMNS]
    )
    return standardised
