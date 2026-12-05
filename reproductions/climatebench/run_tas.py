"""Reproduce the ClimateBench Gaussian process baseline for near-surface air temperature.

**Get the data.** The data is not in this repository. From the ClimateBench data
record on Zenodo (https://doi.org/10.5281/zenodo.7064308, licence CC BY 4.0),
download:

- ``train_val.tar.gz``: 839 129 430 bytes, MD5 ``9bf0ebd9662667cc1ed78fd3eb5cad4e``.
- ``test.tar.gz``: 74 442 376 bytes, MD5 ``a09a3ddc8c24e1d6d4b1ee4be5936510``.

Extract both archives and put all ``inputs_*.nc`` and ``outputs_*.nc`` files in
one directory, as the reference notebook does (one ``data_path``).

**Run.** From the root of the repository::

    uv run --with netcdf4 python -m reproductions.climatebench.run_tas \\
        --data-directory <directory>

``netcdf4`` lets xarray read the files; GPJax does not install it. The script
fits the model to the six training scenarios, predicts the test scenario
``ssp245`` and prints the three ClimateBench scores beside the published
scores. With ``--output-directory``, it also writes the predictive mean and
standard deviation as netCDF files.
"""

import argparse
from pathlib import Path

import gpjax as gpx
import jax
import jax.numpy as jnp

from reproductions.climatebench.data import (
    GREENHOUSE_GAS_COLUMNS,
    TEST_SCENARIO,
    TRAINING_SCENARIOS,
    Standardisation,
    member_mean,
    new_scenario_inputs,
    open_scenario,
    rows_with_all_inputs,
    standardise_greenhouse_gases,
    training_inputs,
    training_targets,
)
from reproductions.climatebench.metrics import (
    Scores,
    climatebench_scores,
    latitude_weighted_rmse,
)
from reproductions.climatebench.model import (
    REFERENCE_MAX_ITERS,
    climatebench_model,
    fit_climatebench_model,
    number_of_trainable_values,
    predict_observations,
)
import xarray as xr

VARIABLE = "tas"
"""Near-surface air temperature, in kelvin (a change from the pre-industrial control)."""

PUBLISHED_SCORES = Scores(spatial=0.109106, global_mean=0.0738238, total=0.478225)
"""The Gaussian process row of the leaderboard in the ClimateBench README, for ``tas``."""

REFERENCE_NEGATIVE_LOG_MARGINAL_LIKELIHOOD = 3591517.6131855585
"""The final objective of the reference fit, in nats (``fun`` in the notebook output)."""

REFERENCE_LAST_20_YEARS_RMSE = 0.23641647865245521
"""The reference's latitude-weighted RMSE of the 2081-2100 mean map, in kelvin."""

LAST_YEARS = 20
"""The number of final years in the reference's ``RMSE average last 20y``."""


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-directory",
        type=Path,
        required=True,
        help="The directory that holds the ClimateBench inputs_*.nc and outputs_*.nc files.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=REFERENCE_MAX_ITERS,
        help="The iteration limit of L-BFGS-B (default: the reference's 1000).",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
        help="If given, write the predictive mean and standard deviation here.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Scores:
    """Fit, predict and score the baseline. Returns the scores."""
    arguments = _arguments(argv)
    jax.config.update("jax_enable_x64", True)

    training = [
        open_scenario(arguments.data_directory, scenario)
        for scenario in TRAINING_SCENARIOS
    ]
    inputs, patterns = training_inputs(
        [scenario_inputs for scenario_inputs, _ in training]
    )
    targets = training_targets([outputs for _, outputs in training], VARIABLE)
    complete = rows_with_all_inputs(inputs)
    inputs, targets = inputs[complete], targets[complete]

    greenhouse_gases = Standardisation.of_columns(inputs[:, GREENHOUSE_GAS_COLUMNS])
    outputs = Standardisation.of_all_values(targets)
    data = gpx.Dataset(
        X=jnp.asarray(standardise_greenhouse_gases(inputs, greenhouse_gases)),
        y=jnp.asarray(outputs.apply(targets)),
    )
    print(
        f"Training data: {data.n} years, {data.X.shape[1]} inputs, "
        f"{data.y.shape[1]} grid cells."
    )

    model = climatebench_model()
    print(f"Trainable values: {number_of_trainable_values(model)} (reference: 18).")
    model, history = fit_climatebench_model(model, data, max_iters=arguments.max_iters)
    print(
        f"Negative log marginal likelihood: {float(history[-1]):.1f} nats "
        f"(reference: {REFERENCE_NEGATIVE_LOG_MARGINAL_LIKELIHOOD:.1f})."
    )

    test_inputs, test_outputs = open_scenario(arguments.data_directory, TEST_SCENARIO)
    new_inputs = new_scenario_inputs(test_inputs, patterns)
    complete = rows_with_all_inputs(new_inputs)
    truth = member_mean(test_outputs, VARIABLE).isel(time=complete)
    mean, standard_deviation = predict_observations(
        model,
        data,
        standardise_greenhouse_gases(new_inputs[complete], greenhouse_gases),
    )
    mean_field = outputs.invert(mean).reshape(truth.shape)
    standard_deviation_field = (
        standard_deviation * outputs.standard_deviation
    ).reshape(truth.shape)

    latitude = truth["lat"].values
    scores = climatebench_scores(
        truth.values, mean_field, latitude, truth["time"].values
    )
    last_years_rmse = latitude_weighted_rmse(
        truth.values[-LAST_YEARS:].mean(axis=0),
        mean_field[-LAST_YEARS:].mean(axis=0),
        latitude,
    )
    print(
        f"RMSE of the mean map of the last {LAST_YEARS} years: "
        f"{float(last_years_rmse):.4f} K (reference: {REFERENCE_LAST_20_YEARS_RMSE:.4f} K)."
    )
    print("ClimateBench scores for tas (lower is better):")
    for name in ("spatial", "global_mean", "total"):
        print(
            f"  {name:>12}: {getattr(scores, name):.4f} "
            f"(published: {getattr(PUBLISHED_SCORES, name):.4f})"
        )

    if arguments.output_directory is not None:
        arguments.output_directory.mkdir(parents=True, exist_ok=True)
        for label, field in (
            ("mean", mean_field),
            ("std", standard_deviation_field),
        ):
            xr.DataArray(field, dims=truth.dims, coords=truth.coords).to_netcdf(
                arguments.output_directory
                / f"gpjax-climatebench-gp-posterior-{label}-{VARIABLE}-{TEST_SCENARIO}.nc"
            )
    return scores


if __name__ == "__main__":
    main()
