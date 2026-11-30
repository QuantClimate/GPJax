"""Tests of the GPJax model of the ClimateBench reproduction, on synthetic data."""

import gpjax as gpx
import jax.numpy as jnp
import numpy as np
import pytest
from reproductions.climatebench.model import (
    BLACK_CARBON_COLUMNS,
    CH4_COLUMNS,
    CO2_COLUMNS,
    SULPHUR_DIOXIDE_COLUMNS,
    climatebench_kernel,
    climatebench_model,
    number_of_trainable_values,
    predict_observations,
)

_COLUMN_GROUPS = (
    CO2_COLUMNS,
    CH4_COLUMNS,
    BLACK_CARBON_COLUMNS,
    SULPHUR_DIOXIDE_COLUMNS,
)


def _inputs(number_of_years: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(number_of_years, 12))


def test_the_model_has_the_eighteen_trainable_values_of_the_reference():
    """GPflow's optimiser result for the reference has 18 values: 1 constant,
    4 kernel variances, 1 + 1 + 5 + 5 lengthscales and 1 noise variance."""
    assert number_of_trainable_values(climatebench_model()) == 18


def test_the_kernel_is_one_matern32_for_each_input_group():
    kernel = climatebench_kernel()

    assert isinstance(kernel, gpx.kernels.SumKernel)
    assert [list(part.active_dims) for part in kernel.kernels] == [
        list(group) for group in _COLUMN_GROUPS
    ]
    assert all(isinstance(part, gpx.kernels.Matern32) for part in kernel.kernels)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_kernel_is_the_sum_of_matern32_kernels_on_the_input_groups(dtype):
    inputs = jnp.asarray(_inputs(7, seed=0), dtype=dtype)

    gram = climatebench_kernel().gram(inputs).as_matrix()

    expected = sum(
        gpx.kernels.Matern32(
            lengthscale=jnp.ones(len(group), dtype=dtype),
            variance=jnp.array(1.0, dtype=dtype),
        )
        .gram(inputs[:, group])
        .as_matrix()
        for group in _COLUMN_GROUPS
    )
    tolerance = {"rtol": 1e-5} if dtype == np.float32 else {"rtol": 1e-12}
    np.testing.assert_allclose(gram, expected, **tolerance)


def test_predictions_for_many_grid_cells_equal_one_model_for_each_cell():
    """One fit to all cells gives each cell the prediction of its own model."""
    inputs = _inputs(15, seed=1)
    generator = np.random.default_rng(2)
    targets = np.column_stack(
        [np.sin(inputs[:, 0] + shift) for shift in (0.0, 0.5, 1.0, 1.5)]
    ) + 0.1 * generator.normal(size=(15, 4))
    data = gpx.Dataset(X=jnp.asarray(inputs), y=jnp.asarray(targets))
    model = climatebench_model()
    new_inputs = _inputs(5, seed=3)

    mean, standard_deviation = predict_observations(model, data, new_inputs)

    assert mean.shape == (5, 4)
    assert standard_deviation.shape == (5, 4)
    for cell in range(4):
        single_cell = gpx.Dataset(X=data.X, y=data.y[:, [cell]])
        observed = model.likelihood.predict(
            model.condition(single_cell)(jnp.asarray(new_inputs), covariance="diagonal")
        )
        np.testing.assert_allclose(mean[:, cell], observed.mean, rtol=1e-10)
        np.testing.assert_allclose(
            standard_deviation[:, cell], np.sqrt(observed.variance), rtol=1e-10
        )
