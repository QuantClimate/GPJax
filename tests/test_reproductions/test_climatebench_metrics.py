"""Tests of the ClimateBench scores, on fields whose scores have a closed form."""

import numpy as np
import pytest
from reproductions.climatebench.metrics import (
    climatebench_scores,
    global_mean,
    latitude_weighted_rmse,
)

_LATITUDE = np.array([-60.0, -20.0, 0.0, 20.0, 60.0])
_NUMBER_OF_LONGITUDES = 4
_YEARS = np.arange(2015, 2101)


def _tolerance(dtype) -> dict[str, float]:
    if dtype == np.float32:
        return {"rtol": 1e-5, "atol": 1e-6}
    return {"rtol": 1e-12, "atol": 1e-12}


def _truth(dtype) -> np.ndarray:
    """A warming field: 1 K in 2015, rising by 0.02 K each year, warmer at the poles."""
    warming = 1.0 + 0.02 * (_YEARS - 2015)
    polar_amplification = 1.0 + np.abs(_LATITUDE) / 90.0
    field = warming[:, None, None] * polar_amplification[None, :, None]
    return np.broadcast_to(
        field, (_YEARS.size, _LATITUDE.size, _NUMBER_OF_LONGITUDES)
    ).astype(dtype)


def _evaluated(values: np.ndarray) -> np.ndarray:
    return values[(_YEARS >= 2080) & (_YEARS <= 2100)]


def _normaliser(truth: np.ndarray) -> float:
    return float(np.abs(global_mean(_evaluated(truth).mean(axis=0), _LATITUDE)))


def test_global_mean_weights_each_latitude_by_its_cosine():
    field = np.zeros((2, 3))
    field[0] = 6.0  # latitude 0, weight 1
    field[1] = 3.0  # latitude 60, weight 0.5
    np.testing.assert_allclose(
        global_mean(field, np.array([0.0, 60.0])), (6.0 + 0.5 * 3.0) / 1.5
    )


def test_latitude_weighted_rmse_of_an_error_at_one_latitude():
    truth = np.zeros((2, 3))
    prediction = np.zeros((2, 3))
    prediction[1] = 2.0  # latitude 60, weight 0.5
    np.testing.assert_allclose(
        latitude_weighted_rmse(truth, prediction, np.array([0.0, 60.0])),
        np.sqrt(0.5 * 4.0 / 1.5),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_perfect_prediction_scores_zero(dtype):
    truth = _truth(dtype)
    scores = climatebench_scores(truth, truth.copy(), _LATITUDE, _YEARS)
    assert (scores.spatial, scores.global_mean, scores.total) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_constant_offset_gives_equal_spatial_and_global_scores(dtype):
    truth = _truth(dtype)
    offset = 0.3

    scores = climatebench_scores(truth, truth + dtype(offset), _LATITUDE, _YEARS)

    expected = offset / _normaliser(truth)
    tolerance = _tolerance(dtype)
    np.testing.assert_allclose(scores.spatial, expected, **tolerance)
    np.testing.assert_allclose(scores.global_mean, expected, **tolerance)
    np.testing.assert_allclose(scores.total, 6.0 * expected, **tolerance)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_error_with_zero_time_mean_has_only_a_global_score(dtype):
    """An error that is the same in all cells and averages to zero over 2080-2100."""
    truth = _truth(dtype)
    error = np.where((_YEARS >= 2080) & (_YEARS <= 2100), 0.01 * (_YEARS - 2090), 5.0)
    prediction = truth + error[:, None, None].astype(dtype)

    scores = climatebench_scores(truth, prediction, _LATITUDE, _YEARS)

    expected_global = np.sqrt(np.mean(_evaluated(error) ** 2)) / _normaliser(truth)
    tolerance = _tolerance(dtype)
    np.testing.assert_allclose(scores.spatial, 0.0, atol=tolerance["atol"])
    np.testing.assert_allclose(scores.global_mean, expected_global, **tolerance)
    np.testing.assert_allclose(scores.total, 5.0 * expected_global, **tolerance)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_error_with_zero_global_mean_has_only_a_spatial_score(dtype):
    """An error that is the same in all years and averages to zero over the globe."""
    truth = _truth(dtype)
    weights = np.cos(np.deg2rad(_LATITUDE))
    pattern = np.zeros(_LATITUDE.size)
    pattern[2] = 0.4  # latitude 0
    pattern[4] = -0.4 * weights[2] / weights[4]  # latitude 60
    prediction = truth + pattern[None, :, None].astype(dtype)

    scores = climatebench_scores(truth, prediction, _LATITUDE, _YEARS)

    expected_spatial = np.sqrt(
        np.sum(weights * pattern**2) / np.sum(weights)
    ) / _normaliser(truth)
    tolerance = _tolerance(dtype)
    np.testing.assert_allclose(scores.spatial, expected_spatial, **tolerance)
    np.testing.assert_allclose(scores.global_mean, 0.0, atol=tolerance["atol"])
    np.testing.assert_allclose(scores.total, expected_spatial, **tolerance)


def test_years_before_2080_do_not_change_the_scores():
    truth = _truth(np.float64)
    prediction = truth + 0.1
    changed_early_years = prediction.copy()
    changed_early_years[_YEARS < 2080] += 100.0

    assert climatebench_scores(
        truth, prediction, _LATITUDE, _YEARS
    ) == climatebench_scores(truth, changed_early_years, _LATITUDE, _YEARS)


def test_scores_need_an_evaluation_year():
    truth = _truth(np.float64)[:10]
    with pytest.raises(ValueError, match="No row is in the years 2080 to 2100"):
        climatebench_scores(truth, truth, _LATITUDE, _YEARS[:10])
