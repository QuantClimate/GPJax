r"""The scores of ClimateBench: normalised root mean square errors (NRMSE).

The definitions follow the code that computes the published scores, in
``analysis_notebooks/paper_figures.ipynb`` of
https://github.com/duncanwp/ClimateBench (the cells that build ``NRMSE`` and
``R2E``). Let :math:`y_t` be the field of NorESM2 in year :math:`t`, averaged
over the ensemble members, and :math:`\hat y_t` the prediction. Let
:math:`\langle \cdot \rangle` be the mean over all grid cells, weighted by the
cosine of the latitude, and :math:`\bar{\cdot}` the mean over the evaluation
years 2080 to 2100. Then

.. math::

    \text{Spatial} &= \sqrt{\langle (\bar y - \bar{\hat y})^2 \rangle}
        \,/\, |\langle \bar y \rangle|, \\
    \text{Global} &= \sqrt{\overline{(\langle y_t \rangle
        - \langle \hat y_t \rangle)^2}} \,/\, |\langle \bar y \rangle|, \\
    \text{Total} &= \text{Spatial} + 5 \cdot \text{Global}.

All three are fractions of the global mean of the true field; lower is better.
The Spatial score measures the error of the 21-year mean map. The Global score
measures the error of the annual global mean.
"""

from dataclasses import dataclass

import numpy as np

FIRST_EVALUATION_YEAR = 2080
"""The first year of the evaluation (``time=slice(2080, None)`` in the reference)."""

LAST_EVALUATION_YEAR = 2100
"""The last year of the evaluation; the test scenario ends in 2100."""

GLOBAL_SCORE_WEIGHT = 5.0
"""The weight of the Global score in the Total score."""


def latitude_weights(latitude: np.ndarray, number_of_longitudes: int) -> np.ndarray:
    """The weight of each grid cell: the cosine of its latitude.

    Args:
        latitude: Shape ``(L,)``, in degrees.
        number_of_longitudes: The number of longitudes ``M`` of the grid.

    Returns:
        Shape ``(L, M)``.
    """
    weights = np.cos(np.deg2rad(np.asarray(latitude, dtype=np.float64)))
    return np.broadcast_to(weights[:, None], (weights.shape[0], number_of_longitudes))


def global_mean(field: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """The mean of a field over the grid, weighted by the cosine of the latitude.

    Args:
        field: Shape ``(..., L, M)``.
        latitude: Shape ``(L,)``, in degrees.

    Returns:
        Shape ``(...)``.
    """
    weights = latitude_weights(latitude, field.shape[-1])
    return np.sum(field * weights, axis=(-2, -1)) / np.sum(weights)


def latitude_weighted_rmse(
    truth: np.ndarray, prediction: np.ndarray, latitude: np.ndarray
) -> np.ndarray:
    """The root mean square error over the grid, weighted by the cosine of the latitude.

    This is ``get_rmse`` in ``baseline_models/utils.py``. Its unit is the unit
    of the field.

    Args:
        truth: Shape ``(..., L, M)``.
        prediction: The shape of ``truth``.
        latitude: Shape ``(L,)``, in degrees.

    Returns:
        Shape ``(...)``.
    """
    return np.sqrt(global_mean((truth - prediction) ** 2, latitude))


@dataclass(frozen=True)
class Scores:
    """The three ClimateBench scores of one variable. Lower is better.

    Attributes:
        spatial: The error of the mean map of the evaluation years.
        global_mean: The error of the annual global mean.
        total: ``spatial + 5 * global_mean``.
    """

    spatial: float
    global_mean: float
    total: float


def climatebench_scores(
    truth: np.ndarray,
    prediction: np.ndarray,
    latitude: np.ndarray,
    years: np.ndarray,
) -> Scores:
    """The Spatial, Global and Total scores over the evaluation years.

    Args:
        truth: Shape ``(T, L, M)``: the field of the test scenario, averaged
            over the ensemble members.
        prediction: The shape of ``truth``.
        latitude: Shape ``(L,)``, in degrees.
        years: Shape ``(T,)``: the year of each row.

    Returns:
        The scores, as fractions of the absolute global mean of the true mean
        field of the evaluation years.
    """
    years = np.asarray(years)
    evaluated = (years >= FIRST_EVALUATION_YEAR) & (years <= LAST_EVALUATION_YEAR)
    if not evaluated.any():
        raise ValueError(
            f"No row is in the years {FIRST_EVALUATION_YEAR} to {LAST_EVALUATION_YEAR}."
        )
    truth = np.asarray(truth, dtype=np.float64)[evaluated]
    prediction = np.asarray(prediction, dtype=np.float64)[evaluated]

    true_mean_field = truth.mean(axis=0)
    normaliser = np.abs(global_mean(true_mean_field, latitude))
    spatial = float(
        latitude_weighted_rmse(true_mean_field, prediction.mean(axis=0), latitude)
        / normaliser
    )
    annual_error = global_mean(truth, latitude) - global_mean(prediction, latitude)
    global_score = float(np.sqrt(np.mean(annual_error**2)) / normaliser)
    return Scores(
        spatial=spatial,
        global_mean=global_score,
        total=spatial + GLOBAL_SCORE_WEIGHT * global_score,
    )
