# Copyright 2026 The GPJax Contributors. All Rights Reserved.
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

from collections.abc import Sequence

from jax import core
import jax.numpy as jnp
import jax.scipy as jsp
from jax.typing import ArrayLike
from jaxtyping import Float
from numpyro.distributions.distribution import Distribution

from gpjax.distributions import GaussianDistribution
from gpjax.typing import Array, ScalarFloat

ArrayInput = ArrayLike | Sequence[float]


def _prepare_gaussian_y(
    dist: GaussianDistribution, y: ArrayInput
) -> Float[Array, " N"]:
    """Return targets with the same vector shape as a Gaussian mean."""
    mean = dist.mean
    y = jnp.asarray(y)
    if mean.ndim != 1:
        raise ValueError(
            "`dist.mean` must have shape (N,); "
            f"received an array with shape {mean.shape}."
        )

    if y.shape == mean.shape:
        return y
    if y.shape == (*mean.shape, 1):
        return jnp.squeeze(y, axis=-1)
    raise ValueError(
        "`y` must have shape (N,) or (N, 1), matching `dist.mean`; "
        f"received `dist.mean` shape {mean.shape} and `y` shape {y.shape}."
    )


def _gaussian_scale(dist: GaussianDistribution) -> Float[Array, " N"]:
    """Return non-negative marginal standard deviations."""
    variance = dist.variance
    positive_variance = variance > 0.0
    safe_variance = jnp.where(positive_variance, variance, 1.0)
    sigma = jnp.where(positive_variance, jnp.sqrt(safe_variance), 0.0)
    return jnp.where(jnp.isnan(variance), variance, sigma)


def _gaussian_crps(dist: GaussianDistribution, y: ArrayInput) -> Float[Array, " N"]:
    """Compute the closed-form Gaussian CRPS."""
    targets = _prepare_gaussian_y(dist, y)
    residual = targets - dist.mean
    sigma = _gaussian_scale(dist)
    zero_sigma = sigma == 0.0
    safe_sigma = jnp.where(zero_sigma, 1.0, sigma)
    z = residual / safe_sigma
    value = residual * (2.0 * jsp.special.ndtr(z) - 1.0) + sigma * (
        2.0 * jnp.exp(-0.5 * jnp.square(z)) / jnp.sqrt(2.0 * jnp.pi)
        - 1.0 / jnp.sqrt(jnp.pi)
    )
    return jnp.where(zero_sigma, jnp.abs(residual), value)


def _sample_crps(
    samples: Float[Array, "..."],
    y: Float[Array, "..."],
    sample_axis: int,
    fair: bool,
) -> Float[Array, "..."]:
    """Compute the sorted ensemble CRPS."""
    if samples.ndim == 0:
        raise ValueError("`samples` must have at least one dimension.")
    if not -samples.ndim <= sample_axis < samples.ndim:
        raise ValueError(
            f"`sample_axis` must be in [-{samples.ndim}, {samples.ndim}); "
            f"received {sample_axis}."
        )

    samples = jnp.moveaxis(samples, sample_axis, 0)
    ensemble_size = samples.shape[0]
    if ensemble_size == 0:
        raise ValueError("`samples` must contain at least one sample.")
    if fair and ensemble_size < 2:
        raise ValueError("Fair CRPS needs at least two samples.")

    target_shape = samples.shape[1:]
    if y.shape == target_shape:
        targets = y
    elif len(target_shape) == 1 and y.shape == (*target_shape, 1):
        targets = jnp.squeeze(y, axis=-1)
    else:
        raise ValueError(
            "`y` must match the non-sample dimensions of `samples`; "
            f"received sample value shape {target_shape} and `y` shape {y.shape}."
        )

    first_term = jnp.sum(jnp.abs(samples - targets) / ensemble_size, axis=0)
    sorted_samples = jnp.sort(samples, axis=0)
    ranks = jnp.arange(ensemble_size, dtype=samples.dtype)
    coefficients = 2.0 * ranks - ensemble_size + 1.0
    coefficients = coefficients.reshape((ensemble_size,) + (1,) * len(target_shape))
    denominator = ensemble_size * (ensemble_size - 1) if fair else ensemble_size**2
    pair_term = jnp.sum((coefficients / denominator) * sorted_samples, axis=0)
    return first_term - pair_term


def crps(
    dist_or_samples: Distribution | ArrayInput,
    y: ArrayInput,
    sample_axis: int = 0,
    fair: bool = False,
) -> Float[Array, "..."]:
    r"""Compute the continuous ranked probability score (CRPS).

    A :class:`~gpjax.distributions.GaussianDistribution` uses the closed-form
    score for its marginal means and variances. An array uses the sorted
    ensemble formula, which has :math:`O(M \log M)` time complexity. The
    function selects the form with an ``isinstance`` check.

    Args:
        dist_or_samples: A Gaussian distribution or an array of samples. For a
            distribution, ``y`` can have shape ``(N,)`` or ``(N, 1)``. For an
            array, ``y`` must match all dimensions except ``sample_axis``.
        y: Observed values.
        sample_axis: The sample dimension for an array. The default is ``0``.
            This argument has no effect for a distribution.
        fair: If ``True``, use the unbiased ensemble estimate of the pair
            term. The fair estimate needs at least two samples. This argument
            has no effect for a distribution.

    Returns:
        Float[Array, "..."]: One CRPS value for each observed value.

    Notes:
        The function works with :func:`jax.jit` and :func:`jax.vmap` when
        ``sample_axis`` and ``fair`` are static. A zero marginal variance gives
        the absolute error of the point mass.
    """
    if isinstance(dist_or_samples, GaussianDistribution):
        return _gaussian_crps(dist_or_samples, y)
    if isinstance(dist_or_samples, Distribution):
        raise TypeError("crps supports a GaussianDistribution or an array of samples")
    return _sample_crps(jnp.asarray(dist_or_samples), jnp.asarray(y), sample_axis, fair)


def pit(dist: GaussianDistribution, y: ArrayInput) -> Float[Array, " N"]:
    r"""Compute the probability integral transform for Gaussian marginals.

    Args:
        dist: A Gaussian distribution with a mean of shape ``(N,)``.
        y: Observed values with shape ``(N,)`` or ``(N, 1)``.

    Returns:
        Float[Array, " N"]: The marginal cumulative probabilities at ``y``.

    Notes:
        The function works with :func:`jax.jit` and :func:`jax.vmap`. For a
        zero marginal variance, it returns 0 below the mean, 0.5 at the mean,
        and 1 above the mean.
    """
    targets = _prepare_gaussian_y(dist, y)
    residual = targets - dist.mean
    sigma = _gaussian_scale(dist)
    zero_sigma = sigma == 0.0
    z = residual / jnp.where(zero_sigma, 1.0, sigma)
    point_mass_pit = jnp.where(residual < 0.0, 0.0, jnp.where(residual > 0.0, 1.0, 0.5))
    point_mass_pit = jnp.where(jnp.isnan(residual), residual, point_mass_pit)
    return jnp.where(zero_sigma, point_mass_pit, jsp.special.ndtr(z))


def interval_coverage(
    dist: GaussianDistribution,
    y: ArrayInput,
    level: ScalarFloat = 0.95,
) -> ScalarFloat:
    r"""Compute coverage of a central Gaussian prediction interval.

    Args:
        dist: A Gaussian distribution with a mean of shape ``(N,)``.
        y: Observed values with shape ``(N,)`` or ``(N, 1)``.
        level: Central interval probability. A concrete scalar must be greater
            than 0 and less than 1. A traced JAX scalar is not checked. This
            keeps the function compatible with JAX transformations.

    Returns:
        ScalarFloat: The fraction of observations inside the interval,
        including its bounds. The result is NaN if any target is NaN.

    Raises:
        ValueError: If a concrete ``level`` is not between 0 and 1.

    Notes:
        The function works with :func:`jax.jit` and :func:`jax.vmap`.
    """
    if not isinstance(level, core.Tracer):
        concrete_level = float(level)
        if not 0.0 < concrete_level < 1.0:
            raise ValueError(f"`level` must be between 0 and 1; received {level}.")

    targets = _prepare_gaussian_y(dist, y)
    sigma = _gaussian_scale(dist)
    quantile = jsp.special.ndtri((1.0 + level) / 2.0)
    lower = dist.mean - quantile * sigma
    upper = dist.mean + quantile * sigma
    covered = (targets >= lower) & (targets <= upper)
    valid = ~(jnp.isnan(targets) | jnp.isnan(sigma))
    return jnp.mean(jnp.where(valid, covered, jnp.nan))


__all__ = ["crps", "interval_coverage", "pit"]
