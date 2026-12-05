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
r"""Supports: observations that read the latent function at more than one point.

A point observation reads the latent function $f$ at one input. Many
measurements read it over a region instead: a grid cell of a climate model, the
footprint of a satellite, or a month of a daily process. Such an observation is
a weighted sum of $f$ at $Q$ points,

$$
y = \sum_{q=1}^{Q} w_q \, f(x_q) + \varepsilon .
$$

The points $x_q$ and the weights $w_q$ are the *support* of the observation.
For an average over a region, the points are quadrature points in the region
and the weights sum to one.

A :class:`~gpjax.dataset.Dataset` holds one support in each row of ``X``: the
$Q$ points, each of $D$ values, then the $Q$ weights. Thus a row has
$Q (D + 1)$ columns. :func:`pack_supports` builds these rows and
:func:`unpack_supports` reads them. A row of $D$ columns is a point, which is a
support of one point with weight one. Thus a model that was conditioned on
supports predicts at ordinary ``(N, D)`` inputs.

Give the rows to :class:`gpjax.kernels.Averaged` and
:class:`gpjax.mean_functions.Averaged`, which hold the covariance and the mean
of these weighted sums.
"""

import jax.numpy as jnp
from jaxtyping import Float

from gpjax.typing import Array


def pack_supports(
    points: Float[Array, "N Q D"],
    weights: Float[Array, "N Q"] | None = None,
) -> Float[Array, "N W"]:
    r"""Pack one support into each row of ``X``.

    Example:
        >>> import jax.numpy as jnp
        >>> from gpjax.supports import pack_supports
        >>> # Two supports, each of three points in two dimensions.
        >>> points = jnp.zeros((2, 3, 2))
        >>> pack_supports(points).shape
        (2, 9)

    Args:
        points: The $Q$ points of each of the $N$ supports, each of $D$ values.
        weights: The weight of each point. ``None`` gives each point the weight
            $1 / Q$, so each support is the mean of its points.

    Returns:
        The ``(N, Q (D + 1))`` rows: the points of a support in order, then its
        weights.
    """
    num_supports, num_points, n_dims = points.shape
    if weights is None:
        weights = jnp.full(
            (num_supports, num_points), 1.0 / num_points, dtype=points.dtype
        )
    return jnp.concatenate(
        [points.reshape(num_supports, num_points * n_dims), weights], axis=1
    )


def unpack_supports(
    x: Float[Array, "N W"], n_dims: int
) -> tuple[Float[Array, "N Q D"], Float[Array, "N Q"]]:
    r"""Read the points and the weights of the supports in the rows of ``x``.

    Example:
        >>> import jax.numpy as jnp
        >>> from gpjax.supports import pack_supports, unpack_supports
        >>> x = pack_supports(jnp.zeros((2, 3, 2)))
        >>> points, weights = unpack_supports(x, n_dims=2)
        >>> points.shape, weights.shape
        ((2, 3, 2), (2, 3))

    Args:
        x: Rows of $Q (D + 1)$ columns, as :func:`pack_supports` gives, or rows
            of $D$ columns, which are points.
        n_dims: The number of values of one point, $D$.

    Returns:
        The ``(N, Q, D)`` points and the ``(N, Q)`` weights. Rows that are
        points give $Q = 1$ and a weight of one.

    Raises:
        ValueError: If ``n_dims`` is not positive, or the number of columns of
            ``x`` is not $D$ or a multiple of $D + 1$.
    """
    if n_dims < 1:
        raise ValueError(f"n_dims must be positive, not {n_dims}")
    num_rows, width = x.shape
    if width == n_dims:
        return x[:, None, :], jnp.ones((num_rows, 1), dtype=x.dtype)
    num_points, remainder = divmod(width, n_dims + 1)
    if remainder:
        raise ValueError(
            f"X has {width} columns, but a point of {n_dims} values needs "
            f"{n_dims} columns, and a support of Q such points needs "
            f"Q * {n_dims + 1} columns (the points, then the weights)"
        )
    points = x[:, : num_points * n_dims].reshape(num_rows, num_points, n_dims)
    return points, x[:, num_points * n_dims :]


def pad_supports(
    x: Float[Array, "N W"], n_dims: int, num_points: int
) -> Float[Array, "N V"]:
    r"""Give every support ``num_points`` points, without a change to its value.

    The added points have a weight of zero. Use this to put points and supports
    of different sizes in one :class:`~gpjax.dataset.Dataset`, for example
    station observations together with grid-cell averages.

    Example:
        >>> import jax.numpy as jnp
        >>> from gpjax.supports import pad_supports
        >>> stations = jnp.zeros((5, 2))  # five points in two dimensions
        >>> pad_supports(stations, n_dims=2, num_points=9).shape
        (5, 27)

    Args:
        x: Rows that are points or supports, as for :func:`unpack_supports`.
        n_dims: The number of values of one point, $D$.
        num_points: The number of points of each support in the result.

    Returns:
        The ``(N, num_points (D + 1))`` rows.

    Raises:
        ValueError: If the supports in ``x`` have more than ``num_points``
            points, or ``x`` does not hold points or supports.
    """
    points, weights = unpack_supports(x, n_dims)
    num_missing = num_points - points.shape[1]
    if num_missing < 0:
        raise ValueError(
            f"the supports have {points.shape[1]} points, which is more than "
            f"num_points={num_points}"
        )
    padding = jnp.repeat(points[:, :1, :], num_missing, axis=1)
    no_weight = jnp.zeros((weights.shape[0], num_missing), dtype=weights.dtype)
    return pack_supports(
        jnp.concatenate([points, padding], axis=1),
        jnp.concatenate([weights, no_weight], axis=1),
    )


__all__ = ["pack_supports", "pad_supports", "unpack_supports"]
