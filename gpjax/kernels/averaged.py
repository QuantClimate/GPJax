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

import jax
import jax.numpy as jnp
from jaxtyping import Float

from gpjax.kernels.base import AbstractKernel
from gpjax.kernels.computations.base import AbstractKernelComputation
from gpjax.kernels.multioutput.base import MultiOutputKernel
from gpjax.supports import unpack_supports
from gpjax.typing import (
    Array,
    ScalarFloat,
)


class AveragedKernelComputation(AbstractKernelComputation):
    r"""Covariance matrices between supports, one pair of points at a time.

    The covariance between two supports is a sum over each pair of their
    points. This engine adds the pairs in sequence, so the memory it uses is
    that of one ``(N, M)`` matrix of the base kernel, for any number of points
    in a support. In reverse-mode differentiation JAX keeps one such matrix for
    each pair.
    """

    def cross_covariance(
        self, kernel, x: Float[Array, "N Wx"], y: Float[Array, "M Wy"]
    ) -> Float[Array, "N M"]:
        r"""Compute the covariance between the supports of ``x`` and of ``y``.

        ``x`` and ``y`` can have different numbers of columns: one can hold
        points and the other supports, or their supports can have different
        numbers of points.

        Args:
            kernel: the :class:`Averaged` kernel.
            x: the first input matrix, of points or of supports.
            y: the second input matrix, of points or of supports.

        Returns:
            The computed cross-covariance of shape `(N, M)`.
        """
        return self._cross_covariance(kernel, x, y)

    def _cross_covariance(
        self, kernel, x: Float[Array, "N Wx"], y: Float[Array, "M Wy"]
    ) -> Float[Array, "N M"]:
        x_points, x_weights = unpack_supports(x, kernel.n_dims)
        y_points, y_weights = unpack_supports(y, kernel.n_dims)
        base_kernel = kernel.base_kernel

        def weighted_block(pair):
            block = base_kernel.cross_covariance(
                x_points[:, pair[0]], y_points[:, pair[1]]
            )
            return x_weights[:, pair[0], None] * block * y_weights[None, :, pair[1]]

        def add_block(total, pair):
            return total + weighted_block(pair), None

        # Each row is one pair: the index of a point of `x` and of a point of `y`.
        pairs = jnp.indices((x_weights.shape[1], y_weights.shape[1])).reshape(2, -1).T
        first_block = weighted_block(pairs[0])
        if pairs.shape[0] == 1:
            return first_block
        total, _ = jax.lax.scan(add_block, first_block, pairs[1:])
        return total


class Averaged(AbstractKernel):
    r"""The kernel of a weighted sum of a Gaussian process over a support.

    Use this kernel when an observation is not the value of the latent function
    $f$ at a point, but an average of $f$ over a region: a grid cell, the
    footprint of a satellite, or an interval of time. A support $A$ is a set of
    $Q$ points $x_q$ with weights $w_q$ (see :mod:`gpjax.supports`), and the
    process that the observations read is $g(A) = \sum_q w_q f(x_q)$. If $f$
    has the kernel $k$, then $g$ has the kernel

    $$
    \bar{k}(A, A') = \sum_{q=1}^{Q} \sum_{q'=1}^{Q'} w_q \, w'_{q'} \,
    k(x_q, x'_{q'}).
    $$

    For an average over a region, the points are quadrature points in the
    region and the weights sum to one. Then $\bar{k}$ approximates the average
    of $k$ over the two regions,
    $\frac{1}{\lvert A \rvert \lvert A' \rvert} \int_A \int_{A'} k(x, x') \, dx' \, dx$.

    Each row of an input matrix is a support, as
    :func:`~gpjax.supports.pack_supports` gives, or a point of ``n_dims``
    columns. A point is a support of one point with weight one, for which
    $\bar{k} = k$. Thus one model is conditioned on averages and predicts $f$
    at points: the cross-covariance between a point and a support is the
    covariance between $f$ at the point and the average.

    The cost of a covariance matrix is $Q Q'$ times that of the base kernel.

    Example:
        >>> import jax.numpy as jnp
        >>> import gpjax as gpx
        >>> from gpjax.supports import pack_supports
        >>> # Four observations, each the mean of f at three points on a line.
        >>> points = jnp.linspace(0.0, 1.0, 12).reshape(4, 3, 1)
        >>> x = pack_supports(points)
        >>> kernel = gpx.kernels.Averaged(gpx.kernels.RBF(), n_dims=1)
        >>> kernel.gram(x).as_matrix().shape
        (4, 4)
        >>> # The covariance between f at two points and the four means.
        >>> kernel.cross_covariance(jnp.array([[0.2], [0.7]]), x).shape
        (2, 4)

    Wrap the complete kernel of the latent function. The average of a sum of
    kernels is the sum of their averages, but the average of a product is not
    the product of the averages.
    """

    base_kernel: AbstractKernel

    def __init__(self, base_kernel: AbstractKernel, n_dims: int):
        r"""Initialise the averaged kernel.

        Args:
            base_kernel: the kernel $k$ of the latent function, which acts on
                points of ``n_dims`` values.
            n_dims: the number of values of one point, $D$. It tells the kernel
                how many points a row holds.

        Raises:
            TypeError: If ``base_kernel`` is not a kernel, or is a multi-output
                kernel.
            ValueError: If ``n_dims`` is not a positive integer.
        """
        if not isinstance(base_kernel, AbstractKernel):
            raise TypeError(
                f"base_kernel must be a kernel, not {type(base_kernel).__name__}"
            )
        if isinstance(base_kernel, MultiOutputKernel):
            raise TypeError(
                "Averaged does not support a multi-output base kernel, because "
                "it needs the covariance between two points"
            )
        if not isinstance(n_dims, int) or n_dims < 1:
            raise ValueError(f"n_dims must be a positive integer, not {n_dims!r}")

        # Set child fields BEFORE super().__init__() (equinox freezes after super).
        self.base_kernel = base_kernel
        super().__init__(n_dims=n_dims, compute_engine=AveragedKernelComputation())

    def __call__(self, x: Float[Array, " Wx"], y: Float[Array, " Wy"]) -> ScalarFloat:
        r"""Evaluate the kernel on a pair of supports.

        Args:
            x: the left hand support, or point.
            y: the right hand support, or point.

        Returns:
            The covariance between the two weighted sums.
        """
        x_points, x_weights = unpack_supports(x[None, :], self.n_dims)
        y_points, y_weights = unpack_supports(y[None, :], self.n_dims)
        block = self.base_kernel.cross_covariance(x_points[0], y_points[0])
        return x_weights[0] @ block @ y_weights[0]

    def cross_covariance(
        self, x: Float[Array, "N Wx"], y: Float[Array, "M Wy"]
    ) -> Float[Array, "N M"]:
        r"""Compute the cross-covariance matrix of the kernel.

        ``x`` and ``y`` can have different numbers of columns: one can hold
        points and the other supports.

        Args:
            x: the first input matrix, of points or of supports.
            y: the second input matrix, of points or of supports.

        Returns:
            The cross-covariance matrix of the kernel of shape `(N, M)`.
        """
        return self.compute_engine.cross_covariance(self, x, y)


__all__ = ["Averaged", "AveragedKernelComputation"]
