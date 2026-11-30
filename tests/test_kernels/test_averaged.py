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
"""Tests for the kernel of a weighted sum of a Gaussian process over a support."""

try:
    from beartype.roar import BeartypeCallHintParamViolation
    from jaxtyping import TypeCheckError

    ValidationErrors = (TypeError, BeartypeCallHintParamViolation, TypeCheckError)
except ImportError:
    ValidationErrors = TypeError

import math

import gpjax as gpx
from gpjax.kernels import (
    RBF,
    Averaged,
    ICMKernel,
    Matern32,
)
from gpjax.parameters import CoregionalizationMatrix
from gpjax.supports import pack_supports
import jax
from jax import config
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

# With x64 off, a kernel parameter asks for float64 and JAX gives float32, and
# a Dataset warns that its arrays are not float64.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Explicitly requested dtype float64:UserWarning"),
    pytest.mark.filterwarnings("ignore:X is not of type float64:UserWarning"),
    pytest.mark.filterwarnings("ignore:y is not of type float64:UserWarning"),
]


@pytest.fixture(params=[jnp.float32, jnp.float64], ids=["float32", "float64"])
def dtype(request):
    """Run the test in single precision and in double precision."""
    previous = config.jax_enable_x64
    config.update("jax_enable_x64", request.param == jnp.float64)
    try:
        yield request.param
    finally:
        config.update("jax_enable_x64", previous)


def _tolerance(dtype) -> float:
    return 1e-4 if dtype == jnp.float32 else 1e-10


def _supports(key, num_supports: int, num_points: int, n_dims: int, dtype):
    """Random supports with positive weights that sum to one."""
    point_key, weight_key = jr.split(key)
    points = jr.normal(point_key, (num_supports, num_points, n_dims), dtype=dtype)
    weights = jr.uniform(
        weight_key, (num_supports, num_points), dtype=dtype, minval=0.1, maxval=1.0
    )
    return points, weights / weights.sum(axis=1, keepdims=True)


def _sum_over_point_pairs(base_kernel, x_points, x_weights, y_points, y_weights):
    """The covariance between supports, written as its definition."""
    num_x, points_x, n_dims = x_points.shape
    num_y, points_y, _ = y_points.shape
    blocks = base_kernel.cross_covariance(
        x_points.reshape(num_x * points_x, n_dims),
        y_points.reshape(num_y * points_y, n_dims),
    )
    return jnp.einsum(
        "na,namb,mb->nm",
        x_weights,
        blocks.reshape(num_x, points_x, num_y, points_y),
        y_weights,
    )


@pytest.mark.parametrize("base_kernel_type", [RBF, Matern32])
def test_cross_covariance_is_the_weighted_sum_over_point_pairs(base_kernel_type, dtype):
    x_points, x_weights = _supports(jr.key(0), 5, 3, 2, dtype)
    y_points, y_weights = _supports(jr.key(1), 4, 2, 2, dtype)
    base_kernel = base_kernel_type(lengthscale=0.8, variance=1.7)
    kernel = Averaged(base_kernel, n_dims=2)

    cross_covariance = kernel.cross_covariance(
        pack_supports(x_points, x_weights), pack_supports(y_points, y_weights)
    )

    expected = _sum_over_point_pairs(
        base_kernel, x_points, x_weights, y_points, y_weights
    )
    assert cross_covariance.shape == (5, 4)
    assert cross_covariance.dtype == dtype
    np.testing.assert_allclose(cross_covariance, expected, rtol=_tolerance(dtype))


def test_cross_covariance_between_points_and_supports(dtype):
    points = jr.normal(jr.key(0), (5, 2), dtype=dtype)
    y_points, y_weights = _supports(jr.key(1), 4, 3, 2, dtype)
    y = pack_supports(y_points, y_weights)
    base_kernel = Matern32(lengthscale=0.8)
    kernel = Averaged(base_kernel, n_dims=2)

    expected = _sum_over_point_pairs(
        base_kernel, points[:, None, :], jnp.ones((5, 1), dtype), y_points, y_weights
    )
    tolerance = _tolerance(dtype)
    np.testing.assert_allclose(
        kernel.cross_covariance(points, y), expected, rtol=tolerance
    )
    np.testing.assert_allclose(
        kernel.cross_covariance(y, points), expected.T, rtol=tolerance
    )


def test_points_reproduce_the_base_kernel(dtype):
    x = jr.normal(jr.key(0), (5, 2), dtype=dtype)
    y = jr.normal(jr.key(1), (4, 2), dtype=dtype)
    base_kernel = Matern32(lengthscale=0.8)
    kernel = Averaged(base_kernel, n_dims=2)
    tolerance = _tolerance(dtype)

    np.testing.assert_allclose(
        kernel.cross_covariance(x, y),
        base_kernel.cross_covariance(x, y),
        rtol=tolerance,
    )
    # A support of one point with weight one is that point.
    np.testing.assert_allclose(
        kernel.cross_covariance(
            pack_supports(x[:, None, :]), pack_supports(y[:, None, :])
        ),
        base_kernel.cross_covariance(x, y),
        rtol=tolerance,
    )
    np.testing.assert_allclose(
        kernel.gram(x).as_matrix(), base_kernel.gram(x).as_matrix(), rtol=tolerance
    )


def test_gram_is_symmetric_and_positive_semidefinite(dtype):
    points, weights = _supports(jr.key(0), 6, 4, 2, dtype)
    kernel = Averaged(RBF(), n_dims=2)

    gram = kernel.gram(pack_supports(points, weights))
    matrix = gram.as_matrix()

    assert lx.is_positive_semidefinite(gram)
    assert matrix.shape == (6, 6)
    np.testing.assert_allclose(matrix, matrix.T, atol=_tolerance(dtype))
    assert jnp.linalg.eigvalsh(matrix).min() > -_tolerance(dtype)


def test_diagonal_is_the_diagonal_of_the_gram(dtype):
    x = pack_supports(*_supports(jr.key(0), 6, 4, 2, dtype))
    kernel = Averaged(Matern32(), n_dims=2)

    np.testing.assert_allclose(
        lx.diagonal(kernel.diagonal(x)),
        jnp.diag(kernel.gram(x).as_matrix()),
        rtol=_tolerance(dtype),
    )


def test_call_is_one_entry_of_the_cross_covariance(dtype):
    x = pack_supports(*_supports(jr.key(0), 5, 3, 2, dtype))
    y = pack_supports(*_supports(jr.key(1), 4, 2, 2, dtype))
    kernel = Averaged(RBF(lengthscale=0.8), n_dims=2)

    np.testing.assert_allclose(
        kernel(x[1], y[2]),
        kernel.cross_covariance(x, y)[1, 2],
        rtol=_tolerance(dtype),
    )


def _mean_of_rbf_over_two_intervals(
    a: float, b: float, c: float, d: float, lengthscale: float
) -> float:
    r"""$\frac{1}{(b-a)(d-c)} \int_a^b \int_c^d e^{-(x-y)^2 / (2\ell^2)} dy\,dx$.

    With $G'' (u) = e^{-u^2 / (2\ell^2)}$, the double integral is
    $G(b-c) - G(a-c) - G(b-d) + G(a-d)$.
    """

    def second_antiderivative(u: float) -> float:
        return lengthscale**2 * math.exp(
            -(u**2) / (2.0 * lengthscale**2)
        ) + u * lengthscale * math.sqrt(math.pi / 2.0) * math.erf(
            u / (lengthscale * math.sqrt(2.0))
        )

    integral = (
        second_antiderivative(b - c)
        - second_antiderivative(a - c)
        - second_antiderivative(b - d)
        + second_antiderivative(a - d)
    )
    return integral / ((b - a) * (d - c))


def test_average_over_an_interval_matches_the_closed_form(dtype):
    lengthscale, variance = 0.7, 1.3
    intervals = [(0.0, 1.0), (0.5, 2.0)]
    nodes, node_weights = np.polynomial.legendre.leggauss(12)
    points = np.stack([(a + b) / 2.0 + (b - a) / 2.0 * nodes for a, b in intervals])
    weights = np.stack([node_weights / 2.0] * len(intervals))
    x = pack_supports(
        jnp.asarray(points[:, :, None], dtype=dtype), jnp.asarray(weights, dtype=dtype)
    )
    kernel = Averaged(RBF(lengthscale=lengthscale, variance=variance), n_dims=1)

    gram = kernel.gram(x).as_matrix()

    expected = [
        [
            variance * _mean_of_rbf_over_two_intervals(*first, *second, lengthscale)
            for second in intervals
        ]
        for first in intervals
    ]
    np.testing.assert_allclose(gram, expected, rtol=_tolerance(dtype))


def test_posterior_is_that_of_a_linear_observation_of_the_points(dtype):
    """Conditioning on supports is conditioning f on y = W f(points) + noise."""
    num_supports, num_points, n_dims = 6, 3, 2
    jitter, noise_stddev = 1e-6, 0.3
    points, weights = _supports(jr.key(0), num_supports, num_points, n_dims, dtype)
    y = jr.normal(jr.key(1), (num_supports, 1), dtype=dtype)
    test_points = jr.normal(jr.key(2), (4, n_dims), dtype=dtype)
    base_kernel = Matern32(lengthscale=0.9, variance=1.4)

    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Zero(),
        kernel=Averaged(base_kernel, n_dims=n_dims),
        jitter=jitter,
    )
    model = prior * gpx.likelihoods.Gaussian(obs_stddev=noise_stddev)
    posterior = model.condition(gpx.Dataset(X=pack_supports(points, weights), y=y))
    predictive = posterior(test_points)

    all_points = points.reshape(num_supports * num_points, n_dims)
    # Row n of the observation map holds the weights of support n.
    observation_map = (
        jnp.eye(num_supports, dtype=dtype)[:, :, None] * weights[None, :, :]
    ).reshape(num_supports, num_supports * num_points)
    gram = observation_map @ base_kernel.gram(all_points).as_matrix()
    gram = gram @ observation_map.T + (jitter + noise_stddev**2) * jnp.eye(
        num_supports, dtype=dtype
    )
    cross = base_kernel.cross_covariance(test_points, all_points) @ observation_map.T
    expected_mean = cross @ jnp.linalg.solve(gram, y[:, 0])
    expected_covariance = (
        base_kernel.gram(test_points).as_matrix()
        - cross @ jnp.linalg.solve(gram, cross.T)
        + jitter * jnp.eye(4, dtype=dtype)
    )

    tolerance = 1e-3 if dtype == jnp.float32 else 1e-8
    assert predictive.mean.dtype == dtype
    np.testing.assert_allclose(predictive.mean, expected_mean, atol=tolerance)
    np.testing.assert_allclose(
        predictive.covariance(), expected_covariance, atol=tolerance
    )


def test_marginal_likelihood_has_a_finite_gradient(dtype):
    points, weights = _supports(jr.key(0), 6, 3, 2, dtype)
    data = gpx.Dataset(
        X=pack_supports(points, weights), y=jr.normal(jr.key(1), (6, 1), dtype=dtype)
    )
    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Constant(),
        kernel=Averaged(Matern32(), n_dims=2),
    )
    model = prior * gpx.likelihoods.Gaussian(obs_stddev=0.3)

    value, gradient = jax.jit(jax.value_and_grad(gpx.objectives.conjugate_mll))(
        model, data
    )

    leaves = jax.tree_util.tree_leaves(gradient)
    assert jnp.isfinite(value)
    assert leaves
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in leaves)
    assert any(bool((leaf != 0.0).any()) for leaf in leaves)


def test_a_multi_output_base_kernel_is_rejected():
    coregionalization_matrix = CoregionalizationMatrix(
        num_outputs=2, rank=1, key=jr.key(0)
    )
    base_kernel = ICMKernel(
        base_kernel=RBF(), coregionalization_matrix=coregionalization_matrix
    )

    with pytest.raises(TypeError, match="multi-output"):
        Averaged(base_kernel, n_dims=1)


def test_a_base_kernel_that_is_not_a_kernel_is_rejected():
    # With the beartype import hook, the annotation fails before the kernel's
    # own check, so the message is not the kernel's.
    with pytest.raises(ValidationErrors):
        Averaged("rbf", n_dims=1)


@pytest.mark.parametrize("n_dims", [0, -1])
def test_n_dims_must_be_a_positive_integer(n_dims):
    with pytest.raises(ValueError, match="n_dims must be a positive integer"):
        Averaged(RBF(), n_dims=n_dims)


def test_rows_that_hold_no_whole_support_are_rejected():
    kernel = Averaged(RBF(), n_dims=3)

    with pytest.raises(ValueError, match="X has 5 columns"):
        kernel.gram(jnp.zeros((2, 5)))
