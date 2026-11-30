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
"""Tests for the rows of ``X`` that hold supports."""

from gpjax.supports import (
    pack_supports,
    pad_supports,
    unpack_supports,
)
from jax import config
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture(params=[jnp.float32, jnp.float64], ids=["float32", "float64"])
def dtype(request):
    """Run the test in single precision and in double precision."""
    previous = config.jax_enable_x64
    config.update("jax_enable_x64", request.param == jnp.float64)
    try:
        yield request.param
    finally:
        config.update("jax_enable_x64", previous)


def test_unpack_reverses_pack(dtype):
    points = jnp.arange(24, dtype=dtype).reshape(2, 4, 3)
    weights = jnp.arange(8, dtype=dtype).reshape(2, 4) / 10

    x = pack_supports(points, weights)
    unpacked_points, unpacked_weights = unpack_supports(x, n_dims=3)

    assert x.shape == (2, 16)
    assert x.dtype == dtype
    np.testing.assert_array_equal(unpacked_points, points)
    np.testing.assert_array_equal(unpacked_weights, weights)


def test_pack_gives_each_point_the_same_weight_by_default(dtype):
    x = pack_supports(jnp.zeros((2, 4, 3), dtype=dtype))

    _, weights = unpack_supports(x, n_dims=3)

    assert weights.dtype == dtype
    np.testing.assert_array_equal(weights, np.full((2, 4), 0.25))


def test_a_row_of_n_dims_columns_is_one_point_with_weight_one(dtype):
    x = jnp.arange(6, dtype=dtype).reshape(2, 3)

    points, weights = unpack_supports(x, n_dims=3)

    assert weights.dtype == dtype
    np.testing.assert_array_equal(points, x[:, None, :])
    np.testing.assert_array_equal(weights, np.ones((2, 1)))


@pytest.mark.parametrize("width", [2, 5, 7])
def test_unpack_rejects_rows_that_hold_no_whole_support(width):
    with pytest.raises(ValueError, match=f"X has {width} columns"):
        unpack_supports(jnp.zeros((2, width)), n_dims=3)


def test_unpack_rejects_a_non_positive_n_dims():
    with pytest.raises(ValueError, match="n_dims must be positive"):
        unpack_supports(jnp.zeros((2, 4)), n_dims=0)


def test_pad_adds_points_of_zero_weight(dtype):
    points = jnp.arange(12, dtype=dtype).reshape(2, 2, 3)
    weights = jnp.array([[0.25, 0.75], [0.5, 0.5]], dtype=dtype)

    padded = pad_supports(pack_supports(points, weights), n_dims=3, num_points=4)
    padded_points, padded_weights = unpack_supports(padded, n_dims=3)

    assert padded.dtype == dtype
    np.testing.assert_array_equal(padded_points[:, :2], points)
    np.testing.assert_array_equal(padded_weights[:, :2], weights)
    np.testing.assert_array_equal(padded_weights[:, 2:], np.zeros((2, 2)))
    assert np.isfinite(np.asarray(padded_points)).all()


def test_pad_turns_points_into_supports(dtype):
    stations = jnp.arange(6, dtype=dtype).reshape(2, 3)

    padded = pad_supports(stations, n_dims=3, num_points=4)
    points, weights = unpack_supports(padded, n_dims=3)

    np.testing.assert_array_equal(points[:, 0], stations)
    np.testing.assert_array_equal(weights, [[1.0, 0.0, 0.0, 0.0]] * 2)


def test_pad_keeps_supports_that_have_num_points_points():
    x = pack_supports(jnp.ones((2, 4, 3)))

    np.testing.assert_array_equal(pad_supports(x, n_dims=3, num_points=4), x)


def test_pad_rejects_supports_with_more_points():
    x = pack_supports(jnp.ones((2, 4, 3)))

    with pytest.raises(ValueError, match=r"4 points.*num_points=2"):
        pad_supports(x, n_dims=3, num_points=2)
