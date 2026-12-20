"""Tests for the central frozen constants dataclass in ``gpjax._constants``."""

from dataclasses import (
    FrozenInstanceError,
    fields,
)
import math

import pytest

from gpjax._constants import Constant as C


def test_constant_is_frozen() -> None:
    with pytest.raises(FrozenInstanceError, match="cannot assign to field"):
        C.SECONDS_PER_DAY = 1.0  # type: ignore[misc]


def test_all_numeric_constants_are_finite() -> None:
    all_fields = fields(C)
    assert len(all_fields) > 0
    for field in all_fields:
        value = getattr(C, field.name)
        assert isinstance(value, (int, float))
        assert math.isfinite(value), f"{field.name} is not finite: {value}"


def test_key_constant_values() -> None:
    assert C.SECONDS_PER_DAY == 86_400.0
    assert C.GEV_SHAPE_LOWER == -0.5
    assert C.GEV_SHAPE_UPPER == 0.5
    assert math.isclose(C.EULER_GAMMA, 0.5772156649015329)
