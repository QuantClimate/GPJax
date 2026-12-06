from gpjax._value_equality import _ValueEquality


class _HoldsScaleInASlot(_ValueEquality):
    __slots__ = ("scale",)

    def __init__(self, scale: float):
        self.scale = scale


def test_an_attribute_in_a_slot_is_compared():
    """`vars` does not see a slot, so two different objects were equal."""
    assert _HoldsScaleInASlot(1.0) == _HoldsScaleInASlot(1.0)
    assert _HoldsScaleInASlot(1.0) != _HoldsScaleInASlot(2.0)
