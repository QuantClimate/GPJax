"""Value equality for an object that a pytree holds as a static field."""


class _ValueEquality:
    r"""Compare two objects by their type and their attributes.

    A kernel holds its computation engine, and a likelihood holds its
    integrator, as a static pytree field. JAX compares static fields with `==`,
    and Python compares by identity when a class defines no `__eq__`. With the
    comparison of this class, two pytrees that are built with equal objects are
    equal pytrees: `jax.tree.map` and `jax.vmap` accept the pair, a jit-compiled
    function does not compile again for the second one, and a copy from `pickle`
    or `copy.deepcopy` has the pytree structure of its original.
    """

    def __eq__(self, other: object) -> bool:
        r"""Compare two objects by their type and their attributes.

        Args:
            other: The object to compare with.

        Returns:
            `True` if `other` has the same type and the same attributes. When
            the attributes cannot be compared, as with arrays, `True` only if
            `other` is this object.
        """
        if type(self) is not type(other):
            return False
        try:
            # `__getstate__` gives the attributes in `__dict__` and in `__slots__`.
            return bool(self.__getstate__() == other.__getstate__())
        except (TypeError, ValueError):
            return self is other

    def __hash__(self) -> int:
        r"""Hash an object by its type, in agreement with `__eq__`."""
        return hash(type(self))
