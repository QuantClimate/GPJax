# Copyright 2022 The GPJax Contributors. All Rights Reserved.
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


import abc
import functools as ft
import typing as tp

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import (
    Float,
    Num,
)
import paramax
from paramax import AbstractUnwrappable

from gpjax.parameters import val
from gpjax.summary import _SummaryMixin
from gpjax.supports import unpack_supports
from gpjax.typing import (
    Array,
    ScalarFloat,
)


class AbstractMeanFunction(_SummaryMixin, eqx.Module):
    r"""Mean function that is used to parameterise the Gaussian process."""

    @abc.abstractmethod
    def __call__(self, x: Num[Array, "N D"]) -> Float[Array, "N O"]:
        r"""Evaluate the mean function at the given points. This method is required for all subclasses.

        Args:
            x (Float[Array, " D"]): The point at which to evaluate the mean function.

        Returns:
            Float[Array, "1]: The evaluated mean function.
        """
        raise NotImplementedError

    def __add__(
        self, other: tp.Union["AbstractMeanFunction", Float[Array, " O"]]
    ) -> "AbstractMeanFunction":
        r"""Add two mean functions.

        Args:
            other (AbstractMeanFunction): The other mean function to add.

        Returns:
            AbstractMeanFunction: The sum of the two mean functions.
        """
        if isinstance(other, AbstractMeanFunction):
            return SumMeanFunction([self, other])

        return SumMeanFunction([self, Constant(other)])

    def __radd__(
        self,
        other: tp.Union[
            "AbstractMeanFunction", Float[Array, " O"]
        ],  # TODO should this be ScalarFloat? or Num?
    ) -> "AbstractMeanFunction":
        r"""Add two mean functions.

        Args:
            other (AbstractMeanFunction): The other mean function to add.

        Returns:
            AbstractMeanFunction: The sum of the two mean functions.
        """
        return self.__add__(other)

    def __mul__(
        self,
        other: tp.Union[
            "AbstractMeanFunction", Float[Array, " O"]
        ],  # TODO should this be ScalarFloat? or Num?
    ) -> "AbstractMeanFunction":
        r"""Multiply two mean functions.

        Args:
            other (AbstractMeanFunction): The other mean function to multiply.

        Returns:
            AbstractMeanFunction: The product of the two mean functions.
        """
        if isinstance(other, AbstractMeanFunction):
            return ProductMeanFunction([self, other])

        return ProductMeanFunction([self, Constant(other)])

    def __rmul__(
        self,
        other: tp.Union[
            "AbstractMeanFunction", Float[Array, " O"]
        ],  # TODO should this be ScalarFloat? or Num?
    ) -> "AbstractMeanFunction":
        r"""Multiply two mean functions.

        Args:
            other (AbstractMeanFunction): The other mean function to multiply.

        Returns:
            AbstractMeanFunction: The product of the two mean functions.
        """
        return self.__mul__(other)


class Constant(AbstractMeanFunction):
    r"""Constant mean function.

    A constant mean function. This function returns a repeated scalar value for all
    inputs.  The scalar value itself can be treated as a model hyperparameter and
    learned during training but defaults to 1.0.
    """

    constant: tp.Any

    def __init__(
        self,
        constant: ScalarFloat | Float[Array, " O"] | AbstractUnwrappable = 0.0,
    ):
        if isinstance(constant, AbstractUnwrappable):
            self.constant = constant
        else:
            self.constant = jnp.array(constant)

    def __call__(self, x: Num[Array, "N D"]) -> Float[Array, "N O"]:
        r"""Evaluate the mean function at the given points.

        Args:
            x (Float[Array, " D"]): The point at which to evaluate the mean function.

        Returns:
            Float[Array, "1"]: The evaluated mean function.
        """
        return jnp.ones((x.shape[0], 1), dtype=x.dtype) * val(self.constant)


class Zero(Constant):
    r"""Zero mean function.

    The zero mean function. This function returns a zero scalar value for all
    inputs. Unlike the Constant mean function, the constant scalar zero is fixed, and
    cannot be treated as a model hyperparameter and learned during training.

    The constant is wrapped in `paramax.non_trainable` to enforce this: `fit` treats
    every array leaf as trainable, so a bare array would be optimised away from zero.
    """

    def __init__(self):
        super().__init__(constant=paramax.non_trainable(jnp.array(0.0)))


class Averaged(AbstractMeanFunction):
    r"""The mean of a weighted sum of a Gaussian process over a support.

    A support $A$ is a set of $Q$ points $x_q$ with weights $w_q$ (see
    :mod:`gpjax.supports`). If the latent function $f$ has the mean function
    $m$, then the weighted sum $g(A) = \sum_q w_q f(x_q)$ has the mean

    $$
    \bar{m}(A) = \sum_{q=1}^{Q} w_q \, m(x_q).
    $$

    Use it together with :class:`gpjax.kernels.Averaged`, when the mean
    function depends on the input or the weights of a support do not sum to
    one. A :class:`Constant` mean of an average is that constant, with or
    without this class.

    Each row of the input is a support, as
    :func:`~gpjax.supports.pack_supports` gives, or a point of ``n_dims``
    columns, for which $\bar{m} = m$.

    Example:
        >>> import jax.numpy as jnp
        >>> import gpjax as gpx
        >>> from gpjax.supports import pack_supports
        >>> x = pack_supports(jnp.linspace(0.0, 1.0, 12).reshape(4, 3, 1))
        >>> mean_function = gpx.mean_functions.Averaged(
        ...     gpx.mean_functions.Constant(2.0), n_dims=1
        ... )
        >>> mean_function(x).shape
        (4, 1)
    """

    base_mean_function: AbstractMeanFunction
    n_dims: int = eqx.field(static=True)

    def __init__(self, base_mean_function: AbstractMeanFunction, n_dims: int):
        r"""Initialise the averaged mean function.

        Args:
            base_mean_function: the mean function $m$ of the latent function,
                which acts on points of ``n_dims`` values.
            n_dims: the number of values of one point, $D$. It tells the mean
                function how many points a row holds.

        Raises:
            TypeError: If ``base_mean_function`` is not a mean function.
            ValueError: If ``n_dims`` is not a positive integer.
        """
        if not isinstance(base_mean_function, AbstractMeanFunction):
            raise TypeError(
                "base_mean_function must be a mean function, not "
                f"{type(base_mean_function).__name__}"
            )
        if not isinstance(n_dims, int) or n_dims < 1:
            raise ValueError(f"n_dims must be a positive integer, not {n_dims!r}")
        self.base_mean_function = base_mean_function
        self.n_dims = n_dims

    def __call__(self, x: Float[Array, "N W"]) -> Float[Array, "N O"]:
        r"""Evaluate the mean of the weighted sum over each support.

        Args:
            x: Rows that are supports, or points of ``n_dims`` columns.

        Returns:
            The weighted sum of the base mean function over each support.
        """
        points, weights = unpack_supports(x, self.n_dims)
        num_supports, num_points, _ = points.shape
        values = self.base_mean_function(
            points.reshape(num_supports * num_points, self.n_dims)
        )
        return jnp.einsum(
            "nq,nqo->no", weights, values.reshape(num_supports, num_points, -1)
        )


class CombinationMeanFunction(AbstractMeanFunction):
    r"""A base class for products or sums of AbstractMeanFunctions."""

    means: list
    operator: tp.Callable = eqx.field(static=True)

    def __init__(
        self,
        means: list[AbstractMeanFunction],
        operator: tp.Callable,
        **kwargs,
    ) -> None:
        # Add means to a list, flattening out instances of this class therein, as in GPFlow kernels.
        items_list: list[AbstractMeanFunction] = []

        for item in means:
            if not isinstance(item, AbstractMeanFunction):
                raise TypeError(
                    "can only combine AbstractMeanFunction instances"
                )  # pragma: no cover

            if isinstance(item, self.__class__):
                items_list.extend(item.means)
            else:
                items_list.append(item)

        self.means = items_list
        self.operator = operator

    def __call__(self, x: Num[Array, "N D"]) -> Float[Array, "N O"]:
        r"""Evaluate combination kernel on a pair of inputs.

        Args:
            x (Float[Array, " D"]): The point at which to evaluate the mean function.

        Returns:
            Float[Array, " Q"]: The evaluated mean function.
        """
        return self.operator(jnp.stack([m(x) for m in self.means]))


class SumMeanFunction(CombinationMeanFunction):
    """Sum of mean functions."""

    def __init__(self, means: list[AbstractMeanFunction]):
        super().__init__(means=means, operator=ft.partial(jnp.sum, axis=0))


class ProductMeanFunction(CombinationMeanFunction):
    """Product of mean functions."""

    def __init__(self, means: list[AbstractMeanFunction]):
        super().__init__(means=means, operator=ft.partial(jnp.prod, axis=0))


__all__ = [
    "AbstractMeanFunction",
    "Averaged",
    "CombinationMeanFunction",
    "Constant",
    "ProductMeanFunction",
    "SumMeanFunction",
    "Zero",
]
