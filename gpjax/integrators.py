import abc
import typing as tp

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float
import numpy as np

from gpjax.parameters import val
from gpjax.typing import (
    Array,
    KeyArray,
)

if tp.TYPE_CHECKING:
    from gpjax.likelihoods import (
        AbstractLikelihood,
        Gaussian,
    )

L = tp.TypeVar("L", bound="AbstractLikelihood")
GL = tp.TypeVar("GL", bound="Gaussian")


class AbstractIntegrator:
    r"""Base class for integrators."""

    @abc.abstractmethod
    def integrate(
        self,
        fun: tp.Callable,
        y: Float[Array, "N Q"],
        mean: Float[Array, "N L"],
        variance: Float[Array, "N L"],
        likelihood: L | None,
    ) -> Float[Array, " N"]:
        r"""Integrate a function with respect to a Gaussian distribution.

        Typically, the function will be the likelihood function and the mean
        and variance will be the parameters of the variational distribution.

        Args:
            fun (Callable): The function to be integrated.
            y (Float[Array, 'N Q']): The observed response variable.
            mean (Float[Array, 'N L']): The mean of the variational distribution.
            variance (Float[Array, 'N L']): The variance of the variational
                distribution.
            likelihood (AbstractLikelihood): The likelihood function.
        """
        raise NotImplementedError("self.integrate not implemented")

    def __call__(
        self,
        fun: tp.Callable,
        y: Float[Array, "N Q"],
        mean: Float[Array, "N L"],
        variance: Float[Array, "N L"],
        likelihood: L | None,
        key: KeyArray | None = None,
    ) -> Float[Array, " N"]:
        r"""Integrate a function with respect to a Gaussian distribution.

        Typically, the function will be the likelihood function and the mean
        and variance will be the parameters of the variational distribution.

        Args:
            fun (Callable): The function to be integrated.
            y (Float[Array, 'N Q']): The observed response variable.
            mean (Float[Array, 'N L']): The mean of the variational distribution.
            variance (Float[Array, 'N L']): The variance of the variational
                distribution.
            likelihood (AbstractLikelihood): The likelihood function.
            key (KeyArray | None): The random key. Only integrators that draw
                samples, such as :class:`MonteCarloIntegrator`, use it; a
                deterministic integrator ignores it.
        """
        del key
        return self.integrate(fun, y, mean, variance, likelihood)

    def __eq__(self, other: object) -> bool:
        r"""Compare two integrators by their type and their settings.

        A likelihood keeps its integrator as a static pytree field, and JAX
        compares static fields with `==`. With this comparison, two likelihoods
        that are built with equal integrators are equal pytrees: `jax.vmap` can
        stack them, and a jit-compiled function does not compile again for the
        second one.

        Args:
            other: The object to compare with.

        Returns:
            `True` if `other` has the same type and the same attributes.
        """
        if type(self) is not type(other):
            return False
        try:
            return bool(vars(self) == vars(other))
        except (TypeError, ValueError):
            return self is other

    def __hash__(self) -> int:
        r"""Hash an integrator by its type, in agreement with `__eq__`."""
        return hash(type(self))


class GHQuadratureIntegrator(AbstractIntegrator):
    r"""Compute an integral using Gauss-Hermite quadrature.

    Gauss-Hermite quadrature is a method for approximating integrals through a
    weighted sum of function evaluations at specific points
    $$
    \int F(t)\exp(-t^2)\mathrm{d}t \approx \sum_{j=1}^J w_j F(t_j)
    $$
    where $t_j$ and $w_j$ are the roots and weights of the $J$-th order Hermite
    polynomial $H_J(t)$ that we can look up in table
    [link](https://keisan.casio.com/exec/system/1281195844).
    """

    def __init__(self, num_points: int = 20):
        r"""Initialize the integrator.

        Args:
            num_points (int, optional): The number of points to use in the
                quadrature. Defaults to 20.
        """
        self.num_points = num_points

    def integrate(
        self,
        fun: tp.Callable,
        y: Float[Array, "N Q"],
        mean: Float[Array, "N L"],
        variance: Float[Array, "N L"],
        likelihood: L | None,
    ) -> Float[Array, " N"]:
        r"""Compute a quadrature integral.

        Args:
            fun: the likelihood to be integrated.
            y: the observed response variable.
            mean: the mean of the variational distribution.
            variance: the variance of the variational distribution.
            likelihood: the likelihood function.

        Returns:
            The expected log likelihood as an array of shape (N,).
        """
        if mean.shape[1] > 1:
            raise ValueError(
                "GHQuadratureIntegrator supports one latent function only, but "
                f"the mean has {mean.shape[1]} columns. Use MonteCarloIntegrator."
            )
        gh_points, gh_weights = np.polynomial.hermite.hermgauss(self.num_points)
        sd = jnp.sqrt(variance)
        X = mean + jnp.sqrt(2.0) * sd * gh_points
        W = gh_weights / jnp.sqrt(jnp.pi)
        expectation = jnp.sum(fun(X, y) * W, axis=1)
        return expectation


class MonteCarloIntegrator(AbstractIntegrator):
    r"""Compute an integral by Monte Carlo sampling.

    For independent Gaussians $f_{nl} \sim \mathcal{N}(m_{nl}, s_{nl})$ over
    $L$ latent functions, the expectation is estimated from $S$ samples,

    $$
    \mathbb{E}_{q(f_n)}\left[F(f_n)\right] \approx \frac{1}{S}
        \sum_{s=1}^{S} F\left(m_n + \sqrt{s_n} \odot \epsilon_{ns}\right),
    \qquad \epsilon_{ns} \sim \mathcal{N}(0, I_L).
    $$

    Use it when the likelihood has more than one latent function, for which
    Gauss-Hermite quadrature needs $J^L$ points. The caller supplies the random
    key, through ``elbo(q, data, key=key)``. All standard-normal draws for one
    evaluation come from one call with that key, of shape $(N, S, L)$, so the
    draws are independent across data points, samples and latent functions.
    The same key gives the same estimate.
    """

    def __init__(self, num_samples: int = 100):
        r"""Initialise the integrator.

        Args:
            num_samples (int, optional): The number of samples $S$ for each
                data point. Defaults to 100.
        """
        self.num_samples = num_samples

    def __call__(
        self,
        fun: tp.Callable,
        y: Float[Array, "N Q"],
        mean: Float[Array, "N L"],
        variance: Float[Array, "N L"],
        likelihood: L | None,
        key: KeyArray | None = None,
    ) -> Float[Array, " N"]:
        r"""Estimate the integral from samples drawn with ``key``.

        See :meth:`AbstractIntegrator.__call__`. Unlike the deterministic
        integrators, this integrator passes ``key`` on to :meth:`integrate`.
        """
        return self.integrate(fun, y, mean, variance, likelihood, key=key)

    def integrate(
        self,
        fun: tp.Callable,
        y: Float[Array, "N Q"],
        mean: Float[Array, "N L"],
        variance: Float[Array, "N L"],
        likelihood: L | None,
        key: KeyArray | None = None,
    ) -> Float[Array, " N"]:
        r"""Compute a Monte Carlo integral.

        Args:
            fun: The function to integrate, called as ``fun(samples, y)`` with
                ``samples`` of shape ``(N, S)`` for one latent function or
                ``(N, S, L)`` for more than one.
            y: The observed response variable.
            mean: The mean of the variational distribution.
            variance: The variance of the variational distribution.
            likelihood: The likelihood function.
            key: The random key for the standard-normal draws.

        Returns:
            The expected log likelihood as an array of shape (N,).

        Raises:
            ValueError: If ``key`` is ``None``.
        """
        if key is None:
            raise ValueError(
                "MonteCarloIntegrator needs a random key: pass `key=` to `elbo`."
            )
        num_points, num_latent_functions = mean.shape
        noise = jr.normal(
            key, (num_points, self.num_samples, num_latent_functions), dtype=mean.dtype
        )
        samples = mean[:, None, :] + jnp.sqrt(variance)[:, None, :] * noise
        if num_latent_functions == 1:
            samples = samples[..., 0]
        return jnp.mean(fun(samples, y), axis=1)


class AnalyticalGaussianIntegrator(AbstractIntegrator):
    r"""Compute the analytical integral of a Gaussian likelihood.

    When the likelihood function is Gaussian, the integral can be computed in closed
    form. For a Gaussian likelihood $p(y|f) = \mathcal{N}(y|f, \sigma^2)$ and a
    variational distribution $q(f) = \mathcal{N}(f|m, s)$, the expected
    log-likelihood is given by
    $$
    \mathbb{E}_{q(f)}[\log p(y|f)] = -\frac{1}{2}\left(\log(2\pi\sigma^2) + \frac{1}{\sigma^2}((y-m)^2 + s)\right)
    $$
    """

    def integrate(
        self,
        fun: tp.Callable,
        y: Float[Array, "N Q"],
        mean: Float[Array, "N L"],
        variance: Float[Array, "N L"],
        likelihood: GL,
    ) -> Float[Array, " N"]:
        r"""Compute a Gaussian integral.

        Args:
            fun (Callable): The Gaussian likelihood to be integrated.
            y (Float[Array, 'N Q']): The observed response variable.
            mean (Float[Array, 'N L']): The mean of the variational distribution.
            variance (Float[Array, 'N L']): The variance of the variational
                distribution.
            likelihood (Gaussian): The Gaussian likelihood function.

        Returns:
            Float[Array, 'N']: The expected log likelihood.

        Raises:
            ValueError: If ``obs_stddev`` has more than one value and not one
                value for each column of ``y``.
        """
        obs_stddev = val(likelihood.obs_stddev).squeeze()
        if obs_stddev.size > 1 and obs_stddev.size != y.shape[1]:
            raise ValueError(
                "AnalyticalGaussianIntegrator needs one obs_stddev, or one for each "
                f"column of y ({y.shape[1]}); got {obs_stddev.size} values. Only "
                "the exact posterior supports one noise value for each data row."
            )
        sq_error = jnp.square(y - mean)
        log2pi = jnp.log(2.0 * jnp.pi)
        expectation = jnp.sum(
            log2pi + jnp.log(obs_stddev**2) + (sq_error + variance) / obs_stddev**2,
            axis=1,
        )
        return -0.5 * expectation


__all__ = [
    "AbstractIntegrator",
    "AnalyticalGaussianIntegrator",
    "GHQuadratureIntegrator",
    "MonteCarloIntegrator",
]
