# Copyright 2026 The GPJax Contributors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
r"""Site-parameterised Markovian variational family for state-space GPs.

Approximates the posterior of a temporal GP with an arbitrary likelihood by
combining a Markovian prior SDE with diagonal Gaussian sites at each timestamp:

.. math::

    q(\tilde{\mathbf{f}}) \propto p(\tilde{\mathbf{f}})
        \prod_{n=1}^{N} \exp\!\left(
            \lambda_{1,n}\tilde{f}_n - \tfrac{1}{2}\lambda_{2,n}\tilde{f}_n^2
        \right),
    \qquad \tilde{f}_n = f(t_n) - m(t_n), \quad \lambda_{2,n} \ge 0.

Active sites ($\lambda_{2,n} > 0$) correspond to pseudo-Gaussian observations
$\tilde{y}_n = \lambda_{1,n} / \lambda_{2,n}$ with observation standard
deviation $\tilde{\sigma}_n = \lambda_{2,n}^{-1/2}$. Running the square-root
Kalman filter and RTS smoother on these sites yields exact marginal moments,
the exact prior KL divergence, and smoothed or filtered predictions in
$\mathcal{O}(N d^3)$ time.
"""

from __future__ import annotations

import typing as tp
from typing import Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jaxtyping import Bool, Float, Num
import lineax as lx
import paramax

from gpjax.conditioning import Posterior, _stack_predictives
from gpjax.dataset import Dataset
from gpjax.distributions import GaussianDistribution
from gpjax.gps import JointModel
from gpjax.linalg.utils import add_jitter
from gpjax.natural_gradients import (
    _expected_log_likelihood_derivatives,
    _reject_frozen_coordinates,
    natural_gradient_step,
    variational_coordinates,
)
from gpjax.objectives import Objective
from gpjax.parameters import Real, val
from gpjax.state_space.conditioning import _dense_not_implemented
from gpjax.state_space.inference import _sqrt_filter_forward, rts_smoother
from gpjax.state_space.kernels import to_sde
from gpjax.state_space.prediction import (
    _dense_smoothed_test_covariance,
    _merge_grids,
)
from gpjax.typing import Array, ScalarFloat
from gpjax.variational_families import AbstractVariationalFamily

L = tp.TypeVar("L")


def _sites_to_pseudo_observations(
    dual_vector_1d: Float[Array, " N"],
    dual_precision_1d: Float[Array, " N"],
) -> tuple[Float[Array, " N"], Float[Array, " N"], Array, Float[Array, " N"]]:
    r"""Convert 1-D natural sites $(\lambda_1, \lambda_2)$ to pseudo-observations.

    Uses the double-``where`` idiom so inactive sites ($\lambda_{2,n} \le 0$)
    never divide by zero in forward or reverse-mode autodiff.

    Returns:
        tuple: ``(tilde_y, tilde_sigma, active_mask, log_C)`` where ``log_C``
            is the per-site normalising constant $\log C_n =
            \tfrac{1}{2}\log(2\pi / \lambda_{2,n}) +
            \tfrac{1}{2}\lambda_{1,n}^2 / \lambda_{2,n}$ for active sites and
            zero for inactive sites.
    """
    dtype = jnp.result_type(dual_vector_1d.dtype, dual_precision_1d.dtype)
    lam1 = dual_vector_1d.astype(dtype)
    lam2 = dual_precision_1d.astype(dtype)
    active = lam2 > jnp.asarray(0.0, dtype=dtype)
    safe_lam2 = jnp.where(active, lam2, jnp.ones_like(lam2))
    tilde_sigma = jnp.where(
        active,
        jax.lax.rsqrt(safe_lam2),
        jnp.full_like(lam2, jnp.inf),
    )
    tilde_y = jnp.where(active, lam1 / safe_lam2, jnp.zeros_like(lam1))
    two_pi = jnp.asarray(2.0 * jnp.pi, dtype=dtype)
    log_c = jnp.where(
        active,
        0.5 * jnp.log(two_pi / safe_lam2) + 0.5 * (lam1**2) / safe_lam2,
        jnp.zeros_like(lam1),
    )
    return tilde_y, tilde_sigma, active, log_c


def _smooth_single_channel(
    sde: tp.Any,
    time_steps: Float[Array, " N"],
    dual_vector_1d: Float[Array, " N"],
    dual_precision_1d: Float[Array, " N"],
) -> tuple[Float[Array, " N"], Float[Array, " N"], ScalarFloat]:
    r"""Run the square-root filter and RTS smoother on one latent channel.

    Returns:
        tuple: ``(centred_means, raw_variances, kl)`` where ``centred_means``
            is $\mathbb{E}_q[\tilde{f}_n]$, ``raw_variances`` is
            $\operatorname{Var}_q(\tilde{f}_n)$ without trailing jitter, and
            ``kl`` is the exact $\operatorname{KL}[q(\tilde{\mathbf{f}})
            \mid\mid p(\tilde{\mathbf{f}})]$.
    """
    tilde_y, tilde_sigma, active, log_c = _sites_to_pseudo_observations(
        dual_vector_1d, dual_precision_1d
    )
    forward_outputs, kalman_mll = _sqrt_filter_forward(
        sde, tilde_y, time_steps, active, tilde_sigma
    )
    smoothed_means, smoothed_Ls = rts_smoother(sde, forward_outputs, time_steps)

    H = sde.observation_matrix
    centred_means = jnp.einsum("ij,nj->ni", H, smoothed_means).squeeze(-1)
    raw_variances = jax.vmap(lambda root: (H @ (root @ root.T) @ H.T).squeeze())(
        smoothed_Ls
    )

    log_z_q = kalman_mll + jnp.sum(log_c)
    lam1 = dual_vector_1d.astype(centred_means.dtype)
    lam2 = dual_precision_1d.astype(centred_means.dtype)
    expected_log_sites = jnp.sum(
        lam1 * centred_means - 0.5 * lam2 * (raw_variances + centred_means**2)
    )
    kl = expected_log_sites - log_z_q
    return centred_means, raw_variances, kl


def _predict_channel_smoothed(
    sde: tp.Any,
    site_times: Float[Array, " N"],
    test_times: Float[Array, " M"],
    dual_vector_1d: Float[Array, " N"],
    dual_precision_1d: Float[Array, " N"],
    mean_at_test: Float[Array, " M"],
    jitter: float,
    covariance: Literal["dense", "diagonal"],
) -> GaussianDistribution:
    """Compute smoothed predictive distribution for one latent channel."""
    n_sites = site_times.shape[0]
    n_test = test_times.shape[0]
    tilde_y, tilde_sigma, active, _ = _sites_to_pseudo_observations(
        dual_vector_1d, dual_precision_1d
    )
    (
        sorted_times,
        sorted_targets,
        sorted_is_observed,
        sorted_is_test,
        merge_perm,
    ) = _merge_grids(site_times, test_times, tilde_y, active)
    all_sigmas = jnp.concatenate(
        [tilde_sigma, jnp.ones(n_test, dtype=tilde_sigma.dtype)]
    )
    sorted_sigmas = all_sigmas[merge_perm]
    sorted_time_steps = jnp.concatenate(
        [jnp.zeros(1, dtype=sorted_times.dtype), jnp.diff(sorted_times)]
    )

    forward_outputs, _ = _sqrt_filter_forward(
        sde, sorted_targets, sorted_time_steps, sorted_is_observed, sorted_sigmas
    )
    if covariance == "dense":
        smoothed_means, smoothed_Ls, smoother_gains = rts_smoother(
            sde, forward_outputs, sorted_time_steps, return_gains=True
        )
    else:
        smoothed_means, smoothed_Ls = rts_smoother(
            sde, forward_outputs, sorted_time_steps
        )

    inv_perm = jnp.argsort(merge_perm)
    test_positions = inv_perm[n_sites:]
    H = sde.observation_matrix
    test_centred_means = jnp.einsum(
        "ij,mj->mi", H, smoothed_means[test_positions]
    ).squeeze(-1)
    predicted_means = test_centred_means + mean_at_test

    if covariance == "dense":
        test_cov = _dense_smoothed_test_covariance(
            smoother_gains, sorted_is_test, smoothed_Ls, test_positions, H
        )
        scale = lx.MatrixLinearOperator(add_jitter(test_cov, jitter))
    else:
        test_vars = jax.vmap(lambda root: (H @ (root @ root.T) @ H.T).squeeze())(
            smoothed_Ls[test_positions]
        )
        scale = lx.DiagonalLinearOperator(test_vars + jitter)

    return GaussianDistribution(loc=predicted_means, scale=scale)


def _predict_channel_filtered(
    sde: tp.Any,
    site_times: Float[Array, " N"],
    test_times: Float[Array, " M"],
    dual_vector_1d: Float[Array, " N"],
    dual_precision_1d: Float[Array, " N"],
    mean_at_test: Float[Array, " M"],
    jitter: float,
) -> GaussianDistribution:
    """Compute causal (filtered) predictive distribution for one latent channel."""
    n_sites = site_times.shape[0]
    n_test = test_times.shape[0]
    tilde_y, tilde_sigma, active, _ = _sites_to_pseudo_observations(
        dual_vector_1d, dual_precision_1d
    )
    (
        sorted_times,
        sorted_targets,
        sorted_is_observed,
        _sorted_is_test,
        merge_perm,
    ) = _merge_grids(site_times, test_times, tilde_y, active)
    all_sigmas = jnp.concatenate(
        [tilde_sigma, jnp.ones(n_test, dtype=tilde_sigma.dtype)]
    )
    sorted_sigmas = all_sigmas[merge_perm]
    sorted_time_steps = jnp.concatenate(
        [jnp.zeros(1, dtype=sorted_times.dtype), jnp.diff(sorted_times)]
    )

    (means_updated, Ls_updated, _means_predicted), _ = _sqrt_filter_forward(
        sde, sorted_targets, sorted_time_steps, sorted_is_observed, sorted_sigmas
    )

    inv_perm = jnp.argsort(merge_perm)
    test_positions = inv_perm[n_sites:]
    H = sde.observation_matrix
    test_centred_means = jnp.einsum(
        "ij,mj->mi", H, means_updated[test_positions]
    ).squeeze(-1)
    test_vars = jax.vmap(lambda root: (H @ (root @ root.T) @ H.T).squeeze())(
        Ls_updated[test_positions]
    )
    return GaussianDistribution(
        loc=test_centred_means + mean_at_test,
        scale=lx.DiagonalLinearOperator(test_vars + jitter),
    )


class MarkovVariationalPosterior(Posterior):
    r"""Conditioned posterior process of a :class:`MarkovVariationalGaussian`.

    Calling this object runs the square-root Kalman filter and RTS smoother on
    the merged site-plus-test grid in $\mathcal{O}((N + M) d^3)$ time.
    """

    family: MarkovVariationalGaussian

    def __init__(self, family: MarkovVariationalGaussian):
        self.family = family

    def __call__(
        self,
        test_inputs: Num[Array, "M 1"],
        *,
        covariance: Literal["dense", "diagonal"] = "diagonal",
    ) -> GaussianDistribution:
        """Evaluate the smoothed variational posterior at ``test_inputs``."""
        prior = self.family.model.prior
        sde = to_sde(prior.kernel)
        site_times = val(self.family.inducing_inputs).squeeze(-1)
        test_times = jnp.asarray(test_inputs).squeeze(-1)
        mean_at_test = prior.mean_function(test_inputs).squeeze(-1)
        lam1 = val(self.family.dual_vector)
        lam2 = val(self.family.dual_precision)

        num_latents = lam1.shape[1]
        predictives = [
            _predict_channel_smoothed(
                sde,
                site_times,
                test_times,
                lam1[:, idx],
                lam2[:, idx],
                mean_at_test,
                prior.jitter,
                covariance,
            )
            for idx in range(num_latents)
        ]
        return _stack_predictives(predictives, covariance=covariance)

    def filtered(
        self,
        test_inputs: Num[Array, "M 1"],
        *,
        covariance: Literal["dense", "diagonal"] = "diagonal",
    ) -> GaussianDistribution:
        """Evaluate the causal (filtered) variational posterior at ``test_inputs``."""
        if covariance != "diagonal":
            raise _dense_not_implemented("filtered")
        prior = self.family.model.prior
        sde = to_sde(prior.kernel)
        site_times = val(self.family.inducing_inputs).squeeze(-1)
        test_times = jnp.asarray(test_inputs).squeeze(-1)
        mean_at_test = prior.mean_function(test_inputs).squeeze(-1)
        lam1 = val(self.family.dual_vector)
        lam2 = val(self.family.dual_precision)

        num_latents = lam1.shape[1]
        predictives = [
            _predict_channel_filtered(
                sde,
                site_times,
                test_times,
                lam1[:, idx],
                lam2[:, idx],
                mean_at_test,
                prior.jitter,
            )
            for idx in range(num_latents)
        ]
        return _stack_predictives(predictives, covariance="diagonal")


def _init_site_parameter(
    site: Float[Array, "N L"] | paramax.AbstractUnwrappable | None,
    expected_shape: tuple[int, int],
    dtype: jnp.dtype,
    name: str,
) -> tp.Any:
    """Validate and wrap one dual site parameter."""
    if site is None:
        return Real(jnp.zeros(expected_shape, dtype=dtype))
    arr = jnp.asarray(val(site))
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}.")
    if isinstance(site, paramax.AbstractUnwrappable):
        return site
    return Real(arr)


class MarkovVariationalGaussian(AbstractVariationalFamily[L]):
    r"""Site-parameterised Markovian variational family for state-space GPs.

    Stores diagonal Gaussian sites $(\boldsymbol{\lambda}_1,
    \boldsymbol{\lambda}_2)$ at sorted temporal locations ``inducing_inputs``:

    .. math::

        q(\tilde{\mathbf{f}}) \propto p_{\theta}(\tilde{\mathbf{f}})
            \prod_{n=1}^{N} \exp\!\left(
                \lambda_{1,n}\tilde{f}_n - \tfrac{1}{2}\lambda_{2,n}\tilde{f}_n^2
            \right),

    where $\tilde{\mathbf{f}} = \mathbf{f} - m(\mathbf{t})$. Both
    ``dual_vector`` and ``dual_precision`` default to zero so that
    $q(\mathbf{f}) = p(\mathbf{f})$ and the prior KL vanishes at
    initialisation.

    ``inducing_inputs`` is frozen with :func:`paramax.non_trainable` so
    gradient-based optimisers never move timestamps out of monotonic order.

    Example:
        >>> import jax.numpy as jnp
        >>> import gpjax as gpx
        >>> from gpjax.state_space import MarkovVariationalGaussian
        >>>
        >>> times = jnp.linspace(0.0, 2.0, 6).reshape(-1, 1)
        >>> prior = gpx.gps.Prior(
        ...     mean_function=gpx.mean_functions.Zero(),
        ...     kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        ... )
        >>> model = prior * gpx.likelihoods.Bernoulli()
        >>> q = MarkovVariationalGaussian(model=model, inducing_inputs=times)
        >>> bool(abs(q.prior_kl()) < 1e-10)
        True
    """

    _convex_site_update: tp.ClassVar[bool] = True

    inducing_inputs: tp.Any
    dual_vector: tp.Any
    dual_precision: tp.Any
    observation_mask: Bool[Array, " N"] | None
    num_inducing: int = eqx.field(static=True)

    def __init__(
        self,
        model: JointModel,
        inducing_inputs: Float[Array, "N 1"] | paramax.AbstractUnwrappable,
        dual_vector: Float[Array, "N L"] | paramax.AbstractUnwrappable | None = None,
        dual_precision: Float[Array, "N L"] | paramax.AbstractUnwrappable | None = None,
        observation_mask: Bool[Array, " N"] | None = None,
    ):
        super().__init__(model=model)
        # Validate eagerly that the kernel admits an SDE representation.
        to_sde(model.prior.kernel)

        inducing_arr = jnp.asarray(val(inducing_inputs))
        if inducing_arr.ndim != 2 or inducing_arr.shape[1] != 1:
            raise ValueError(
                "MarkovVariationalGaussian requires 1-D temporal inducing_inputs "
                f"of shape (N, 1), got shape {inducing_arr.shape}."
            )
        num_inducing = int(inducing_arr.shape[0])
        if num_inducing < 1:
            raise ValueError("inducing_inputs must contain at least one timestamp.")
        if not isinstance(inducing_arr, jax.core.Tracer):
            diffs = jnp.diff(inducing_arr.squeeze(-1))
            if bool(jnp.any(diffs < 0.0)):
                raise ValueError(
                    "inducing_inputs must be sorted in non-decreasing time order."
                )

        num_latents = int(model.likelihood.num_latent_functions)
        expected_shape = (num_inducing, num_latents)

        self.dual_vector = _init_site_parameter(
            dual_vector, expected_shape, inducing_arr.dtype, "dual_vector"
        )
        self.dual_precision = _init_site_parameter(
            dual_precision, expected_shape, inducing_arr.dtype, "dual_precision"
        )
        if isinstance(inducing_inputs, paramax.AbstractUnwrappable):
            self.inducing_inputs = paramax.non_trainable(inducing_inputs)
        else:
            self.inducing_inputs = paramax.non_trainable(Real(inducing_arr))

        if observation_mask is not None:
            mask_arr = jnp.asarray(observation_mask, dtype=bool)
            if mask_arr.shape != (num_inducing,):
                raise ValueError(
                    f"observation_mask must have shape ({num_inducing},), "
                    f"got {mask_arr.shape}."
                )
            self.observation_mask = mask_arr
        else:
            self.observation_mask = None

        self.num_inducing = num_inducing

    def site_marginals(
        self,
    ) -> tuple[Float[Array, "N L"], Float[Array, "N L"], ScalarFloat]:
        r"""Compute marginal moments at ``inducing_inputs`` and exact prior KL.

        Runs one square-root Kalman filter and RTS smoother pass per latent
        channel.

        Returns:
            tuple: ``(means, variances, kl)`` where ``means`` and ``variances``
                each have shape ``(N, L)`` (with ``prior.jitter`` added to
                ``variances`` for predictive consistency) and ``kl`` is the
                exact scalar $\operatorname{KL}[q(\mathbf{f}) \mid\mid
                p(\mathbf{f})]$.
        """
        prior = self.model.prior
        sde = to_sde(prior.kernel)
        inducing = val(self.inducing_inputs)
        times = inducing.squeeze(-1)
        time_steps = jnp.concatenate([jnp.zeros(1, dtype=times.dtype), jnp.diff(times)])
        prior_mean = prior.mean_function(inducing).squeeze(-1)

        lam1 = val(self.dual_vector)
        lam2 = val(self.dual_precision)
        num_latents = lam1.shape[1]

        means_list = []
        vars_list = []
        total_kl = jnp.asarray(0.0, dtype=times.dtype)
        for idx in range(num_latents):
            centred_mean, raw_var, channel_kl = _smooth_single_channel(
                sde, time_steps, lam1[:, idx], lam2[:, idx]
            )
            means_list.append(prior_mean + centred_mean)
            vars_list.append(raw_var + prior.jitter)
            total_kl = total_kl + channel_kl

        means = jnp.stack(means_list, axis=-1)
        variances = jnp.stack(vars_list, axis=-1)
        return means, variances, total_kl

    def prior_kl(self) -> ScalarFloat:
        r"""Compute the exact KL divergence $\operatorname{KL}[q \mid\mid p]$."""
        _, _, kl = self.site_marginals()
        return kl

    def condition(
        self, train_data: Dataset | None = None
    ) -> MarkovVariationalPosterior:
        r"""Return the conditioned posterior process for this variational family.

        ``train_data`` is accepted for interface uniformity and ignored because
        the approximate posterior is carried internally in the dual sites.
        """
        del train_data
        return MarkovVariationalPosterior(self)

    def predict(
        self,
        test_inputs: Num[Array, "M 1"],
        train_data: Dataset | None = None,
        *,
        covariance: Literal["dense", "diagonal"] = "diagonal",
    ) -> GaussianDistribution:
        """Evaluate the smoothed variational posterior at ``test_inputs``."""
        return self.condition(train_data)(test_inputs, covariance=covariance)


@variational_coordinates.register(MarkovVariationalGaussian)
def _markov_variational_coordinates(
    variational_family: MarkovVariationalGaussian,
) -> tp.Callable[[MarkovVariationalGaussian], tuple[tp.Any, ...]]:
    """Select the dual site parameters ``(dual_vector, dual_precision)``."""
    del variational_family
    return lambda tree: (tree.dual_vector, tree.dual_precision)


@natural_gradient_step.register(MarkovVariationalGaussian)
def _markov_variational_gaussian_step(
    variational: MarkovVariationalGaussian,
    hyper: MarkovVariationalGaussian,
    data: Dataset,
    objective: Objective,
    natgrad_lr: ScalarFloat | int,
    *,
    map_jitter: ScalarFloat | int = 0.0,
    backoff: ScalarFloat | int = 0.5,
    max_backoff: int = 5,
    beta_floor: ScalarFloat | int = 1e-8,
) -> tuple[MarkovVariationalGaussian, ScalarFloat]:
    r"""Conjugate variational inference (CVI) natural-gradient site update.

    Updates the diagonal Gaussian sites at each timestamp by the convex
    combination

    .. math::

        \lambda_{1,n} &\leftarrow (1 - \rho)\lambda_{1,n}
            + \rho\left(\alpha_n + \beta_n(m_n - \mu_n)\right), \\
        \lambda_{2,n} &\leftarrow (1 - \rho)\lambda_{2,n} + \rho\,\beta_n,

    where $\alpha_n = \partial_{m_n}\mathbb{E}_q[\log p(y_n \mid f_n)]$ and
    $\beta_n = -2\partial_{v_n}\mathbb{E}_q[\log p(y_n \mid f_n)]$, clipped
    below at ``beta_floor`` so $\lambda_{2,n}$ remains non-negative.

    For a conjugate Gaussian likelihood on full data, $\rho = 1$ reaches the
    exact state-space posterior in one step. Masked observations (when
    ``observation_mask`` is set) receive zero site targets.
    """
    del map_jitter, backoff, max_backoff
    _reject_frozen_coordinates(variational)

    family = eqx.combine(variational, hyper)
    if data.n != family.num_inducing:
        raise ValueError(
            f"MarkovVariationalGaussian natural-gradient step requires full-batch "
            f"data aligned with inducing_inputs ({family.num_inducing}), got "
            f"data.n={data.n}."
        )

    loss_value = objective(family, data)

    means, variances, _ = family.site_marginals()
    mean_1d = means.squeeze(-1)
    var_1d = variances.squeeze(-1)

    alpha, beta = _expected_log_likelihood_derivatives(
        family.model.likelihood, data.y, mean_1d, var_1d
    )
    beta = jnp.maximum(beta, beta_floor)

    inducing = val(family.inducing_inputs)
    prior_mean = family.model.prior.mean_function(inducing).squeeze(-1)
    target_vector = (alpha + beta * (mean_1d - prior_mean))[:, None]
    target_precision = beta[:, None]

    if family.observation_mask is not None:
        mask = family.observation_mask[:, None]
        target_vector = jnp.where(mask, target_vector, jnp.zeros_like(target_vector))
        target_precision = jnp.where(
            mask, target_precision, jnp.zeros_like(target_precision)
        )

    rate = natgrad_lr
    stored_vector = val(family.dual_vector)
    stored_precision = val(family.dual_precision)

    updated_vector = ((1.0 - rate) * stored_vector + rate * target_vector).astype(
        stored_vector.dtype
    )
    updated_precision = (
        (1.0 - rate) * stored_precision + rate * target_precision
    ).astype(stored_precision.dtype)

    variational = eqx.tree_at(
        lambda tree: (tree.dual_vector, tree.dual_precision),
        variational,
        (Real(updated_vector), Real(updated_precision)),
    )
    return variational, loss_value


__all__ = [
    "MarkovVariationalGaussian",
    "MarkovVariationalPosterior",
]
