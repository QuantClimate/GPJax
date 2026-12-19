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
r"""Spatio-temporal Markovian variational Gaussian processes (ST-SVGP).

Implements the separable spatio-temporal variational GP of Hamelijnck,
Wilkinson, Loppi, Solin, and Damoulas (2021), *Spatio-Temporal Variational
Gaussian Processes* (NeurIPS 2021).

Given a separable prior kernel

.. math::

    k\bigl((t, \mathbf{s}), (t', \mathbf{s}')\bigr)
        = k_t(t, t')\,k_s(\mathbf{s}, \mathbf{s}'),

where :math:`k_t` admits a Markovian SDE representation of dimension
:math:`d_t` and :math:`k_s` is any spatial GPJax kernel, the joint prior over
the Kronecker inducing grid :math:`\mathbf{t} \times \mathbf{Z}_s` lifts to a
block linear SDE of dimension :math:`M_s d_t`. Assimilating aggregated
spatial CVI sites through :mod:`gpjax.state_space._block_inference` scales as
:math:`\mathcal{O}(N_t M_s^3 d_t^3)` instead of
:math:`\mathcal{O}(N_t^3 M_s^3)` and supports every non-Gaussian likelihood
in :mod:`gpjax.likelihoods`.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import typing as tp
from typing import Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
from jaxtyping import Bool, Float, Num
import lineax as lx
import numpy as np
import optax as ox
import paramax

from gpjax.conditioning import Posterior
from gpjax.dataset import Dataset
from gpjax.distributions import GaussianDistribution
from gpjax.gps import JointModel, Prior
from gpjax.kernels.base import AbstractKernel
from gpjax.likelihoods import AbstractLikelihood
from gpjax.linalg.utils import add_jitter
from gpjax.mean_functions import AbstractMeanFunction, Zero
from gpjax.natural_gradients import (
    _expected_log_likelihood_derivatives,
    _reject_frozen_coordinates,
    partition_variational,
    variational_coordinates,
)
from gpjax.parameters import Real, val
from gpjax.scan import vscan
from gpjax.state_space._block_inference import (
    block_rts_smoother,
    site_filter_forward,
)
from gpjax.state_space.conditioning import _dense_not_implemented
from gpjax.state_space.kernels import to_sde
from gpjax.state_space.sde import LinearSDE
from gpjax.typing import Array, KeyArray, ScalarFloat
from gpjax.variational_families import AbstractVariationalFamily


def _symmetrise(matrix: Array) -> Array:
    """Return ``0.5 * (matrix + matrix.T)`` along the last two axes."""
    return 0.5 * (matrix + jnp.swapaxes(matrix, -1, -2))


@dataclass(slots=True)
class SpatioTemporalDataset:
    r"""Padded spatio-temporal dataset aligned to a sorted unique time grid.

    Supports both regular grids (with optional missing-cell masks) and ragged
    irregular observations where different numbers of spatial locations appear
    at each timestamp.

    Attributes:
        time_grid: Sorted unique timestamps, shape ``(N_t,)``.
        spatial_inputs: Spatial coordinates at each timestamp, shape
            ``(N_t, R, D_s)``. Padded entries at ``mask == False`` are ignored.
        targets: Observations, shape ``(N_t, R, 1)``.
        mask: Boolean validity mask, shape ``(N_t, R)``. ``True`` marks real
            observations and ``False`` marks missing or padded slots.
    """

    time_grid: Float[Array, " N_t"]
    spatial_inputs: Float[Array, "N_t R D_s"]
    targets: Float[Array, "N_t R 1"]
    mask: Bool[Array, "N_t R"]

    @property
    def num_times(self) -> int:
        """Number of unique timestamps ``N_t``."""
        return int(self.time_grid.shape[0])

    @property
    def max_spatial(self) -> int:
        """Padded spatial slot count ``R`` per timestamp."""
        return int(self.spatial_inputs.shape[1])

    @property
    def spatial_dim(self) -> int:
        """Spatial input dimension ``D_s``."""
        return int(self.spatial_inputs.shape[2])


jax.tree_util.register_pytree_node(
    SpatioTemporalDataset,
    lambda d: ((d.time_grid, d.spatial_inputs, d.targets, d.mask), None),
    lambda _, children: SpatioTemporalDataset(*children),
)


def pack_spatiotemporal_dataset(
    data: Dataset,
    *,
    time_col: int = 0,
) -> SpatioTemporalDataset:
    r"""Pack a flat :class:`~gpjax.dataset.Dataset` into a :class:`SpatioTemporalDataset`.

    Groups rows by unique sorted timestamps from column ``time_col`` of
    ``data.X``, pads each timestamp to the maximum spatial count ``R``, and
    records a boolean mask marking real observations.

    Args:
        data: Flat dataset with ``X`` of shape ``(N, 1 + D_s)`` and ``y`` of
            shape ``(N, 1)``.
        time_col: Column index in ``data.X`` holding timestamps (default ``0``).

    Returns:
        SpatioTemporalDataset: Padded space-time dataset ready for JIT.
    """
    X_np = np.asarray(data.X)
    y_np = np.asarray(data.y)
    if X_np.ndim != 2 or X_np.shape[1] < 2:
        raise ValueError(
            "Expected data.X to have shape (N, 1 + D_s) with D_s >= 1, "
            f"got {X_np.shape}."
        )
    dtype = data.X.dtype
    times_all = X_np[:, time_col]
    spatial_cols = [c for c in range(X_np.shape[1]) if c != time_col]
    space_all = X_np[:, spatial_cols]
    spatial_dim = len(spatial_cols)

    unique_times, inverse = np.unique(times_all, return_inverse=True)
    num_times = len(unique_times)
    counts = np.bincount(inverse, minlength=num_times)
    max_spatial = int(np.max(counts))

    spatial_pad = np.zeros((num_times, max_spatial, spatial_dim), dtype=X_np.dtype)
    targets_pad = np.zeros((num_times, max_spatial, y_np.shape[1]), dtype=y_np.dtype)
    mask_pad = np.zeros((num_times, max_spatial), dtype=bool)

    offsets = np.zeros(num_times, dtype=np.int64)
    for row_idx in range(X_np.shape[0]):
        t_idx = int(inverse[row_idx])
        slot = int(offsets[t_idx])
        spatial_pad[t_idx, slot] = space_all[row_idx]
        targets_pad[t_idx, slot] = y_np[row_idx]
        mask_pad[t_idx, slot] = True
        offsets[t_idx] = slot + 1

    return SpatioTemporalDataset(
        time_grid=jnp.asarray(unique_times, dtype=dtype),
        spatial_inputs=jnp.asarray(spatial_pad, dtype=dtype),
        targets=jnp.asarray(targets_pad, dtype=data.y.dtype),
        mask=jnp.asarray(mask_pad, dtype=bool),
    )


class SpatioTemporalSDE(LinearSDE):
    r"""Separable Kronecker lift :math:`K_{zz} \otimes \mathrm{SDE}_{\text{time}}`.

    Lifts a temporal :class:`~gpjax.state_space.sde.LinearSDE` of state
    dimension :math:`d_t` across :math:`M_s` spatial inducing locations whose
    spatial Gram Cholesky factor is :math:`L_s` (:math:`L_s L_s^\top = K_{zz}`):

    .. math::

        A(\Delta t) = I_{M_s} \otimes A_t(\Delta t), \qquad
        L_Q(\Delta t) = L_s \otimes L_{Q,t}(\Delta t), \qquad
        H = I_{M_s} \otimes H_t.
    """

    spatial_root: Float[Array, "M_s M_s"]
    temporal_sde: LinearSDE

    def __init__(
        self,
        spatial_root: Float[Array, "M_s M_s"],
        temporal_sde: LinearSDE,
    ):
        dtype = jnp.result_type(
            spatial_root.dtype, temporal_sde.stationary_state_cov_sqrt.dtype
        )
        root_s = spatial_root.astype(dtype)
        num_spatial = int(root_s.shape[0])
        d_t = int(temporal_sde.state_dim)
        eye_s = jnp.eye(num_spatial, dtype=dtype)
        K_zz = root_s @ root_s.T

        super().__init__(
            drift_matrix=jnp.kron(eye_s, temporal_sde.drift_matrix.astype(dtype)),
            diffusion_matrix=jnp.kron(
                eye_s, temporal_sde.diffusion_matrix.astype(dtype)
            ),
            process_noise_spectral_density=jnp.kron(
                K_zz,
                temporal_sde.process_noise_spectral_density.astype(dtype),
            ),
            observation_matrix=jnp.kron(
                eye_s, temporal_sde.observation_matrix.astype(dtype)
            ),
            stationary_state_cov_sqrt=jnp.kron(
                root_s, temporal_sde.stationary_state_cov_sqrt.astype(dtype)
            ),
            state_dim=num_spatial * d_t,
        )
        self.spatial_root = root_s
        self.temporal_sde = temporal_sde

    def discretise(self, time_step: Float[Array, ""]):
        """Return ``(I_{M_s} (x) A_t(dt), L_s (x) L_{Q,t}(dt))``."""
        dtype = self.spatial_root.dtype
        A_t, L_Q_t = self.temporal_sde.discretise(time_step)
        eye_s = jnp.eye(self.spatial_root.shape[0], dtype=dtype)
        return (
            jnp.kron(eye_s, A_t.astype(dtype)),
            jnp.kron(self.spatial_root, L_Q_t.astype(dtype)),
        )


def _spatial_projection(
    spatial_kernel: AbstractKernel,
    spatial_inducing: Float[Array, "M_s D_s"],
    L_s: Float[Array, "M_s M_s"],
    spatial_points: Float[Array, "R D_s"],
) -> tuple[Float[Array, "R M_s"], Float[Array, " R"]]:
    r"""Compute Nyström projection :math:`A = K_{xz} K_{zz}^{-1}` and residual.

    Returns:
        tuple: ``(proj_matrix, spatial_residual)`` where ``proj_matrix`` has
            shape ``(R, M_s)`` and ``spatial_residual`` has shape ``(R,)`` with
            :math:`r_s(s_r) = \max(k_s(s_r, s_r) - \|L_s^{-1} k_s(Z_s, s_r)\|^2, 0)`.
    """
    dtype = L_s.dtype
    K_zx = spatial_kernel.cross_covariance(spatial_inducing, spatial_points).astype(
        dtype
    )
    V = jsp.linalg.solve_triangular(L_s, K_zx, lower=True)
    A_T = jsp.linalg.solve_triangular(L_s.T, V, lower=False)
    k_diag = lx.diagonal(spatial_kernel.diagonal(spatial_points)).astype(dtype)
    residual = jnp.maximum(
        k_diag - jnp.sum(V**2, axis=0), jnp.asarray(0.0, dtype=dtype)
    )
    return A_T.T, residual


class SpatioTemporalPosterior(Posterior):
    r"""Conditioned posterior process of a :class:`SpatioTemporalVariationalGaussian`.

    Supports both flat space-time queries ``posterior(test_inputs)`` (where
    column 0 is time and remaining columns are space) and efficient gridded
    queries :meth:`predict_grid`.
    """

    family: SpatioTemporalVariationalGaussian

    def __init__(self, family: SpatioTemporalVariationalGaussian):
        self.family = family

    def _smooth_at_test_times(
        self, test_times: Float[Array, " T_test"]
    ) -> tuple[
        Float[Array, "T_test M_s"],
        Float[Array, "T_test M_s M_s"],
        Float[Array, "M_s M_s"],
        ScalarFloat,
    ]:
        """Run the merged-grid block smoother and return inducing moments at ``test_times``."""
        site_times = val(self.family.time_grid)
        dtype = site_times.dtype
        t_test = jnp.asarray(test_times, dtype=dtype).reshape(-1)
        n_sites = site_times.shape[0]
        n_test = t_test.shape[0]
        num_spatial = self.family.num_spatial_inducing

        lam1 = val(self.family.dual_vector).astype(dtype)
        lam2 = val(self.family.dual_precision).astype(dtype)

        all_times = jnp.concatenate([site_times, t_test])
        is_test = jnp.concatenate(
            [jnp.zeros(n_sites, dtype=jnp.int32), jnp.ones(n_test, dtype=jnp.int32)]
        )
        merge_perm = jnp.lexsort(jnp.stack([is_test, all_times]))

        sorted_times = all_times[merge_perm]
        sorted_dts = jnp.concatenate(
            [jnp.zeros(1, dtype=dtype), jnp.diff(sorted_times)]
        )

        zero_lam1 = jnp.zeros((n_test, num_spatial), dtype=dtype)
        zero_lam2 = jnp.zeros((n_test, num_spatial, num_spatial), dtype=dtype)
        sorted_lam1 = jnp.concatenate([lam1, zero_lam1], axis=0)[merge_perm]
        sorted_lam2 = jnp.concatenate([lam2, zero_lam2], axis=0)[merge_perm]

        sde_st, L_s, k_t_var = self.family._build_sde_and_spatial_root()
        fwd, _ = site_filter_forward(sde_st, sorted_lam1, sorted_lam2, sorted_dts)
        sm_means, sm_Ls = block_rts_smoother(sde_st, fwd, sorted_dts)

        inv_perm = jnp.argsort(merge_perm)
        test_positions = inv_perm[n_sites:]
        H = sde_st.observation_matrix.astype(dtype)
        u_means = jax.vmap(lambda m: H @ m)(sm_means[test_positions])
        u_covs = jax.vmap(lambda root: _symmetrise(H @ (root @ root.T) @ H.T))(
            sm_Ls[test_positions]
        )
        return u_means, u_covs, L_s, k_t_var

    def __call__(
        self,
        test_inputs: Num[Array, "N D"],
        *,
        covariance: Literal["dense", "diagonal"] = "diagonal",
    ) -> GaussianDistribution:
        """Evaluate smoothed marginal predictive distribution at ``test_inputs``.

        Column 0 of ``test_inputs`` holds timestamps and columns ``1:`` hold
        spatial coordinates.
        """
        if covariance != "diagonal":
            raise _dense_not_implemented("spatio-temporal prediction")

        inputs = jnp.asarray(test_inputs)
        test_times = inputs[:, 0]
        test_space = inputs[:, 1:]

        u_means, u_covs, L_s, k_t_var = self._smooth_at_test_times(test_times)
        spatial_inducing = val(self.family.spatial_inducing)
        proj, residual = _spatial_projection(
            self.family.spatial_kernel, spatial_inducing, L_s, test_space
        )

        prior_mean = self.family.mean_function(inputs).squeeze(-1)
        pred_mean = prior_mean + jnp.einsum("nm,nm->n", proj, u_means)
        proj_var = jnp.einsum("nm,nmk,nk->n", proj, u_covs, proj)
        pred_var = k_t_var * residual + proj_var + self.family.jitter
        return GaussianDistribution(
            loc=pred_mean,
            scale=lx.DiagonalLinearOperator(pred_var),
        )

    def predict_grid(
        self,
        test_times: Float[Array, " T_test"],
        test_space: Float[Array, "R_test D_s"],
    ) -> tuple[Float[Array, "T_test R_test"], Float[Array, "T_test R_test"]]:
        r"""Evaluate predictive mean and variance on a Cartesian space-time grid.

        Runs the temporal smoother once over the ``T_test`` timestamps and
        projects across all ``R_test`` spatial points in one batched operation.

        Returns:
            tuple: ``(mean_grid, variance_grid)``, each of shape
                ``(T_test, R_test)``.
        """
        u_means, u_covs, L_s, k_t_var = self._smooth_at_test_times(test_times)
        spatial_inducing = val(self.family.spatial_inducing)
        proj, residual = _spatial_projection(
            self.family.spatial_kernel, spatial_inducing, L_s, test_space
        )

        # Build prior mean over the Cartesian grid (T_test, R_test).
        t_grid = jnp.asarray(test_times, dtype=u_means.dtype).reshape(-1)
        s_grid = jnp.asarray(test_space, dtype=u_means.dtype)
        n_t = t_grid.shape[0]
        n_r = s_grid.shape[0]
        t_rep = jnp.repeat(t_grid[:, None], n_r, axis=1).reshape(-1, 1)
        s_rep = jnp.tile(s_grid[None, :, :], (n_t, 1, 1)).reshape(-1, s_grid.shape[1])
        prior_mean = self.family.mean_function(
            jnp.concatenate([t_rep, s_rep], axis=1)
        ).reshape(n_t, n_r)

        centred_mean = jnp.einsum("rm,tm->tr", proj, u_means)
        proj_var = jnp.einsum("rm,tmk,rk->tr", proj, u_covs, proj)
        mean_grid = prior_mean + centred_mean
        var_grid = k_t_var * residual[None, :] + proj_var + self.family.jitter
        return mean_grid, var_grid


class SpatioTemporalVariationalGaussian(AbstractVariationalFamily[tp.Any]):
    r"""Site-parameterised spatio-temporal Markovian variational GP (ST-SVGP).

    Combines a Markovian temporal kernel :math:`k_t`, an arbitrary spatial
    kernel :math:`k_s`, and any single-latent likelihood in
    :mod:`gpjax.likelihoods`. Stores per-timestamp Gaussian sites
    :math:`(\boldsymbol{\lambda}_{1,k}, \boldsymbol{\Lambda}_{2,k})` on the
    :math:`M_s` spatial inducing locations and performs inference in
    :math:`\mathcal{O}(N_t M_s^3 d_t^3)` time.

    Example:
        >>> import jax.numpy as jnp
        >>> import gpjax as gpx
        >>> from gpjax.state_space import SpatioTemporalVariationalGaussian
        >>>
        >>> times = jnp.linspace(0.0, 2.0, 4)
        >>> z_space = jnp.linspace(0.0, 1.0, 3).reshape(-1, 1)
        >>> q = SpatioTemporalVariationalGaussian(
        ...     temporal_kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        ...     spatial_kernel=gpx.kernels.RBF(lengthscale=0.5, variance=1.0),
        ...     likelihood=gpx.likelihoods.Bernoulli(),
        ...     time_grid=times,
        ...     spatial_inducing=z_space,
        ... )
        >>> bool(abs(q.prior_kl()) < 1e-10)
        True
    """

    _convex_site_update: tp.ClassVar[bool] = True

    spatial_kernel: AbstractKernel
    time_grid: tp.Any
    spatial_inducing: tp.Any
    dual_vector: tp.Any
    dual_precision: tp.Any
    num_times: int = eqx.field(static=True, default=0)
    num_spatial_inducing: int = eqx.field(static=True, default=0)

    def __init__(
        self,
        temporal_kernel: AbstractKernel,
        spatial_kernel: AbstractKernel,
        likelihood: AbstractLikelihood,
        time_grid: Float[Array, " N_t"] | paramax.AbstractUnwrappable,
        spatial_inducing: Float[Array, "M_s D_s"] | paramax.AbstractUnwrappable,
        mean_function: AbstractMeanFunction | None = None,
        dual_vector: Float[Array, "N_t M_s"]
        | paramax.AbstractUnwrappable
        | None = None,
        dual_precision: Float[Array, "N_t M_s M_s"]
        | paramax.AbstractUnwrappable
        | None = None,
        jitter: float = 1e-6,
    ):
        to_sde(temporal_kernel)
        if likelihood.num_latent_functions != 1:
            raise ValueError(
                "SpatioTemporalVariationalGaussian currently supports single-latent "
                f"likelihoods; got num_latent_functions={likelihood.num_latent_functions}."
            )

        t_arr = jnp.asarray(val(time_grid))
        if t_arr.ndim != 1 or t_arr.shape[0] < 1:
            raise ValueError(
                f"time_grid must be a non-empty 1-D array, got shape {t_arr.shape}."
            )
        if not isinstance(t_arr, jax.core.Tracer) and bool(
            jnp.any(jnp.diff(t_arr) < 0.0)
        ):
            raise ValueError("time_grid must be sorted in non-decreasing time order.")

        z_arr = jnp.asarray(val(spatial_inducing))
        if z_arr.ndim != 2 or z_arr.shape[0] < 1:
            raise ValueError(
                "spatial_inducing must have shape (M_s, D_s) with M_s >= 1, "
                f"got {z_arr.shape}."
            )

        n_t = int(t_arr.shape[0])
        m_s = int(z_arr.shape[0])
        dtype = jnp.result_type(t_arr.dtype, z_arr.dtype)

        if dual_vector is None:
            vec_param: tp.Any = Real(jnp.zeros((n_t, m_s), dtype=dtype))
        else:
            vec_arr = jnp.asarray(val(dual_vector))
            if vec_arr.shape != (n_t, m_s):
                raise ValueError(
                    f"dual_vector must have shape {(n_t, m_s)}, got {vec_arr.shape}."
                )
            vec_param = (
                dual_vector
                if isinstance(dual_vector, paramax.AbstractUnwrappable)
                else Real(vec_arr)
            )

        if dual_precision is None:
            prec_param: tp.Any = Real(jnp.zeros((n_t, m_s, m_s), dtype=dtype))
        else:
            prec_arr = jnp.asarray(val(dual_precision))
            if prec_arr.shape != (n_t, m_s, m_s):
                raise ValueError(
                    f"dual_precision must have shape {(n_t, m_s, m_s)}, "
                    f"got {prec_arr.shape}."
                )
            prec_param = (
                dual_precision
                if isinstance(dual_precision, paramax.AbstractUnwrappable)
                else Real(prec_arr)
            )

        prior = Prior(
            mean_function=Zero() if mean_function is None else mean_function,
            kernel=temporal_kernel,
            jitter=jitter,
        )
        super().__init__(model=JointModel(prior=prior, likelihood=likelihood))
        self.spatial_kernel = spatial_kernel
        self.time_grid = (
            paramax.non_trainable(time_grid)
            if isinstance(time_grid, paramax.AbstractUnwrappable)
            else paramax.non_trainable(Real(t_arr))
        )
        self.spatial_inducing = (
            spatial_inducing
            if isinstance(spatial_inducing, paramax.AbstractUnwrappable)
            else Real(z_arr)
        )
        self.dual_vector = vec_param
        self.dual_precision = prec_param
        self.num_times = n_t
        self.num_spatial_inducing = m_s

    @property
    def temporal_kernel(self) -> AbstractKernel:
        """Temporal Markovian kernel (single owner: ``self.model.prior.kernel``)."""
        return self.model.prior.kernel

    @property
    def mean_function(self) -> AbstractMeanFunction:
        """Mean function (single owner: ``self.model.prior.mean_function``)."""
        return self.model.prior.mean_function

    @property
    def likelihood(self) -> AbstractLikelihood:
        """Observation likelihood (single owner: ``self.model.likelihood``)."""
        return self.model.likelihood

    @property
    def jitter(self) -> float:
        """Numerical stabilisation jitter (single owner: ``self.model.prior.jitter``)."""
        return self.model.prior.jitter

    def _build_sde_and_spatial_root(
        self,
    ) -> tuple[SpatioTemporalSDE, Float[Array, "M_s M_s"], ScalarFloat]:
        """Build the separable Kronecker SDE, spatial Cholesky root, and k_t(0, 0)."""
        sde_t = to_sde(self.temporal_kernel)
        z_space = val(self.spatial_inducing)
        dtype = jnp.result_type(z_space.dtype, sde_t.stationary_state_cov_sqrt.dtype)
        K_zz = add_jitter(
            self.spatial_kernel.gram(z_space).as_matrix().astype(dtype),
            self.jitter,
        )
        L_s = jnp.linalg.cholesky(K_zz)
        sde_st = SpatioTemporalSDE(L_s, sde_t)

        H_t = sde_t.observation_matrix.astype(dtype)
        L_inf_t = sde_t.stationary_state_cov_sqrt.astype(dtype)
        k_t_var = (H_t @ (L_inf_t @ L_inf_t.T) @ H_t.T).squeeze()
        return sde_st, L_s, k_t_var

    def inducing_moments_and_kl(
        self,
    ) -> tuple[
        Float[Array, "N_t M_s"],
        Float[Array, "N_t M_s M_s"],
        ScalarFloat,
        Float[Array, "M_s M_s"],
        ScalarFloat,
    ]:
        r"""Compute smoothed inducing moments and exact prior KL in one pass.

        Returns:
            tuple: ``(u_means, u_covs, kl, L_s, k_t_var)`` where ``u_means``
                has shape ``(N_t, M_s)`` (centred) and ``u_covs`` has shape
                ``(N_t, M_s, M_s)``.
        """
        sde_st, L_s, k_t_var = self._build_sde_and_spatial_root()
        dtype = L_s.dtype
        times = val(self.time_grid).astype(dtype)
        time_steps = jnp.concatenate([jnp.zeros(1, dtype=dtype), jnp.diff(times)])
        lam1 = val(self.dual_vector).astype(dtype)
        lam2 = val(self.dual_precision).astype(dtype)

        fwd, log_z_q = site_filter_forward(sde_st, lam1, lam2, time_steps)
        sm_means, sm_Ls = block_rts_smoother(sde_st, fwd, time_steps)

        H = sde_st.observation_matrix.astype(dtype)
        u_means = jax.vmap(lambda m: H @ m)(sm_means)
        u_covs = jax.vmap(lambda root: _symmetrise(H @ (root @ root.T) @ H.T))(sm_Ls)

        expected_linear = jnp.sum(lam1 * u_means)
        expected_quad = 0.5 * jnp.sum(
            jnp.einsum("tij,tij->t", lam2, u_covs)
            + jnp.einsum("ti,tij,tj->t", u_means, lam2, u_means)
        )
        kl = expected_linear - expected_quad - log_z_q
        return u_means, u_covs, kl, L_s, k_t_var

    def prior_kl(self) -> ScalarFloat:
        """Compute exact :math:`\\operatorname{KL}[q(\\mathbf{u}) \\mid\\mid p(\\mathbf{u})]`."""
        _, _, kl, _, _ = self.inducing_moments_and_kl()
        return kl

    def data_marginals_and_kl(
        self, data: SpatioTemporalDataset
    ) -> tuple[
        Float[Array, "N_t R"],
        Float[Array, "N_t R"],
        Float[Array, "N_t R"],
        Float[Array, "N_t R M_s"],
        ScalarFloat,
    ]:
        """Compute marginal means, variances, prior means, projections, and KL on ``data``."""
        if data.num_times != self.num_times:
            raise ValueError(
                f"SpatioTemporalDataset has {data.num_times} timestamps but "
                f"family has time_grid length {self.num_times}."
            )
        u_means, u_covs, kl, L_s, k_t_var = self.inducing_moments_and_kl()
        z_space = val(self.spatial_inducing)
        dtype = L_s.dtype

        def per_time_step(t_val, space_k, u_m_k, u_S_k):
            proj_k, res_k = _spatial_projection(
                self.spatial_kernel, z_space, L_s, space_k.astype(dtype)
            )
            t_col = jnp.full((space_k.shape[0], 1), t_val, dtype=dtype)
            prior_m_k = self.mean_function(
                jnp.concatenate([t_col, space_k.astype(dtype)], axis=1)
            ).squeeze(-1)
            mean_k = prior_m_k + proj_k @ u_m_k
            var_k = (
                k_t_var * res_k
                + jnp.einsum("rm,mk,rk->r", proj_k, u_S_k, proj_k)
                + self.jitter
            )
            return mean_k, var_k, prior_m_k, proj_k

        means, variances, prior_means, projs = jax.vmap(per_time_step)(
            data.time_grid.astype(dtype),
            data.spatial_inputs,
            u_means,
            u_covs,
        )
        return means, variances, prior_means, projs, kl

    def condition(
        self, train_data: Dataset | SpatioTemporalDataset | None = None
    ) -> SpatioTemporalPosterior:
        """Return the conditioned spatio-temporal posterior process."""
        del train_data
        return SpatioTemporalPosterior(self)

    def __or__(
        self, train_data: Dataset | SpatioTemporalDataset | None
    ) -> SpatioTemporalPosterior:
        """Sugar for conditioning: ``q | D``."""
        return self.condition(train_data)

    def predict(
        self,
        test_inputs: Num[Array, "N D"],
        train_data: Dataset | SpatioTemporalDataset | None = None,
        *,
        covariance: Literal["dense", "diagonal"] = "diagonal",
    ) -> GaussianDistribution:
        """Evaluate the smoothed posterior at ``test_inputs``."""
        return self.condition(train_data)(test_inputs, covariance=covariance)

    def __call__(
        self,
        test_inputs: Num[Array, "N D"],
        train_data: Dataset | SpatioTemporalDataset | None = None,
        *,
        covariance: Literal["dense", "diagonal"] = "diagonal",
    ) -> GaussianDistribution:
        """Alias for :meth:`predict`."""
        return self.predict(test_inputs, train_data, covariance=covariance)


def spatiotemporal_elbo(
    variational_family: SpatioTemporalVariationalGaussian,
    data: SpatioTemporalDataset,
    *,
    key: KeyArray | None = None,
) -> ScalarFloat:
    r"""Evidence lower bound for :class:`SpatioTemporalVariationalGaussian`.

    Evaluates the masked sum of expected log-likelihoods minus the exact prior
    KL divergence in :math:`\mathcal{O}(N_t M_s^3 d_t^3)` time.
    """
    means, variances, _, _, kl = variational_family.data_marginals_and_kl(data)
    n_t, max_r = means.shape
    flat_y = data.targets.reshape(n_t * max_r, -1)
    flat_m = means.reshape(n_t * max_r, 1)
    flat_v = variances.reshape(n_t * max_r, 1)
    flat_mask = data.mask.reshape(n_t * max_r)

    ell = variational_family.likelihood.expected_log_likelihood(
        flat_y, flat_m, flat_v, key=key
    ).reshape(n_t * max_r)
    ell_masked = jnp.where(flat_mask, ell, jnp.zeros_like(ell))
    return jnp.sum(ell_masked) - kl


@variational_coordinates.register(SpatioTemporalVariationalGaussian)
def _spatiotemporal_variational_coordinates(
    variational_family: SpatioTemporalVariationalGaussian,
) -> tp.Callable[[SpatioTemporalVariationalGaussian], tuple[tp.Any, ...]]:
    """Select the dual site parameters ``(dual_vector, dual_precision)``."""
    del variational_family
    return lambda tree: (tree.dual_vector, tree.dual_precision)


def spatiotemporal_cvi_step(
    variational: SpatioTemporalVariationalGaussian,
    hyper: SpatioTemporalVariationalGaussian,
    data: SpatioTemporalDataset,
    objective: tp.Callable[
        [SpatioTemporalVariationalGaussian, SpatioTemporalDataset], ScalarFloat
    ],
    natgrad_lr: ScalarFloat | int,
    *,
    beta_floor: ScalarFloat | int = 1e-8,
) -> tuple[SpatioTemporalVariationalGaussian, ScalarFloat]:
    r"""CVI natural-gradient site update for :class:`SpatioTemporalVariationalGaussian`.

    Projects per-observation Bonnet/Price gradients onto the :math:`M_s`
    spatial inducing sites at each timestamp:

    .. math::

        \boldsymbol{\lambda}_{1,k}^{\text{target}}
            &= A_k^\top \bigl(\boldsymbol{\alpha}_k
               + \boldsymbol{\beta}_k \odot (\mathbf{m}_k - \boldsymbol{\mu}_k)\bigr), \\
        \boldsymbol{\Lambda}_{2,k}^{\text{target}}
            &= A_k^\top \operatorname{diag}(\boldsymbol{\beta}_k) A_k,

    with masked observations zeroed out, and applies the damped convex
    combination with step size ``natgrad_lr``.
    """
    _reject_frozen_coordinates(variational)

    family = eqx.combine(variational, hyper)
    loss_value = objective(family, data)

    means, variances, prior_means, projs, _ = family.data_marginals_and_kl(data)
    n_t, max_r = means.shape
    flat_y = data.targets.reshape(n_t * max_r, -1)
    flat_m = means.reshape(n_t * max_r)
    flat_v = variances.reshape(n_t * max_r)

    alpha_flat, beta_flat = _expected_log_likelihood_derivatives(
        family.likelihood, flat_y, flat_m, flat_v
    )
    beta_flat = jnp.maximum(beta_flat, beta_floor)

    mask = data.mask
    alpha = jnp.where(mask, alpha_flat.reshape(n_t, max_r), 0.0)
    beta = jnp.where(mask, beta_flat.reshape(n_t, max_r), 0.0)

    g1 = alpha + beta * (means - prior_means)
    target_vector = jnp.einsum("trm,tr->tm", projs, g1)
    target_precision = _symmetrise(jnp.einsum("trm,tr,trk->tmk", projs, beta, projs))

    rate = natgrad_lr
    stored_vector = val(family.dual_vector)
    stored_precision = val(family.dual_precision)

    updated_vector = ((1.0 - rate) * stored_vector + rate * target_vector).astype(
        stored_vector.dtype
    )
    updated_precision = _symmetrise(
        (1.0 - rate) * stored_precision + rate * target_precision
    ).astype(stored_precision.dtype)

    variational = eqx.tree_at(
        lambda tree: (tree.dual_vector, tree.dual_precision),
        variational,
        (Real(updated_vector), Real(updated_precision)),
    )
    return variational, loss_value


def fit_spatiotemporal(
    *,
    model: SpatioTemporalVariationalGaussian,
    train_data: Dataset | SpatioTemporalDataset,
    optim: ox.GradientTransformation,
    natgrad_lr: ScalarFloat | int | ox.Schedule = 0.5,
    num_iters: int = 100,
    beta_floor: ScalarFloat | int = 1e-8,
    key: KeyArray = jr.key(42),
    log_rate: int = 10,
    verbose: bool = True,
    unroll: int = 1,
) -> tuple[SpatioTemporalVariationalGaussian, jax.Array]:
    """Train a :class:`SpatioTemporalVariationalGaussian` with CVI and Optax.

    Alternates damped natural-gradient site updates with Optax hyperparameter
    steps on ``-spatiotemporal_elbo``. Accepts either a
    :class:`SpatioTemporalDataset` or a flat :class:`~gpjax.dataset.Dataset`
    (automatically packed via :func:`pack_spatiotemporal_dataset`).

    Example:
        >>> import jax.numpy as jnp
        >>> import optax as ox
        >>> import gpjax as gpx
        >>> from gpjax.state_space import (
        ...     SpatioTemporalVariationalGaussian,
        ...     fit_spatiotemporal,
        ...     pack_spatiotemporal_dataset,
        ... )
        >>>
        >>> times = jnp.repeat(jnp.linspace(0.0, 2.0, 4), 3)
        >>> space = jnp.tile(jnp.linspace(0.0, 1.0, 3), 4)
        >>> X = jnp.column_stack([times, space])
        >>> y = jnp.sin(times + space)[:, None]
        >>> st_data = pack_spatiotemporal_dataset(gpx.Dataset(X=X, y=y))
        >>> q = SpatioTemporalVariationalGaussian(
        ...     temporal_kernel=gpx.kernels.Matern32(lengthscale=1.0, variance=1.0),
        ...     spatial_kernel=gpx.kernels.RBF(lengthscale=0.5, variance=1.0),
        ...     likelihood=gpx.likelihoods.Gaussian(obs_stddev=0.2),
        ...     time_grid=st_data.time_grid,
        ...     spatial_inducing=jnp.linspace(0.0, 1.0, 3).reshape(-1, 1),
        ... )
        >>> fitted, history = fit_spatiotemporal(
        ...     model=q,
        ...     train_data=st_data,
        ...     optim=ox.adam(1e-2),
        ...     natgrad_lr=1.0,
        ...     num_iters=3,
        ...     verbose=False,
        ... )
        >>> bool(jnp.all(jnp.isfinite(history)))
        True
    """
    del key
    if not callable(natgrad_lr) and (natgrad_lr <= 0.0 or natgrad_lr > 1.0):
        raise ValueError(
            "Expected natgrad_lr in (0, 1] for SpatioTemporalVariationalGaussian, "
            f"got {natgrad_lr}."
        )
    _reject_frozen_coordinates(model)

    st_data = (
        train_data
        if isinstance(train_data, SpatioTemporalDataset)
        else pack_spatiotemporal_dataset(train_data)
    )

    def objective(
        fam: SpatioTemporalVariationalGaussian, d: SpatioTemporalDataset
    ) -> ScalarFloat:
        return -spatiotemporal_elbo(fam, d)

    variational, hyper = partition_variational(model)
    opt_state = optim.init(eqx.filter(hyper, eqx.is_inexact_array))
    schedule = natgrad_lr if callable(natgrad_lr) else (lambda _: natgrad_lr)

    def hyper_loss(hyper_part, var_part):
        return objective(eqx.combine(var_part, hyper_part), st_data)

    def step(carry, iteration):
        var_part, hyper_part, state = carry
        rate = jnp.asarray(schedule(iteration), dtype=jnp.result_type(float))
        var_part, loss_val = spatiotemporal_cvi_step(
            var_part,
            hyper_part,
            st_data,
            objective,
            rate,
            beta_floor=beta_floor,
        )
        _, grads = eqx.filter_value_and_grad(hyper_loss)(hyper_part, var_part)
        updates, state = optim.update(
            grads, state, eqx.filter(hyper_part, eqx.is_inexact_array)
        )
        hyper_part = eqx.apply_updates(hyper_part, updates)
        return (var_part, hyper_part, state), loss_val

    scan = functools.partial(vscan, log_rate=log_rate) if verbose else jax.lax.scan
    (variational, hyper, _), history = scan(
        step,
        (variational, hyper, opt_state),
        jnp.arange(num_iters),
        unroll=unroll,
    )
    return eqx.combine(variational, hyper), history


__all__ = [
    "SpatioTemporalDataset",
    "SpatioTemporalPosterior",
    "SpatioTemporalSDE",
    "SpatioTemporalVariationalGaussian",
    "fit_spatiotemporal",
    "pack_spatiotemporal_dataset",
    "spatiotemporal_cvi_step",
    "spatiotemporal_elbo",
]
