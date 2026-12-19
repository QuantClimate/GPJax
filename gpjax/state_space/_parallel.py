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
r"""Parallel associative-scan Kalman filter and RTS smoother.

Implements the temporal parallelisation algorithm of Särkkä and
García-Fernández (2020), *Temporal Parallelization of Bayesian Smoothers*
(IEEE Transactions on Automatic Control, 66(1), 299--306).

Both the forward Kalman filter and backward Rauch--Tung--Striebel smoother
are expressed as associative binary operators evaluated with
:func:`jax.lax.associative_scan`, reducing sequential span from
:math:`\mathcal{O}(N)` to :math:`\mathcal{O}(\log N)` on parallel hardware
while preserving the exact Gaussian posterior and marginal log-likelihood.
"""

from __future__ import annotations

import typing as tp
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Bool, Float

from gpjax.typing import Array, ScalarFloat

ScanMethod = Literal["sequential", "parallel"]


def validate_scan_method(method: str) -> ScanMethod:
    """Validate the state-space scan execution method."""
    if method not in ("sequential", "parallel"):
        raise ValueError(
            f"Unknown state-space scan method {method!r}; "
            "expected 'sequential' or 'parallel'."
        )
    return method


def _symmetrise(matrix: Float[Array, "D D"]) -> Float[Array, "D D"]:
    """Return ``0.5 * (matrix + matrix.T)`` to prevent symmetry drift."""
    return 0.5 * (matrix + matrix.T)


def _resolve_sigma_vector(
    sigma_eff: ScalarFloat | Float[Array, " N"],
    num_steps: int,
    is_observed: Bool[Array, " N"],
) -> tuple[Float[Array, " N"], Bool[Array, " N"]]:
    """Broadcast scalar or validate 1-D ``sigma_eff`` and mask non-finite entries."""
    sigma_arr = jnp.asarray(sigma_eff)
    if sigma_arr.ndim == 0:
        sigma_vec = jnp.broadcast_to(sigma_arr, (num_steps,))
    elif sigma_arr.ndim == 1:
        if sigma_arr.shape[0] != num_steps:
            raise ValueError(
                f"Per-step sigma_eff must have length {num_steps}, "
                f"got shape {sigma_arr.shape}."
            )
        sigma_vec = sigma_arr
    else:
        raise ValueError(
            f"sigma_eff must be scalar or 1-D, got {sigma_arr.ndim}-D array "
            f"with shape {sigma_arr.shape}."
        )
    effective_observed = jnp.asarray(is_observed, dtype=bool) & jnp.isfinite(sigma_vec)
    safe_sigma = jnp.where(
        effective_observed, sigma_vec, jnp.ones(num_steps, dtype=sigma_vec.dtype)
    )
    return safe_sigma, effective_observed


def _discretise_all(
    sde: tp.Any,
    time_steps: Float[Array, " N"],
    dtype: jnp.dtype,
) -> tuple[Float[Array, "N D D"], Float[Array, "N D D"]]:
    """Discretise all transitions in parallel and return ``(A_all, Q_all)``."""

    def one_step(dt):
        A, L_Q = sde.discretise(dt)
        A = A.astype(dtype)
        L_Q = L_Q.astype(dtype)
        Q = _symmetrise(L_Q @ L_Q.T)
        return A, Q

    return jax.vmap(one_step)(time_steps)


def _make_filter_elements(
    A_all: Float[Array, "N D D"],
    Q_all: Float[Array, "N D D"],
    P_inf: Float[Array, "D D"],
    H: Float[Array, "1 D"],
    centred_targets: Float[Array, " N"],
    is_observed: Bool[Array, " N"],
    sigma_vec: Float[Array, " N"],
) -> tuple[
    Float[Array, "N D D"],
    Float[Array, "N D"],
    Float[Array, "N D D"],
    Float[Array, "N D"],
    Float[Array, "N D D"],
]:
    r"""Build per-step associative filtering elements ``(F, b, C, eta, J)``.

    Step 0 absorbs the stationary prior :math:`x_0 \sim \mathcal{N}(0, P_\infty)`
    and optional observation :math:`y_0`. Steps :math:`k \ge 1` encode
    :math:`p(x_k \mid x_{k-1}, y_k)` and :math:`p(y_k \mid x_{k-1})` following
    Särkkä & García-Fernández (2020), Eq. (10)--(11).
    """
    dtype = P_inf.dtype
    state_dim = P_inf.shape[0]
    eye = jnp.eye(state_dim, dtype=dtype)
    zero_mat = jnp.zeros((state_dim, state_dim), dtype=dtype)
    zero_vec = jnp.zeros((state_dim,), dtype=dtype)
    H_row = H.reshape(-1).astype(dtype)

    # Step 0 element: prior N(0, P_inf), optionally updated with y_0.
    r0 = sigma_vec[0].astype(dtype) ** 2
    y0 = centred_targets[0].astype(dtype)
    PH0 = P_inf @ H_row
    S0 = jnp.dot(H_row, PH0) + r0
    K0 = PH0 / S0
    I_minus_K0H = eye - jnp.outer(K0, H_row)
    b0_obs = K0 * y0
    C0_obs = _symmetrise(I_minus_K0H @ P_inf @ I_minus_K0H.T + r0 * jnp.outer(K0, K0))

    obs0 = is_observed[0]
    F0 = zero_mat
    b0 = jnp.where(obs0, b0_obs, zero_vec)
    C0 = jnp.where(obs0, C0_obs, P_inf)
    eta0 = zero_vec
    J0 = zero_mat

    num_steps = A_all.shape[0]
    if num_steps == 1:
        return (
            F0[None],
            b0[None],
            C0[None],
            eta0[None],
            J0[None],
        )

    def step_k_element(A, Q, y, obs, sigma):
        r = sigma.astype(dtype) ** 2
        y_val = y.astype(dtype)
        QH = Q @ H_row
        S = jnp.dot(H_row, QH) + r
        K = QH / S
        I_minus_KH = eye - jnp.outer(K, H_row)

        F_obs = I_minus_KH @ A
        b_obs = K * y_val
        C_obs = _symmetrise(I_minus_KH @ Q @ I_minus_KH.T + r * jnp.outer(K, K))

        HA = A.T @ H_row  # A^T H^T as vector of shape (D,)
        eta_obs = (y_val / S) * HA
        J_obs = _symmetrise(jnp.outer(HA, HA) / S)

        F = jnp.where(obs, F_obs, A)
        b = jnp.where(obs, b_obs, zero_vec)
        C = jnp.where(obs, C_obs, Q)
        eta = jnp.where(obs, eta_obs, zero_vec)
        J = jnp.where(obs, J_obs, zero_mat)
        return F, b, C, eta, J

    F_rest, b_rest, C_rest, eta_rest, J_rest = jax.vmap(step_k_element)(
        A_all[1:], Q_all[1:], centred_targets[1:], is_observed[1:], sigma_vec[1:]
    )

    return (
        jnp.concatenate([F0[None], F_rest], axis=0),
        jnp.concatenate([b0[None], b_rest], axis=0),
        jnp.concatenate([C0[None], C_rest], axis=0),
        jnp.concatenate([eta0[None], eta_rest], axis=0),
        jnp.concatenate([J0[None], J_rest], axis=0),
    )


def _combine_filter_pair(
    left: tuple[Array, Array, Array, Array, Array],
    right: tuple[Array, Array, Array, Array, Array],
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Associative filter composition :math:`e_i \otimes e_j` (Eq. 12).

    Since :math:`C_i \succeq 0` and :math:`J_j \succeq 0`, the matrix
    :math:`I + C_i J_j` has eigenvalues :math:`\ge 1` and is always
    invertible.
    """
    F_i, b_i, C_i, eta_i, J_i = left
    F_j, b_j, C_j, eta_j, J_j = right

    state_dim = F_i.shape[0]
    eye = jnp.eye(state_dim, dtype=F_i.dtype)

    # D1 = (I + C_i J_j)^{-1},  D2 = (I + J_j C_i)^{-1} = D1^T.
    M1 = eye + C_i @ J_j
    D1 = jnp.linalg.solve(M1, eye)
    D2 = D1.T

    F_j_D1 = F_j @ D1
    F_i_T_D2 = F_i.T @ D2

    F_ij = F_j_D1 @ F_i
    b_ij = F_j_D1 @ (b_i + C_i @ eta_j) + b_j
    C_ij = _symmetrise(F_j_D1 @ C_i @ F_j.T + C_j)
    eta_ij = F_i_T_D2 @ (eta_j - J_j @ b_i) + eta_i
    J_ij = _symmetrise(F_i_T_D2 @ J_j @ F_i + J_i)
    return F_ij, b_ij, C_ij, eta_ij, J_ij


def _combine_filter_batch(left, right):
    """Vectorised associative operator for :func:`jax.lax.associative_scan`."""
    return jax.vmap(_combine_filter_pair)(left, right)


def parallel_filter_forward(
    sde: tp.Any,
    centred_targets: Float[Array, " N"],
    time_steps: Float[Array, " N"],
    is_observed: Bool[Array, " N"],
    sigma_eff: ScalarFloat | Float[Array, " N"],
) -> tuple[
    tuple[Float[Array, "N D"], Float[Array, "N D D"], Float[Array, "N D"]],
    ScalarFloat,
]:
    r"""Parallel associative-scan Kalman filter returning trajectory and MLL.

    Computes the exact filtered means, filtered state covariances, one-step
    predicted means, and scalar marginal log-likelihood in
    :math:`\mathcal{O}(\log N)` parallel span.

    Args:
        sde: State-space :class:`~gpjax.state_space.sde.LinearSDE`.
        centred_targets: Targets with the mean function subtracted, shape ``(N,)``.
        time_steps: Inter-step deltas with ``time_steps[0] == 0``, shape ``(N,)``.
        is_observed: Boolean observation mask, shape ``(N,)``.
        sigma_eff: Scalar or per-step 1-D effective observation standard deviation.

    Returns:
        tuple: ``((filtered_means, filtered_covs, predicted_means), mll)``.
    """
    num_steps = int(time_steps.shape[0])
    sigma_vec, effective_observed = _resolve_sigma_vector(
        sigma_eff, num_steps, is_observed
    )
    work_dtype = jnp.result_type(
        sde.stationary_state_cov_sqrt.dtype,
        sde.observation_matrix.dtype,
        centred_targets.dtype,
        sigma_vec.dtype,
    )

    L_inf = sde.stationary_state_cov_sqrt.astype(work_dtype)
    P_inf = _symmetrise(L_inf @ L_inf.T)
    H = sde.observation_matrix.astype(work_dtype)
    H_row = H.reshape(-1)
    targets = centred_targets.astype(work_dtype)

    A_all, Q_all = _discretise_all(sde, time_steps.astype(work_dtype), work_dtype)
    elements = _make_filter_elements(
        A_all, Q_all, P_inf, H, targets, effective_observed, sigma_vec
    )
    _, filtered_means, filtered_covs, _, _ = jax.lax.associative_scan(
        _combine_filter_batch, elements
    )

    # Compute one-step predicted moments in parallel from filtered states.
    zero_mean = jnp.zeros((1, sde.state_dim), dtype=work_dtype)
    if num_steps == 1:
        predicted_means = zero_mean
        predicted_covs = P_inf[None]
    else:
        pred_means_rest = jnp.einsum("nij,nj->ni", A_all[1:], filtered_means[:-1])
        pred_covs_rest = jax.vmap(lambda A, P, Q: _symmetrise(A @ P @ A.T + Q))(
            A_all[1:], filtered_covs[:-1], Q_all[1:]
        )
        predicted_means = jnp.concatenate([zero_mean, pred_means_rest], axis=0)
        predicted_covs = jnp.concatenate([P_inf[None], pred_covs_rest], axis=0)

    # Exact marginal log-likelihood in parallel.
    innovations = targets - jnp.einsum("j,nj->n", H_row, predicted_means)
    innovation_vars = (
        jnp.einsum("i,nij,j->n", H_row, predicted_covs, H_row)
        + sigma_vec.astype(work_dtype) ** 2
    )
    two_pi = jnp.asarray(2.0 * jnp.pi, dtype=work_dtype)
    log_lik_steps = -0.5 * (
        jnp.log(two_pi * innovation_vars) + (innovations**2) / innovation_vars
    )
    log_lik_steps = jnp.where(
        effective_observed, log_lik_steps, jnp.zeros_like(log_lik_steps)
    )
    mll = jnp.sum(log_lik_steps)
    return (filtered_means, filtered_covs, predicted_means), mll


def parallel_kalman_filter(
    sde: tp.Any,
    centred_targets: Float[Array, " N"],
    time_steps: Float[Array, " N"],
    is_observed: Bool[Array, " N"],
    sigma_eff: ScalarFloat | Float[Array, " N"],
) -> ScalarFloat:
    """Parallel associative-scan marginal log-likelihood."""
    _, mll = parallel_filter_forward(
        sde, centred_targets, time_steps, is_observed, sigma_eff
    )
    return mll


def _combine_smoother_pair(
    later: tuple[Array, Array, Array],
    earlier: tuple[Array, Array, Array],
) -> tuple[Array, Array, Array]:
    r"""Associative RTS smoother composition (Eq. 18) for ``reverse=True`` scan.

    In ``jax.lax.associative_scan(..., reverse=True)``, the first argument is
    the later element :math:`(E_j, g_j, L_j)` and the second argument is the
    earlier element :math:`(E_i, g_i, L_i)`.
    """
    E_j, g_j, L_j = later
    E_i, g_i, L_i = earlier
    E_ij = E_i @ E_j
    g_ij = E_i @ g_j + g_i
    L_ij = _symmetrise(E_i @ L_j @ E_i.T + L_i)
    return E_ij, g_ij, L_ij


def _combine_smoother_batch(later, earlier):
    """Vectorised smoother associative operator."""
    return jax.vmap(_combine_smoother_pair)(later, earlier)


def parallel_rts_smoother(
    sde: tp.Any,
    forward_outputs: tuple[
        Float[Array, "N D"], Float[Array, "N D D"], Float[Array, "N D"]
    ],
    time_steps: Float[Array, " N"],
    *,
    return_gains: bool = False,
):
    r"""Parallel associative-scan Rauch--Tung--Striebel smoother.

    Computes exact smoothed state means and covariances (and optionally the
    per-step smoother gains :math:`G_k`) in :math:`\mathcal{O}(\log N)`
    parallel span.

    When :math:`\Delta t_{k+1} = 0` (repeated timestamps), the smoother step
    reduces analytically to :math:`(G_k = I, g_k = 0, L_k = 0)` without
    inverting a singular predicted covariance.

    Args:
        sde: State-space :class:`~gpjax.state_space.sde.LinearSDE`.
        forward_outputs: Triple ``(filtered_means, filtered_covs, predicted_means)``
            from :func:`parallel_filter_forward`.
        time_steps: Inter-step deltas of shape ``(N,)``.
        return_gains: If ``True``, also return per-step smoother gains of shape
            ``(N - 1, D, D)``.

    Returns:
        tuple: ``(smoothed_means, smoothed_covs)``, or
            ``(smoothed_means, smoothed_covs, smoother_gains)`` when
            ``return_gains=True``.
    """
    filtered_means, filtered_covs, _predicted_means = forward_outputs
    num_steps, state_dim = filtered_means.shape
    dtype = filtered_means.dtype

    if num_steps == 1:
        if not return_gains:
            return filtered_means, filtered_covs
        empty_gains = jnp.zeros((0, state_dim, state_dim), dtype=dtype)
        return filtered_means, filtered_covs, empty_gains

    A_next_all, Q_next_all = _discretise_all(sde, time_steps[1:].astype(dtype), dtype)
    eye = jnp.eye(state_dim, dtype=dtype)
    zero_mat = jnp.zeros((state_dim, state_dim), dtype=dtype)
    zero_vec = jnp.zeros((state_dim,), dtype=dtype)

    def build_smoother_element(m_filt, P_filt, A_next, Q_next, dt_next):
        def zero_dt(_):
            return eye, zero_vec, zero_mat

        def positive_dt(_):
            P_pred = _symmetrise(A_next @ P_filt @ A_next.T + Q_next)
            # Solve P_pred @ G^T = A_next @ P_filt; add tiny ridge guard only if needed.
            G = jnp.linalg.solve(P_pred, A_next @ P_filt).T
            g = m_filt - G @ (A_next @ m_filt)
            # Joseph-form local covariance guarantees symmetry and PSD.
            I_minus_GA = eye - G @ A_next
            L = _symmetrise(I_minus_GA @ P_filt @ I_minus_GA.T + G @ Q_next @ G.T)
            return G, g, L

        return jax.lax.cond(dt_next == 0.0, zero_dt, positive_dt, operand=None)

    E_prefix, g_prefix, L_prefix = jax.vmap(build_smoother_element)(
        filtered_means[:-1],
        filtered_covs[:-1],
        A_next_all,
        Q_next_all,
        time_steps[1:].astype(dtype),
    )

    E_all = jnp.concatenate([E_prefix, zero_mat[None]], axis=0)
    g_all = jnp.concatenate([g_prefix, filtered_means[-1:]], axis=0)
    L_all = jnp.concatenate([L_prefix, filtered_covs[-1:]], axis=0)

    _, smoothed_means, smoothed_covs = jax.lax.associative_scan(
        _combine_smoother_batch, (E_all, g_all, L_all), reverse=True
    )

    if not return_gains:
        return smoothed_means, smoothed_covs
    return smoothed_means, smoothed_covs, E_prefix


__all__ = [
    "parallel_filter_forward",
    "parallel_kalman_filter",
    "parallel_rts_smoother",
]
