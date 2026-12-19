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
r"""Block-observation and precision-site square-root Kalman filter and smoother.

Extends the scalar state-space filter in :mod:`gpjax.state_space.inference` to
vector-valued observations :math:`\mathbf{y}_k \in \mathbb{R}^{P}` and
general positive semi-definite natural-site updates
:math:`\exp(\boldsymbol{\lambda}_{1,k}^\top (H\mathbf{x}_k) - \tfrac{1}{2}
(H\mathbf{x}_k)^\top \boldsymbol{\Lambda}_{2,k} (H\mathbf{x}_k))`.

The precision-site update operates in whitened state coordinates
:math:`\mathbf{x} = \mathbf{m}^- + L^- \mathbf{w}`, where the precision matrix
:math:`M_k = I_D + (H L^-)^\top \boldsymbol{\Lambda}_{2,k} (H L^-) \succeq I_D`
is unconditionally positive definite — even when :math:`\boldsymbol{\Lambda}_{2,k}`
is zero or rank-deficient (for example, when fewer spatial locations are
observed at time :math:`t_k` than there are spatial inducing points).
"""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
from jaxtyping import Bool, Float

from gpjax.typing import Array, ScalarFloat


def _sign_normalise(R: Float[Array, "K K"]) -> Float[Array, "K K"]:
    """Flip row signs so the diagonal of ``R`` is non-negative without promotion."""
    row_signs = jnp.where(
        jnp.diag(R) < 0,
        jnp.asarray(-1.0, dtype=R.dtype),
        jnp.asarray(1.0, dtype=R.dtype),
    )
    return row_signs[:, None] * R


def _qr_sqrt_sum(*sqrt_factors: Array) -> Array:
    """Lower-triangular square root of a sum of outer products via QR."""
    pre_array = jnp.concatenate([factor.T for factor in sqrt_factors], axis=0)
    _, R = jnp.linalg.qr(pre_array, mode="reduced")
    return _sign_normalise(R).T


def _sqrt_predict(mean_prev, L_prev, transition_matrix, L_Q):
    """Square-root Kalman predict preserving ``L_prev`` dtype."""
    mean_pred = transition_matrix @ mean_prev
    L_pred = _qr_sqrt_sum(transition_matrix @ L_prev, L_Q)
    return mean_pred, L_pred


def _symmetrise(matrix: Float[Array, "D D"]) -> Float[Array, "D D"]:
    """Return ``0.5 * (matrix + matrix.T)``."""
    return 0.5 * (matrix + matrix.T)


def block_sqrt_update(
    mean_pred: Float[Array, " D"],
    L_pred: Float[Array, "D D"],
    observation: Float[Array, " P"],
    observation_matrix: Float[Array, "P D"],
    obs_noise_sqrt: Float[Array, "P P"],
) -> tuple[Float[Array, " D"], Float[Array, "D D"], ScalarFloat]:
    r"""Square-root Kalman update for a vector observation :math:`y \in \mathbb{R}^P`.

    Builds the block QR pre-array

    .. math::

        \begin{bmatrix}
            L_R^\top & 0_{P \times D} \\
            (H L_{\text{pred}})^\top & L_{\text{pred}}^\top
        \end{bmatrix}
        = Q \begin{bmatrix} R_{11} & R_{12} \\ 0 & R_{22} \end{bmatrix},

    where :math:`R_{11}^\top` is the lower Cholesky factor of the innovation
    covariance :math:`S = H P_{\text{pred}} H^\top + L_R L_R^\top`, the Kalman
    gain is :math:`K = R_{12}^\top R_{11}^{-\top}`, and
    :math:`L_{\text{upd}} = R_{22}^\top`.

    Args:
        mean_pred: Predicted state mean, shape ``(D,)``.
        L_pred: Lower-triangular square root of predicted covariance, ``(D, D)``.
        observation: Observation vector, shape ``(P,)``.
        observation_matrix: Linear observation operator ``H``, shape ``(P, D)``.
        obs_noise_sqrt: Lower-triangular square root of observation noise
            covariance ``L_R``, shape ``(P, P)``.

    Returns:
        tuple: ``(mean_updated, L_updated, log_likelihood_increment)``.
    """
    obs_dim = observation.shape[0]
    state_dim = L_pred.shape[0]
    dtype = L_pred.dtype

    H = observation_matrix.astype(dtype)
    L_R = obs_noise_sqrt.astype(dtype)
    y = observation.astype(dtype)

    top_block = jnp.concatenate(
        [L_R.T, jnp.zeros((obs_dim, state_dim), dtype=dtype)], axis=1
    )
    bottom_block = jnp.concatenate([(H @ L_pred).T, L_pred.T], axis=1)
    pre_array = jnp.concatenate([top_block, bottom_block], axis=0)

    _, R = jnp.linalg.qr(pre_array, mode="reduced")
    R = _sign_normalise(R)

    R_11 = R[:obs_dim, :obs_dim]
    R_12 = R[:obs_dim, obs_dim:]
    R_22 = R[obs_dim:, obs_dim:]

    # K^T = R_11^{-1} R_12  =>  K = (R_11^{-1} R_12)^T.
    gain_T = jax.scipy.linalg.solve_triangular(R_11, R_12, lower=False)
    kalman_gain = gain_T.T
    L_updated = R_22.T

    innovation = y - H @ mean_pred
    mean_updated = mean_pred + kalman_gain @ innovation

    # Innovation log-likelihood: L_S = R_11^T is lower triangular.
    whitened_innov = jax.scipy.linalg.solve_triangular(R_11.T, innovation, lower=True)
    log_det_S = 2.0 * jnp.sum(jnp.log(jnp.diag(R_11)))
    two_pi = jnp.asarray(2.0 * jnp.pi, dtype=dtype)
    log_lik = -0.5 * (
        obs_dim * jnp.log(two_pi) + log_det_S + jnp.sum(whitened_innov**2)
    )
    return mean_updated, L_updated, log_lik


def site_sqrt_update(
    mean_pred: Float[Array, " D"],
    L_pred: Float[Array, "D D"],
    site_vector: Float[Array, " P"],
    site_precision: Float[Array, "P P"],
    observation_matrix: Float[Array, "P D"],
) -> tuple[Float[Array, " D"], Float[Array, "D D"], ScalarFloat]:
    r"""Square-root Kalman update for a PSD Gaussian site :math:`(\lambda_1, \Lambda_2)`.

    Assimilates the unnormalised Gaussian factor

    .. math::

        t(H\mathbf{x}) = \exp\!\left(
            \boldsymbol{\lambda}_1^\top (H\mathbf{x})
            - \tfrac{1}{2} (H\mathbf{x})^\top \boldsymbol{\Lambda}_2 (H\mathbf{x})
        \right),
        \qquad \boldsymbol{\Lambda}_2 \succeq 0,

    in whitened coordinates :math:`\mathbf{x} = \mathbf{m}^- + L^- \mathbf{w}`
    so that :math:`M = I_D + (H L^-)^\top \boldsymbol{\Lambda}_2 (H L^-) \succeq I_D`
    is unconditionally invertible for zero, rank-deficient, or full-rank sites.

    Args:
        mean_pred: Predicted state mean, shape ``(D,)``.
        L_pred: Lower-triangular predicted covariance square root, ``(D, D)``.
        site_vector: Natural linear site :math:`\boldsymbol{\lambda}_1`, shape ``(P,)``.
        site_precision: Symmetric PSD precision site :math:`\boldsymbol{\Lambda}_2`,
            shape ``(P, P)``.
        observation_matrix: Linear observation operator ``H``, shape ``(P, D)``.

    Returns:
        tuple: ``(mean_updated, L_updated, log_normaliser_increment)`` where
            ``log_normaliser_increment`` is
            :math:`\log \mathbb{E}_{\mathcal{N}(\mathbf{m}^-, P^-)}[t(H\mathbf{x})]`.
    """
    state_dim = L_pred.shape[0]
    dtype = L_pred.dtype

    H = observation_matrix.astype(dtype)
    lam1 = site_vector.astype(dtype)
    lam2 = _symmetrise(site_precision.astype(dtype))

    B = H @ L_pred  # (P, D)
    f_pred = H @ mean_pred  # (P,)

    # Constant, linear, and quadratic terms in whitened coordinates w.
    c = jnp.dot(lam1, f_pred) - 0.5 * jnp.dot(f_pred, lam2 @ f_pred)
    g = B.T @ (lam1 - lam2 @ f_pred)
    M = _symmetrise(jnp.eye(state_dim, dtype=dtype) + B.T @ lam2 @ B)

    L_M = jnp.linalg.cholesky(M)
    # Solve L_M @ z = g  and  L_M^T @ m_w = z.
    z = jax.scipy.linalg.solve_triangular(L_M, g, lower=True)
    m_w = jax.scipy.linalg.solve_triangular(L_M.T, z, lower=False)
    mean_updated = mean_pred + L_pred @ m_w

    # L_updated L_updated^T = L_pred M^{-1} L_pred^T = (L_pred L_M^{-T})(...)^T.
    # Solve L_M @ U = L_pred^T => U^T = L_pred L_M^{-T}.
    U = jax.scipy.linalg.solve_triangular(L_M, L_pred.T, lower=True)
    L_updated = _qr_sqrt_sum(U.T)

    log_z_inc = c + 0.5 * jnp.sum(z**2) - jnp.sum(jnp.log(jnp.diag(L_M)))
    return mean_updated, L_updated, log_z_inc


def block_filter_forward(
    sde: tp.Any,
    centred_targets: Float[Array, "N P"],
    time_steps: Float[Array, " N"],
    is_observed: Bool[Array, " N"],
    obs_noise_sqrts: Float[Array, "P P"] | Float[Array, "N P P"],
) -> tuple[
    tuple[Float[Array, "N D"], Float[Array, "N D D"], Float[Array, "N D"]],
    ScalarFloat,
]:
    """Forward block-observation square-root Kalman filter.

    Accepts either a shared ``(P, P)`` noise square root or a per-step
    ``(N, P, P)`` sequence of noise square roots.
    """
    num_steps = int(time_steps.shape[0])
    noise_arr = jnp.asarray(obs_noise_sqrts)
    if noise_arr.ndim == 2:
        noise_seq = jnp.broadcast_to(
            noise_arr[None], (num_steps, noise_arr.shape[0], noise_arr.shape[1])
        )
    elif noise_arr.ndim == 3:
        if noise_arr.shape[0] != num_steps:
            raise ValueError(
                f"Per-step obs_noise_sqrts must have leading dim {num_steps}, "
                f"got shape {noise_arr.shape}."
            )
        noise_seq = noise_arr
    else:
        raise ValueError(
            f"obs_noise_sqrts must be 2-D or 3-D, got shape {noise_arr.shape}."
        )

    work_dtype = jnp.result_type(
        sde.stationary_state_cov_sqrt.dtype,
        sde.observation_matrix.dtype,
        centred_targets.dtype,
        noise_seq.dtype,
    )
    L_init = sde.stationary_state_cov_sqrt.astype(work_dtype)
    mean_init = jnp.zeros(sde.state_dim, dtype=work_dtype)
    H = sde.observation_matrix.astype(work_dtype)

    def step(carry, scan_input):
        mean_prev, L_prev = carry
        dt, y_k, obs_flag, L_R_k = scan_input
        A_k, L_Q_k = sde.discretise(dt)
        mean_pred, L_pred = _sqrt_predict(
            mean_prev, L_prev, A_k.astype(work_dtype), L_Q_k.astype(work_dtype)
        )

        def do_update(args):
            mean, L = args
            return block_sqrt_update(mean, L, y_k, H, L_R_k)

        def skip_update(args):
            mean, L = args
            return mean, L, jnp.asarray(0.0, dtype=work_dtype)

        mean_upd, L_upd, ll_inc = jax.lax.cond(
            obs_flag, do_update, skip_update, (mean_pred, L_pred)
        )
        return (mean_upd, L_upd), (mean_upd, L_upd, mean_pred, ll_inc)

    scan_inputs = (
        time_steps.astype(work_dtype),
        centred_targets.astype(work_dtype),
        jnp.asarray(is_observed, dtype=bool),
        noise_seq.astype(work_dtype),
    )
    _, (means_upd, Ls_upd, means_pred, ll_incs) = jax.lax.scan(
        step, (mean_init, L_init), scan_inputs
    )
    return (means_upd, Ls_upd, means_pred), jnp.sum(ll_incs)


def site_filter_forward(
    sde: tp.Any,
    site_vectors: Float[Array, "N P"],
    site_precisions: Float[Array, "N P P"],
    time_steps: Float[Array, " N"],
) -> tuple[
    tuple[Float[Array, "N D"], Float[Array, "N D D"], Float[Array, "N D"]],
    ScalarFloat,
]:
    r"""Forward square-root Kalman filter assimilating PSD precision sites.

    Runs :func:`site_sqrt_update` at every step, returning the filtered
    trajectory and the exact total log normalising constant :math:`\log Z_q`.
    Zero or rank-deficient sites require no masking branch because
    :math:`I_D + (H L^-)^\top \Lambda_2 (H L^-) \succeq I_D` is always
    invertible.
    """
    work_dtype = jnp.result_type(
        sde.stationary_state_cov_sqrt.dtype,
        sde.observation_matrix.dtype,
        site_vectors.dtype,
        site_precisions.dtype,
    )
    L_init = sde.stationary_state_cov_sqrt.astype(work_dtype)
    mean_init = jnp.zeros(sde.state_dim, dtype=work_dtype)
    H = sde.observation_matrix.astype(work_dtype)

    def step(carry, scan_input):
        mean_prev, L_prev = carry
        dt, lam1_k, lam2_k = scan_input
        A_k, L_Q_k = sde.discretise(dt)
        mean_pred, L_pred = _sqrt_predict(
            mean_prev, L_prev, A_k.astype(work_dtype), L_Q_k.astype(work_dtype)
        )
        mean_upd, L_upd, log_z_inc = site_sqrt_update(
            mean_pred, L_pred, lam1_k, lam2_k, H
        )
        return (mean_upd, L_upd), (mean_upd, L_upd, mean_pred, log_z_inc)

    scan_inputs = (
        time_steps.astype(work_dtype),
        site_vectors.astype(work_dtype),
        site_precisions.astype(work_dtype),
    )
    _, (means_upd, Ls_upd, means_pred, log_z_incs) = jax.lax.scan(
        step, (mean_init, L_init), scan_inputs
    )
    return (means_upd, Ls_upd, means_pred), jnp.sum(log_z_incs)


def block_rts_smoother(
    sde: tp.Any,
    forward_outputs: tuple[
        Float[Array, "N D"], Float[Array, "N D D"], Float[Array, "N D"]
    ],
    time_steps: Float[Array, " N"],
    *,
    return_gains: bool = False,
):
    """Square-root RTS smoother for block-observation and site filters.

    Runs the Park--Kailath QR pre-array backward recursion preserving the
    input dtype across both float32 and float64, with an explicit ``N == 1``
    fast path.
    """
    means_updated, Ls_updated, means_predicted = forward_outputs
    num_steps, state_dim = means_updated.shape
    dtype = Ls_updated.dtype

    if num_steps == 1:
        if not return_gains:
            return means_updated, Ls_updated
        empty_gains = jnp.zeros((0, state_dim, state_dim), dtype=dtype)
        return means_updated, Ls_updated, empty_gains

    zero_block = jnp.zeros((state_dim, state_dim), dtype=dtype)

    def backward_step(carry, scan_input):
        mean_smoothed_next, L_smoothed_next = carry
        mean_filtered, L_filtered, mean_predicted_next, time_step_next = scan_input

        transition_matrix_next, L_Q_next = sde.discretise(time_step_next)
        transition_matrix_next = transition_matrix_next.astype(dtype)
        L_Q_next = L_Q_next.astype(dtype)

        top_block = jnp.concatenate([L_Q_next.T, zero_block], axis=1)
        bottom_block = jnp.concatenate(
            [(transition_matrix_next @ L_filtered).T, L_filtered.T], axis=1
        )
        pre_array = jnp.concatenate([top_block, bottom_block], axis=0)
        _, R = jnp.linalg.qr(pre_array, mode="reduced")
        R = _sign_normalise(R)

        R_predicted = R[:state_dim, :state_dim]
        R_cross = R[:state_dim, state_dim:]
        R_virtual = R[state_dim:, state_dim:]

        gain_transpose = jax.scipy.linalg.solve_triangular(
            R_predicted, R_cross, lower=False
        )
        smoother_gain = gain_transpose.T
        L_virtual = R_virtual.T

        mean_smoothed = mean_filtered + smoother_gain @ (
            mean_smoothed_next - mean_predicted_next
        )
        L_smoothed = _qr_sqrt_sum(smoother_gain @ L_smoothed_next, L_virtual)
        return (mean_smoothed, L_smoothed), (mean_smoothed, L_smoothed, smoother_gain)

    init_carry = (means_updated[-1], Ls_updated[-1])
    backward_inputs = (
        means_updated[:-1],
        Ls_updated[:-1],
        means_predicted[1:],
        time_steps[1:].astype(dtype),
    )
    backward_inputs_reversed = tuple(jnp.flip(arr, axis=0) for arr in backward_inputs)
    _, (smoothed_means_rev, smoothed_Ls_rev, smoother_gains_rev) = jax.lax.scan(
        backward_step, init_carry, backward_inputs_reversed
    )

    smoothed_means = jnp.concatenate(
        [jnp.flip(smoothed_means_rev, axis=0), means_updated[-1:]], axis=0
    )
    smoothed_Ls = jnp.concatenate(
        [jnp.flip(smoothed_Ls_rev, axis=0), Ls_updated[-1:]], axis=0
    )
    if not return_gains:
        return smoothed_means, smoothed_Ls
    return smoothed_means, smoothed_Ls, jnp.flip(smoother_gains_rev, axis=0)


__all__ = [
    "block_filter_forward",
    "block_rts_smoother",
    "block_sqrt_update",
    "site_filter_forward",
    "site_sqrt_update",
]
