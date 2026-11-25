"""Oracle state fitting and gauge-fixed McLachlan tangent diagnostics."""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

def make_fidelity_objective(ansatz, target: np.ndarray):
    """Return a differentiable PennyLane objective for state fidelity."""
    target_pl = pnp.array(np.asarray(target, dtype=np.complex128), requires_grad=False)

    def objective(theta):
        state = ansatz.state_qnode(theta)
        overlap = qml.math.dot(qml.math.conj(target_pl), state)
        return 1.0 - qml.math.real(overlap * qml.math.conj(overlap))

    return objective


def fidelity(reference: np.ndarray, candidate: np.ndarray) -> float:
    overlap = np.vdot(reference, candidate)
    return float(np.clip(abs(overlap) ** 2, 0.0, 1.0))


def tangent_projection(ansatz, theta: np.ndarray, state: np.ndarray,
                       operator, target_state: np.ndarray | None = None,
                       rcond: float = 1e-10) -> dict:
    """Project normalized imaginary-time direction onto real, gauge-fixed tangent.

    PennyLane supplies the state and its parameter Jacobian. The classical
    sparse matrix is used only to form the exact target direction and least-
    squares diagnostics. Derivatives are projected horizontally to remove the
    unobservable global-phase direction before constructing the real metric.
    """
    phi = np.asarray(state, dtype=np.complex128)
    norm = np.linalg.norm(phi)
    if not np.isclose(norm, 1.0, atol=1e-8):
        raise ValueError(f"state must be normalized (norm={norm})")
    derivatives = np.asarray(ansatz.derivatives(theta), dtype=np.complex128)
    target = phi if target_state is None else np.asarray(target_state, dtype=np.complex128)
    target = target / np.linalg.norm(target)
    htarget = operator @ target
    energy = float(np.real(np.vdot(target, htarget)))
    direction = -(htarget - energy * target)
    direction_norm = float(np.linalg.norm(direction))
    overlap = derivatives.conj() @ phi
    horizontal = derivatives - overlap.conj()[:, None] * phi[None, :]

    metric = np.real(horizontal.conj() @ horizontal.T)
    force = np.real(horizontal.conj() @ (htarget - energy * target))
    metric = (metric + metric.T) / 2
    u, singular, vh = np.linalg.svd(metric, full_matrices=False)
    cutoff = rcond * singular[0] if singular.size else 0.0
    keep = singular > cutoff
    rank = int(np.count_nonzero(keep))
    coefficients = np.zeros_like(singular)
    coefficients[keep] = 1.0 / singular[keep]
    velocity = -(vh.T * coefficients) @ (u.T @ force)
    tangent = velocity @ horizontal
    residual = float(np.linalg.norm(direction - tangent))
    relative = residual / direction_norm if direction_norm > 0 else 0.0

    # Also expose the unprojected raw derivative fit as a gauge diagnostic.
    raw_metric = np.real(derivatives.conj() @ derivatives.T)
    raw_metric = (raw_metric + raw_metric.T) / 2
    raw_coeff, raw_singular, raw_vh = np.linalg.svd(raw_metric, full_matrices=False)
    raw_keep = raw_singular > (rcond * raw_singular[0] if raw_singular.size else 0.0)
    raw_inv = np.zeros_like(raw_singular)
    raw_inv[raw_keep] = 1.0 / raw_singular[raw_keep]
    raw_force = np.real(derivatives.conj() @ direction)
    raw_velocity = (raw_vh.T * raw_inv) @ (raw_coeff.T @ raw_force)
    raw_residual = float(np.linalg.norm(direction - raw_velocity @ derivatives))

    return {
        "energy": energy,
        "direction_norm": direction_norm,
        "relative_tangent_residual": relative,
        "absolute_tangent_residual": residual,
        "raw_unprojected_relative_residual": raw_residual / direction_norm if direction_norm else 0.0,
        "effective_rank": rank,
        "parameter_count": int(ansatz.n_parameters),
        "metric_condition_retained": float(singular[0] / singular[keep][-1]) if rank else float("inf"),
        "gauge_overlap_norm": float(np.linalg.norm(overlap)),
        "velocity_norm": float(np.linalg.norm(velocity)),
    }
