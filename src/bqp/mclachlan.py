"""McLachlan metric, force, and diagnostic linear solvers."""
from __future__ import annotations

import numpy as np


def metric_and_force(state: np.ndarray, derivatives: np.ndarray, energy: float,
                     energy_gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct McLachlan A,C from PennyLane QNode outputs.

    ``state`` and ``derivatives`` are returned by the PennyLane state QNode and
    its Autograd Jacobian. The energy and its derivative come from PennyLane's
    sparse-Hamiltonian expectation QNode and parameter-shift gradient.
    """
    state = np.asarray(state, dtype=np.complex128)
    derivatives = np.asarray(derivatives, dtype=np.complex128)
    energy = float(np.real(energy))
    energy_gradient = np.asarray(energy_gradient, dtype=float)
    tangent_overlap = derivatives.conj() @ state
    gram = derivatives.conj() @ derivatives.T
    metric = np.real(gram - np.outer(tangent_overlap, tangent_overlap.conj()))
    # For a normalized circuit state, d<E>/dtheta_i=2 Re<d_i|S|phi>.
    # The projected gauge correction is retained explicitly for numerical
    # accuracy, using Re<d_i|phi> from the PennyLane state Jacobian.
    force = 0.5 * energy_gradient - np.real(tangent_overlap) * energy
    return (metric + metric.T) / 2, force, energy


def solve_metric(metric: np.ndarray, force: np.ndarray, method: str = "truncated_svd",
                 rcond: float = 1e-10, regularization: float = 1e-8) -> tuple[np.ndarray, dict]:
    """Solve A x=-C and expose rank, conditioning, residual and regularization."""
    a = np.asarray(metric, dtype=float)
    b = -np.asarray(force, dtype=float)
    u, singular, vh = np.linalg.svd(a, full_matrices=False)
    cutoff = rcond * singular[0] if singular.size else 0.0
    keep = singular > cutoff
    rank = int(np.count_nonzero(keep))
    condition = float(singular[0] / singular[-1]) if singular.size and singular[-1] > 0 else float("inf")
    reg_used = 0.0
    if method == "direct":
        try:
            solution = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            solution = np.linalg.pinv(a, rcond=rcond) @ b
    elif method == "svd":
        inv = np.zeros_like(singular)
        inv[keep] = 1 / singular[keep]
        solution = (vh.T * inv) @ (u.T @ b)
    elif method == "truncated_svd":
        inv = np.zeros_like(singular)
        inv[keep] = 1 / singular[keep]
        solution = (vh.T * inv) @ (u.T @ b)
    elif method == "tikhonov":
        reg_used = float(regularization)
        solution = (vh.T * (singular / (singular**2 + reg_used**2))) @ (u.T @ b)
    else:
        raise ValueError("method must be direct, svd, truncated_svd, or tikhonov")
    residual = float(np.linalg.norm(a @ solution - b))
    diagnostics = {
        "singular_values": singular.tolist(), "rank": rank, "condition_number": condition,
        "regularization": reg_used, "residual": residual,
        "update_norm": float(np.linalg.norm(solution)), "solver": method,
    }
    return solution, diagnostics
