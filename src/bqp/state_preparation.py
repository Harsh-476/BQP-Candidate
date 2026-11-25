"""Classical amplitude normalization and state-vector comparison helpers.

Actual quantum-state preparation is performed by ``qml.StatePrep`` in the
PennyLane QNode implemented in :mod:`bqp.ansatz`.
"""
from __future__ import annotations

import numpy as np


def normalize_initial_amplitudes(vector: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Return normalized, unpadded input amplitudes, scale and required qubits.

    Padding and circuit initialization are delegated to PennyLane StatePrep.
    """
    vector = np.asarray(vector, dtype=np.complex128)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("vector must be a non-empty one-dimensional array")
    scale = float(np.linalg.norm(vector))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("vector must have a finite, non-zero norm")
    n_qubits = int(np.ceil(np.log2(vector.size))) if vector.size > 1 else 1
    return vector / scale, scale, n_qubits


def phase_aligned_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Euclidean state-vector error after removing arbitrary global phase."""
    overlap = np.vdot(reference, candidate)
    if abs(overlap) == 0:
        return float(np.linalg.norm(reference - candidate))
    return float(np.linalg.norm(reference - candidate * np.exp(-1j * np.angle(overlap))))
