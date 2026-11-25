"""Amplitude-vector preparation helpers for exact statevector experiments."""
from __future__ import annotations

import numpy as np


def amplitude_encode(vector: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Normalize and zero-pad a vector; return state, original norm, qubit count."""
    vector = np.asarray(vector, dtype=np.complex128)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("vector must be a non-empty one-dimensional array")
    scale = float(np.linalg.norm(vector))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("vector must have a finite, non-zero norm")
    n_qubits = int(np.ceil(np.log2(vector.size)))
    padded = np.zeros(1 << n_qubits, dtype=np.complex128)
    padded[: vector.size] = vector / scale
    return padded, scale, n_qubits


def phase_aligned_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Euclidean statevector error after removing arbitrary global phase."""
    overlap = np.vdot(reference, candidate)
    if abs(overlap) == 0:
        return float(np.linalg.norm(reference - candidate))
    return float(np.linalg.norm(reference - candidate * np.exp(-1j * np.angle(overlap))))
