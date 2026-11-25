"""Physical heat observables for normalized amplitude vectors."""
from __future__ import annotations

import numpy as np


def heat_fraction(xyz: np.ndarray, masses: np.ndarray, phi: np.ndarray,
                  source: np.ndarray, radius: float = 1.0) -> tuple[float, float]:
    near = np.linalg.norm(xyz - source, axis=1) <= radius
    root_m = np.sqrt(masses)
    denominator = np.sum(root_m * phi[: len(masses)])
    numerator = np.sum(root_m[near] * phi[: len(masses)][near])
    ratio = numerator / denominator
    return float(np.real(ratio)), float(np.imag(ratio))


def norm_retention_from_energies(times: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Trapezoidal physical norm retention from d log||psi||/ds=-<S>."""
    times = np.asarray(times, dtype=float)
    energies = np.asarray(energies, dtype=float)
    increments = .5 * (energies[1:] + energies[:-1]) * np.diff(times)
    return np.exp(-np.concatenate(([0.0], np.cumsum(increments))))
