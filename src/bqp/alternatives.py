"""Implicit-Euler alternative for the unnormalized semi-discrete heat equation."""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve

from .observables import heat_fraction


def evolve_implicit_euler(operator, psi0: np.ndarray, xyz: np.ndarray, masses: np.ndarray,
                         source: np.ndarray, target_time: float, dt: float) -> dict:
    steps = int(round(target_time / dt))
    if steps < 1 or not np.isclose(steps * dt, target_time, rtol=0, atol=1e-12):
        raise ValueError("dt must be positive and divide target_time exactly")
    matrix = eye(operator.shape[0], format="csc") + dt * operator.tocsc()
    psi = np.asarray(psi0, dtype=float).copy()
    states, fractions, retention = [psi.copy()], [], [1.0]
    hf, _ = heat_fraction(xyz, masses, psi / np.linalg.norm(psi), source)
    fractions.append(hf)
    start = time.perf_counter()
    for _ in range(steps):
        psi = spsolve(matrix, psi)
        states.append(psi.copy())
        phi = psi / np.linalg.norm(psi)
        hf, _ = heat_fraction(xyz, masses, phi, source)
        fractions.append(hf)
        retention.append(np.linalg.norm(psi) / np.linalg.norm(psi0))
    return {"times": np.linspace(0, target_time, steps + 1), "states": np.asarray(states),
            "heat_fraction": np.asarray(fractions), "norm_retention": np.asarray(retention),
            "runtime_seconds": time.perf_counter() - start, "n_steps": steps}
