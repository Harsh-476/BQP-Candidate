"""Explicit-Euler variational imaginary-time integrator."""
from __future__ import annotations

import time

import numpy as np
import pennylane as qml

from .mclachlan import metric_and_force, solve_metric
from .observables import heat_fraction, norm_retention_from_energies


def evolve_vqite(ansatz, initial_theta: np.ndarray, xyz: np.ndarray,
                 masses: np.ndarray, source: np.ndarray, target_time: float,
                 dt: float, solver: str = "truncated_svd", rcond: float = 1e-10,
                 regularization: float = 1e-8,
                 record_parameter_history: bool = False) -> dict:
    if target_time <= 0 or dt <= 0:
        raise ValueError("target_time and dt must be positive")
    steps = int(round(target_time / dt))
    if not np.isclose(steps * dt, target_time, rtol=0, atol=1e-12):
        raise ValueError("dt must divide target_time exactly")
    theta = np.asarray(initial_theta, dtype=float).copy()
    times = np.linspace(0.0, target_time, steps + 1)
    energies, fractions, imag_parts, states = [], [], [], []
    parameter_history = []
    diagnostics = []
    start = time.perf_counter()
    tracker = qml.Tracker(ansatz.device)
    with tracker:
        for k, t in enumerate(times):
            if record_parameter_history:
                parameter_history.append(theta.copy())
            state = ansatz.state(theta)
            deriv = ansatz.derivatives(theta)
            energy = ansatz.energy(theta)
            energy_gradient = ansatz.energy_gradient(theta)
            metric, force, energy = metric_and_force(state, deriv, energy, energy_gradient)
            hf, imag = heat_fraction(xyz, masses, state, source)
            states.append(state)
            energies.append(energy)
            fractions.append(hf)
            imag_parts.append(imag)
            if k < steps:
                velocity, diag = solve_metric(metric, force, solver, rcond, regularization)
                diag["time"] = float(t)
                diagnostics.append(diag)
                theta = theta + dt * velocity
    runtime = time.perf_counter() - start
    energies = np.asarray(energies)
    return {
        "times": times, "states": np.asarray(states), "energies": energies,
        "heat_fraction": np.asarray(fractions), "heat_fraction_imag": np.asarray(imag_parts),
        "norm_retention": norm_retention_from_energies(times, energies),
        "diagnostics": diagnostics, "runtime_seconds": runtime,
        "device_executions": int(tracker.totals.get("executions", 0)),
        "final_parameters": theta, "n_steps": steps,
        "parameter_history": (np.asarray(parameter_history) if record_parameter_history else None),
    }
