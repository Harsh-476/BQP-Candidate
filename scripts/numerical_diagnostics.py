"""Focused time-step and implicit-Euler refinement diagnostics."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import X_SRC, quantities
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.alternatives import evolve_implicit_euler
from bqp.integrator import evolve_vqite
from bqp.state_preparation import normalize_initial_amplitudes
from bqp.operator_representation import decompose_mesh_operator
from bqp.state_preparation import phase_aligned_error
from bqp.expressibility import fidelity


def main() -> None:
    rows = []
    for beta in (0.0, 0.2):
        X, tri = build_mesh(beta, 8, 16)
        _, m, S = build_operators(X, tri)
        _, psi0 = initial_state(X, m)
        exact = expm_multiply(-S, psi0)
        exact_phi = exact / np.linalg.norm(exact)
        rh, rn = quantities(X, m, psi0, exact)
        for dt in (.1, .05, .025, .0125):
            alt = evolve_implicit_euler(S, psi0, X, m, X_SRC, 1.0, dt)
            rows.append({"method": "implicit_euler", "beta": beta, "mesh": "8x16",
                         "depth": "", "dt": dt, "target_s": 1.0,
                         "heat_abs_error": abs(alt["heat_fraction"][-1] - rh),
                         "norm_abs_error": abs(alt["norm_retention"][-1] - rn),
                         "runtime_seconds": alt["runtime_seconds"],
                         "fidelity_to_exact": fidelity(exact_phi, alt["states"][-1] / np.linalg.norm(alt["states"][-1])),
                         "state_aligned_error_to_exact": phase_aligned_error(exact_phi, alt["states"][-1] / np.linalg.norm(alt["states"][-1]))})
        phi0, _, _ = normalize_initial_amplitudes(psi0)
        pauli_h, decomposition = decompose_mesh_operator(S, phi0, int(np.ceil(np.log2(len(psi0)))))
        for depth, step_sizes in ((1, (.05, .025, .01)), (2, (.05, .025))):
            ansatz = HardwareEfficientAnsatz(
                phi0, depth, S, hamiltonian=None, energy_diff_method="parameter-shift")
            for dt in step_sizes:
                vq = evolve_vqite(ansatz, np.zeros(ansatz.n_parameters), X, m, X_SRC, 1.0, dt)
                rows.append({"method": f"vqite_depth{depth}", "beta": beta, "mesh": "8x16",
                             "depth": depth, "dt": dt, "target_s": 1.0,
                             "heat_abs_error": abs(vq["heat_fraction"][-1] - rh),
                             "norm_abs_error": abs(vq["norm_retention"][-1] - rn),
                             "runtime_seconds": vq["runtime_seconds"],
                             "fidelity_to_exact": fidelity(exact_phi, vq["states"][-1]),
                             "state_aligned_error_to_exact": phase_aligned_error(exact_phi, vq["states"][-1])})
    out = ROOT / "results" / "data" / "timestep_diagnostics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
