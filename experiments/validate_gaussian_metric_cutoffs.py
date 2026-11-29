"""SVD cutoff sensitivity for the reused Gaussian Ansatz 1 initial states."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.mclachlan import solve_metric
from bqp.state_preparation import normalize_initial_amplitudes


def main() -> None:
    rows = []
    for beta in (0.0, 0.2):
        for nt, nphi in ((8, 16), (16, 32)):
            xyz, tri = build_mesh(beta, nt, nphi)
            _, mass, operator = build_operators(xyz, tri)
            _, psi = initial_state(xyz, mass)
            phi, _, _ = normalize_initial_amplitudes(psi)
            energy = float(np.real(np.vdot(phi, operator @ phi)))
            target = -(operator @ phi - energy * phi)
            for depth in (1, 2):
                ansatz = HardwareEfficientAnsatz(phi, depth, operator, seed=7)
                theta = np.zeros(ansatz.n_parameters)
                state = ansatz.state(theta)
                derivatives = ansatz.derivatives(theta)
                overlap = derivatives.conj() @ state
                horizontal_derivatives = derivatives - overlap.conj()[:, None] * state[None, :]
                metric = np.real(horizontal_derivatives.conj() @ horizontal_derivatives.T)
                metric = (metric + metric.T) / 2
                force = np.real(horizontal_derivatives.conj() @ (operator @ state))
                for rcond in (1e-8, 1e-10, 1e-12):
                    velocity, info = solve_metric(metric, force, "truncated_svd", rcond, 1e-8)
                    projected = velocity @ horizontal_derivatives
                    rows.append({
                        "ansatz": "ansatz1_hardware_efficient", "beta": beta,
                        "n_theta": nt, "n_phi": nphi, "depth": depth,
                        "rcond": rcond, "retained_rank": info["rank"],
                        "parameter_velocity_norm": float(np.linalg.norm(velocity)),
                        "tangent_projection_error": float(np.linalg.norm(target - projected) / np.linalg.norm(target)),
                        "linear_system_absolute_residual": float(np.linalg.norm(metric @ velocity - force)),
                        "singular_values": str(np.linalg.svd(metric, compute_uv=False).tolist()),
                    })

    path = ROOT / "results" / "data" / "ansatz1_gaussian_cutoff_sensitivity.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} Gaussian cutoff rows to {path}")


if __name__ == "__main__":
    main()
