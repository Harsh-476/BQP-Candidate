"""Run reproducible VQITE, matrix-exponential, and implicit-Euler experiments."""
from __future__ import annotations

import csv
import json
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
from bqp.state_preparation import amplitude_encode, phase_aligned_error


OUT = ROOT / "results"
DATA = OUT / "data"
DEPTHS = (1, 2)
DT = 0.05
TARGETS = (0.1, 1.0)
MESHES = ((8, 16), (16, 32))


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for beta in (0.0, 0.2):
        for nt, np_ in MESHES:
            X, tri = build_mesh(beta, nt, np_)
            W, m, S = build_operators(X, tri)
            u0, psi0 = initial_state(X, m)
            phi0, scale, nq = amplitude_encode(psi0)
            assert np.allclose(phi0[:len(psi0)], psi0 / scale)
            for depth in DEPTHS:
                ansatz = HardwareEfficientAnsatz(phi0, depth)
                result = evolve_vqite(ansatz, S, np.zeros(ansatz.n_parameters), X, m,
                                      X_SRC, 1.0, DT)
                classical_states = [expm_multiply(-float(t) * S, psi0) for t in result["times"]]
                classical_metrics = [quantities(X, m, psi0, v) for v in classical_states]
                implicit = evolve_implicit_euler(S, psi0, X, m, X_SRC, 1.0, DT)
                np.savez_compressed(DATA / f"trajectory_b{beta:g}_{nt}x{np_}_d{depth}.npz",
                                    times=result["times"], vqite_states=result["states"],
                                    classical_states=np.asarray(classical_states),
                                    vqite_energy=result["energies"],
                                    vqite_heat=result["heat_fraction"],
                                    vqite_heat_imag=result["heat_fraction_imag"],
                                    vqite_norm=result["norm_retention"],
                                    classical_heat=np.asarray(classical_metrics)[:, 0],
                                    classical_norm=np.asarray(classical_metrics)[:, 1],
                                    metric_condition=np.asarray([d["condition_number"] for d in result["diagnostics"]]),
                                    metric_residual=np.asarray([d["residual"] for d in result["diagnostics"]]),
                                    implicit_states=implicit["states"],
                                    implicit_heat=implicit["heat_fraction"],
                                    implicit_norm=implicit["norm_retention"])
                for target in TARGETS:
                    index = int(round(target / DT))
                    vref_h, vref_n = classical_metrics[index]
                    vh, vn = float(result["heat_fraction"][index]), float(result["norm_retention"][index])
                    ih, inn = float(implicit["heat_fraction"][index]), float(implicit["norm_retention"][index])
                    diag = result["diagnostics"][:index]
                    rows.append({
                        "beta": beta, "n_theta": nt, "n_phi": np_, "vertices": len(X),
                        "qubits": nq, "depth": depth, "parameters": ansatz.n_parameters,
                        "dt": DT, "steps_to_target": index, "target_s": target,
                        "vqite_heat": vh, "reference_heat": vref_h,
                        "vqite_heat_abs_error": abs(vh-vref_h),
                        "vqite_heat_rel_error": abs(vh-vref_h)/abs(vref_h),
                        "vqite_heat_imag_abs": abs(float(result["heat_fraction_imag"][index])),
                        "vqite_norm_retention": vn, "reference_norm_retention": vref_n,
                        "vqite_norm_abs_error": abs(vn-vref_n),
                        "vqite_norm_rel_error": abs(vn-vref_n)/abs(vref_n),
                        "statevector_global_phase_aligned_error": phase_aligned_error(
                            classical_states[index]/np.linalg.norm(classical_states[index]),
                            result["states"][index]),
                        "vqite_runtime_seconds": result["runtime_seconds"],
                        "metric_solver": "truncated_svd",
                        "statevector_circuit_evaluations": (index+1)*(1+2*ansatz.n_parameters),
                        "max_mclachlan_residual": max((d["residual"] for d in diag), default=0.0),
                        "max_metric_condition": max((d["condition_number"] for d in diag), default=0.0),
                        "min_metric_rank": min((d["rank"] for d in diag), default=0),
                        "regularization": 0.0,
                        "alternative": "implicit_euler",
                        "implicit_heat": ih, "implicit_heat_abs_error": abs(ih-vref_h),
                        "implicit_norm_retention": inn,
                        "implicit_norm_abs_error": abs(inn-vref_n),
                        "implicit_runtime_seconds": implicit["runtime_seconds"],
                    })
    path = DATA / "experiment_summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"dt": DT, "depths": DEPTHS, "meshes": MESHES, "targets": TARGETS,
                "method": "explicit-Euler McLachlan VQITE; truncated-SVD metric solver",
                "alternative": "implicit Euler on unnormalized state, sparse direct solves",
                "simulator": "NumPy exact statevector; amplitude preparation cost excluded"}
    (DATA / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {len(rows)} rows to {path}")
    for row in rows:
        print(row["beta"], f'{row["n_theta"]}x{row["n_phi"]}', row["depth"], row["target_s"],
              f'heat_abs={row["vqite_heat_abs_error"]:.4g}',
              f'norm_abs={row["vqite_norm_abs_error"]:.4g}',
              f'cond={row["max_metric_condition"]:.3g}')


if __name__ == "__main__":
    main()
