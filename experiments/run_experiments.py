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
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error
from bqp.operator_representation import decompose_mesh_operator


OUT = ROOT / "results"
DATA = OUT / "data"
DEPTHS = (1, 2)
DT = 0.05
TARGETS = (0.1, 1.0)
MESHES = ((8, 16), (16, 32))


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    decomposition_rows = []
    for beta in (0.0, 0.2):
        for nt, np_ in MESHES:
            X, tri = build_mesh(beta, nt, np_)
            W, m, S = build_operators(X, tri)
            u0, psi0 = initial_state(X, m)
            phi0, scale, nq = normalize_initial_amplitudes(psi0)
            assert np.allclose(phi0[:len(psi0)], psi0 / scale)
            pauli_hamiltonian, decomposition = decompose_mesh_operator(S, phi0, nq)
            # The decomposition is retained for measurement-cost diagnostics,
            # while the production VQITE QNode uses sparse S for scalable exact
            # simulator expectations across every supplied mesh.
            selected_hamiltonian = None
            energy_diff_method = "parameter-shift"
            decomposition["vqite_hamiltonian_representation"] = "PennyLane SparseHamiltonian"
            decomposition["vqite_energy_diff_method"] = energy_diff_method
            decomposition.update({"beta": beta, "n_theta": nt, "n_phi": np_})
            decomposition_rows.append(decomposition)
            for depth in DEPTHS:
                ansatz = HardwareEfficientAnsatz(
                    phi0, depth, S, hamiltonian=selected_hamiltonian,
                    energy_diff_method=energy_diff_method)
                resources = ansatz.circuit_resources()
                result = evolve_vqite(ansatz, np.zeros(ansatz.n_parameters), X, m,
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
                        "classical_initial_state_norm": scale,
                        "qubits": nq, "depth": depth, "parameters": ansatz.n_parameters,
                        "logical_circuit_depth": resources["logical_gate_depth"],
                        "pennylane_resource_depth_including_stateprep": resources["pennylane_resource_depth_including_stateprep"],
                        "circuit_gate_count": resources["gate_count_excluding_stateprep"],
                        "hamiltonian_pauli_terms": decomposition["pauli_terms"],
                        "stateprep_cost_included": False,
                        "hamiltonian_representation": ansatz.hamiltonian_representation,
                        "dt": DT, "steps_to_target": index, "target_s": target,
                        "vqite_heat": vh, "reference_heat": vref_h,
                        "vqite_heat_abs_error": abs(vh-vref_h),
                        "vqite_heat_rel_error": abs(vh-vref_h)/abs(vref_h),
                        "vqite_heat_imag_abs": abs(float(result["heat_fraction_imag"][index])),
                        "vqite_norm_retention": vn, "reference_norm_retention": vref_n,
                        "vqite_norm_abs_error": abs(vn-vref_n),
                        "vqite_norm_rel_error": abs(vn-vref_n)/abs(vref_n),
                        "pennylane_state_global_phase_aligned_error": phase_aligned_error(
                            classical_states[index]/np.linalg.norm(classical_states[index]),
                            result["states"][index]),
                        "vqite_runtime_seconds": result["runtime_seconds"],
                        "metric_solver": "truncated_svd",
                        "pennylane_device_executions": result["device_executions"],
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
        writer.writeheader(); writer.writerows(rows)
    decomp_path = DATA / "hamiltonian_decomposition.csv"
    with decomp_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(decomposition_rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(decomposition_rows)
    metadata = {"dt": DT, "depths": DEPTHS, "meshes": MESHES, "targets": TARGETS,
                "method": "explicit-Euler PennyLane McLachlan VQITE; truncated-SVD metric solver",
                "alternative": "implicit Euler on unnormalized state, sparse direct solves",
                "simulator": "PennyLane default.qubit; ideal qml.StatePrep synthesis cost excluded",
                "ansatz": "qml.RY, qml.RZ, qml.IsingZZ native PennyLane operations",
                "state_gradient": "PennyLane Autograd backprop on QNode state real/imag outputs",
                "energy_gradient": "PennyLane parameter-shift gradient of SparseHamiltonian expectation QNode; Pauli-sum expectation is independently compared",
                "state_preparation_gate_cost_included": False}
    (DATA / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {len(rows)} rows to {path}")
    print(f"wrote Pauli decomposition diagnostics to {decomp_path}")
    for row in rows:
        print(row["beta"], f'{row["n_theta"]}x{row["n_phi"]}', row["depth"], row["target_s"],
              f'heat_abs={row["vqite_heat_abs_error"]:.4g}',
              f'norm_abs={row["vqite_norm_abs_error"]:.4g}',
              f'cond={row["max_metric_condition"]:.3g}')


if __name__ == "__main__":
    main()
