"""Run and compare the Fourier-initialized shell heat experiment.

All Fourier artifacts are written below ``results/data/fourier`` and
``results/figures/fourier``. Circuit construction and optimization are reused
from the project's PennyLane implementation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import scipy
from scipy.sparse.linalg import expm_multiply

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from shell_mesh import build_mesh
from shell_operator import build_operators
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.expressibility import fidelity, make_fidelity_objective, tangent_projection
from bqp.fourier_initial import fourier_initial_condition
from bqp.integrator import evolve_vqite
from bqp.observables import heat_fraction
from shell_reference import X_SRC
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error
from oracle_expressibility import optimize_restart


DATA = ROOT / "results" / "data" / "fourier"
FIGURES = ROOT / "results" / "figures" / "fourier"
MESHES = ((8, 16), (16, 32))
BETAS = (0.0, 0.2)
DEPTHS = (1, 2)
ORACLE_DEPTHS = (1, 2, 3, 4)
TARGETS = (0.1, 1.0)
DT = 0.05
B, A, M_MODE, N_MODE = 1.0, 0.5, 2, 3
ORACLE_RESTARTS, ORACLE_MAX_ITERATIONS = 3, 200
HISTORICAL_FOURIER_DATA = ROOT / "results" / "data" / "fourier"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def weighted_mode_diagnostics(field: np.ndarray, masses: np.ndarray,
                              mode: np.ndarray) -> dict:
    """Project onto span{1, mode} by the lumped-mass inner product.

    The coefficients solve ``G c=b`` with ``G_ij=sum_k m_k f_i f_j``.
    Leakage is residual mass-weighted squared field norm divided by total
    mass-weighted squared field norm. This remains well-defined when the
    deformed mesh makes the constant and mode non-orthogonal.
    """
    field = np.asarray(field, dtype=np.complex128)
    masses = np.asarray(masses, dtype=float)
    basis = np.column_stack((np.ones_like(mode), mode))
    gram = basis.T @ (masses[:, None] * basis)
    rhs = basis.T @ (masses * field)
    coeff = np.linalg.lstsq(gram, rhs, rcond=1e-12)[0]
    residual = field - basis @ coeff
    total_energy = float(np.dot(masses, np.abs(field) ** 2))
    leakage_energy = float(np.dot(masses, np.abs(residual) ** 2))
    return {
        "constant_coefficient_real": float(np.real(coeff[0])),
        "constant_coefficient_imag": float(np.imag(coeff[0])),
        "fourier_mode_coefficient_real": float(np.real(coeff[1])),
        "fourier_mode_coefficient_imag": float(np.imag(coeff[1])),
        "surface_weighted_field_energy": total_energy,
        "modal_leakage_fraction": leakage_energy / total_energy if total_energy else 0.0,
        "modal_leakage_energy": leakage_energy,
    }


def compute_case(beta: float, nt: int, nphi: int, seed: int) -> tuple[dict, list[dict], list[dict], list[dict], list[dict]]:
    DATA.mkdir(parents=True, exist_ok=True)
    xyz, triangles = build_mesh(beta, nt, nphi)
    _, masses, operator = build_operators(xyz, triangles)
    theta, phi, u0 = fourier_initial_condition(nt, nphi, B, A, M_MODE, N_MODE)
    mode = np.cos(M_MODE * theta) * np.cos(N_MODE * phi)
    psi0 = np.sqrt(masses) * u0
    phi0, initial_scale, n_qubits = normalize_initial_amplitudes(psi0)
    if not np.allclose(psi0, np.sqrt(masses) * u0):
        raise AssertionError("Fourier symmetric state construction failed")

    started = time.perf_counter()
    vqite_rows, metric_rows, resource_rows, failures = [], [], [], []
    trajectory_payload = {}
    times = np.arange(round(1.0 / DT) + 1) * DT
    reuse_started = time.perf_counter()
    historical_path = HISTORICAL_FOURIER_DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
    historical_metadata_path = HISTORICAL_FOURIER_DATA / "run_metadata.json"
    reused_classical = False
    if historical_path.exists() and historical_metadata_path.exists():
        prior = json.loads(historical_metadata_path.read_text())
        prior_ok = (float(prior.get("B", np.nan)) == B and float(prior.get("A", np.nan)) == A
                    and int(prior.get("m", -1)) == M_MODE and int(prior.get("n", -1)) == N_MODE
                    and float(prior.get("dt", np.nan)) == DT)
        if prior_ok:
            with np.load(historical_path) as old:
                old_times = np.asarray(old["times"], dtype=float)
                old_exact = np.asarray(old["classical_states"], dtype=np.complex128)
                if (old_exact.shape == (len(times), len(psi0))
                        and np.allclose(old_times, times, atol=1e-13, rtol=0)
                        and np.allclose(old_exact[0], psi0, atol=1e-12, rtol=1e-12)):
                    exact_states = old_exact.copy()
                    reused_classical = True
    if not reused_classical:
        exact_states = np.asarray([expm_multiply(-float(t) * operator, psi0) for t in times])
    # Independently verify the saved semigroup states at requested endpoints.
    for target in TARGETS:
        idx = int(round(target / DT))
        check = expm_multiply(-float(target) * operator, psi0)
        if not np.allclose(exact_states[idx], check, atol=2e-12, rtol=2e-12):
            raise ValueError(f"historical Fourier reference mismatch at s={target:g}")
    exact_energy = np.real(np.einsum("ij,ij->i", exact_states.conj(), exact_states))
    classical_norm = np.linalg.norm(exact_states, axis=1) / initial_scale
    classical_runtime = time.perf_counter() - reuse_started
    trajectory_path = DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
    trajectory_payload["times"] = times
    trajectory_payload["classical_states"] = exact_states
    trajectory_payload["classical_norm_retention"] = classical_norm
    trajectory_payload["classical_surface_weighted_field_energy"] = exact_energy
    trajectory_payload["fourier_mode"] = mode
    trajectory_payload["masses"] = masses
    np.savez_compressed(trajectory_path, **trajectory_payload)

    for depth in DEPTHS:
        ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=seed)
        zero_parameter_state = ansatz.state(np.zeros(ansatz.n_parameters))
        zero_parameter_error = phase_aligned_error(phi0, zero_parameter_state)
        if zero_parameter_error > 1e-10:
            raise AssertionError(
                f"zero-parameter state does not preserve Fourier initial state at depth {depth}: "
                f"aligned error={zero_parameter_error:.3e}")
        resources = ansatz.circuit_resources()
        vqite_started = time.perf_counter()
        try:
            result = evolve_vqite(ansatz, np.zeros(ansatz.n_parameters), xyz, masses,
                                  X_SRC.copy(), 1.0, DT)
            if not np.all(np.isfinite(result["states"])):
                raise FloatingPointError("VQITE returned non-finite state amplitudes")
            failure_text = ""
        except Exception as exc:
            result = None
            failure_text = f"{type(exc).__name__}: {exc}"
            failures.append({"experiment": "vqite", "beta": beta, "n_theta": nt,
                             "n_phi": nphi, "depth": depth, "failure": failure_text})
        runtime = (result["runtime_seconds"] if result is not None
                   else time.perf_counter() - vqite_started)
        resource_rows.append({
            "method": "vqite", "beta": beta, "n_theta": nt, "n_phi": nphi,
            "depth": depth, "qubits": n_qubits, "parameters": ansatz.n_parameters,
            "logical_circuit_depth": resources["logical_gate_depth"],
            "pennylane_resource_depth": resources["pennylane_resource_depth_including_stateprep"],
            "gate_count_excluding_stateprep": resources["gate_count_excluding_stateprep"],
            "device_executions": result["device_executions"] if result is not None else 0,
            "simulator_runtime_seconds": runtime, "stateprep_cost_included": False,
            "zero_parameter_initial_state_aligned_error": zero_parameter_error,
            "status": "completed" if result is not None else "failed",
        })
        key = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}"
        if result is None:
            for target in TARGETS:
                vqite_rows.append({"beta": beta, "n_theta": nt, "n_phi": nphi,
                                   "target_s": target, "depth": depth,
                                   "parameters": ansatz.n_parameters, "status": "failed",
                                   "failure": failure_text})
            np.savez_compressed(trajectory_path, **trajectory_payload)
            continue
        for step, diagnostic in enumerate(result["diagnostics"]):
            metric_rows.append({
                "beta": beta, "n_theta": nt, "n_phi": nphi, "depth": depth,
                "step": step, "time_s": float(times[step]),
                "condition_number": diagnostic["condition_number"],
                "numerical_rank": diagnostic["rank"],
                "parameter_count": ansatz.n_parameters,
                "update_residual": diagnostic["residual"],
                "update_norm": diagnostic["update_norm"],
                "regularization": diagnostic["regularization"],
                "solver": diagnostic["solver"],
                "singular_values": json.dumps(diagnostic["singular_values"]),
            })
        v_norm = result["norm_retention"]
        v_physical_states = initial_scale * v_norm[:, None] * result["states"]
        v_energy = initial_scale**2 * v_norm**2
        exact_mode = [weighted_mode_diagnostics(
            state / np.sqrt(masses), masses, mode) for state in exact_states]
        v_mode = [weighted_mode_diagnostics(
            state / np.sqrt(masses), masses, mode) for state in v_physical_states]
        trajectory_payload[key + "_vqite"] = result["states"]
        trajectory_payload[key + "_vqite_physical"] = v_physical_states
        trajectory_payload[key + "_vqite_norm"] = v_norm
        trajectory_payload[key + "_vqite_energy"] = v_energy
        trajectory_payload[key + "_vqite_modal_leakage"] = np.asarray(
            [r["modal_leakage_fraction"] for r in v_mode])
        trajectory_payload[key + "_classical_modal_leakage"] = np.asarray(
            [r["modal_leakage_fraction"] for r in exact_mode])
        trajectory_payload[key + "_metric_condition"] = np.asarray(
            [d["condition_number"] for d in result["diagnostics"]])
        trajectory_payload[key + "_metric_residual"] = np.asarray(
            [d["residual"] for d in result["diagnostics"]])
        for target in TARGETS:
            idx = int(round(target / DT))
            exact = exact_states[idx]
            qexact = exact / np.linalg.norm(exact)
            vstate = result["states"][idx]
            qv = vstate / np.linalg.norm(vstate)
            exact_heat, exact_heat_imag = heat_fraction(xyz, masses, qexact, X_SRC)
            vqite_heat, vqite_heat_imag = heat_fraction(xyz, masses, qv, X_SRC)
            energy_v = v_energy[idx]
            mode_exact = weighted_mode_diagnostics(exact / np.sqrt(masses), masses, mode)
            mode_v = weighted_mode_diagnostics(
                v_physical_states[idx] / np.sqrt(masses), masses, mode)
            vqite_rows.append({
                "beta": beta, "n_theta": nt, "n_phi": nphi, "target_s": target,
                "depth": depth, "parameters": ansatz.n_parameters, "status": "completed",
                "qubits": n_qubits, "logical_circuit_depth": ansatz.logical_ansatz_depth,
                "pennylane_resource_depth": ansatz.circuit_resources()["pennylane_resource_depth_including_stateprep"],
                "gate_count_excluding_stateprep": ansatz.gate_count,
                "stateprep_cost_included": False,
                "runtime_seconds_to_s1": result["runtime_seconds"],
                "device_executions": result["device_executions"],
                "classical_initial_state_norm": initial_scale,
                "classical_norm_retention": classical_norm[idx],
                "vqite_norm_retention": v_norm[idx],
                "norm_retention_abs_error": abs(float(classical_norm[idx] - v_norm[idx])),
                "classical_surface_weighted_field_energy": exact_energy[idx],
                "vqite_surface_weighted_field_energy": energy_v,
                "vqite_fidelity_to_exact": fidelity(qexact, qv),
                "classical_heat_fraction": exact_heat,
                "classical_heat_fraction_imag": exact_heat_imag,
                "vqite_heat_fraction": vqite_heat,
                "vqite_heat_fraction_imag": vqite_heat_imag,
                "vqite_fidelity_to_initial": fidelity(phi0, qv),
                "initial_state_fidelity_to_exact": fidelity(phi0, qexact),
                "vqite_global_phase_aligned_error": phase_aligned_error(qexact, qv),
                "classical_fourier_mode_coefficient_real": mode_exact["fourier_mode_coefficient_real"],
                "vqite_fourier_mode_coefficient_real": mode_v["fourier_mode_coefficient_real"],
                "vqite_fourier_mode_coefficient_imag": mode_v["fourier_mode_coefficient_imag"],
                "classical_modal_leakage_fraction": mode_exact["modal_leakage_fraction"],
                "vqite_modal_leakage_fraction": mode_v["modal_leakage_fraction"],
                "metric_condition_number_max": max(d["condition_number"] for d in result["diagnostics"][:idx]),
                "max_mclachlan_residual": max(d["residual"] for d in result["diagnostics"][:idx]),
                "minimum_numerical_rank": min(d["rank"] for d in result["diagnostics"][:idx]),
                "maximum_metric_update_residual": max(d["residual"] for d in result["diagnostics"][:idx]),
                "failure": "",
            })
        np.savez_compressed(trajectory_path, **trajectory_payload)
        print(f"  Fourier VQITE beta={beta:g} mesh={nt}x{nphi} depth={depth} "
              f"status=completed runtime={runtime:.1f}s devices="
              f"{resource_rows[-1]['device_executions']}", flush=True)
    metadata = {
        "beta": beta, "n_theta": nt, "n_phi": nphi,
        "initial_condition": "B + A*cos(m*theta)*cos(n*phi)",
        "B": B, "A": A, "m": M_MODE, "n": N_MODE,
        "initial_state_norm": initial_scale,
        "qubits": n_qubits, "vertices": len(u0),
        "classical_runtime_seconds": classical_runtime,
        "classical_reference_reused": reused_classical,
        "total_case_runtime_seconds": time.perf_counter() - started,
    }
    return metadata, vqite_rows, metric_rows, resource_rows, failures


def run_oracles(restarts: int, max_iterations: int, base_seed: int,
                selected_cases: list[tuple[float, int, int]]) -> tuple[list[dict], list[dict], list[dict]]:
    summaries, restart_rows, tangents = [], [], []
    states, parameters = {}, {}
    for beta, nt, nphi in selected_cases:
        xyz, triangles = build_mesh(beta, nt, nphi)
        _, masses, operator = build_operators(xyz, triangles)
        theta, phi, u0 = fourier_initial_condition(nt, nphi, B, A, M_MODE, N_MODE)
        psi0 = np.sqrt(masses) * u0
        phi0, initial_scale, n_qubits = normalize_initial_amplitudes(psi0)
        trajectory_path = DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
        if trajectory_path.exists():
            with np.load(trajectory_path) as saved:
                saved_times = np.asarray(saved["times"], dtype=float)
                saved_states = np.asarray(saved["classical_states"], dtype=np.complex128)
        else:
            saved_times = np.empty(0)
            saved_states = np.empty((0, len(psi0)), dtype=np.complex128)
        for target_time in TARGETS:
            saved_index = int(round(target_time / DT))
            if (saved_states.shape[0] and saved_index < len(saved_times)
                    and np.isclose(saved_times[saved_index], target_time, atol=1e-13, rtol=0)):
                exact_unscaled = saved_states[saved_index].copy()
            else:
                exact_unscaled = expm_multiply(-target_time * operator, psi0)
            exact_norm = np.linalg.norm(exact_unscaled)
            exact = exact_unscaled / exact_norm
            exact = np.pad(exact, (0, (1 << n_qubits) - exact.size))
            for depth in ORACLE_DEPTHS:
                seed = base_seed + int(beta * 10000) + nt * 100 + int(target_time * 10) + depth * 1000
                ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=seed)
                outcomes = []
                for restart in range(restarts):
                    detail, fitted = optimize_restart(ansatz, exact, seed + restart,
                                                      restart, max_iterations)
                    detail.update({"beta": beta, "n_theta": nt, "n_phi": nphi,
                                   "target_s": target_time, "depth": depth,
                                   "parameters": ansatz.n_parameters})
                    restart_rows.append(detail)
                    if detail["success"] and fitted is not None:
                        outcomes.append((detail, fitted))
                key = f"b{beta:g}_{nt}x{nphi}_s{target_time:g}_d{depth}"
                if not outcomes:
                    summaries.append({"case_key": key, "beta": beta, "n_theta": nt,
                                      "n_phi": nphi, "target_s": target_time,
                                      "depth": depth, "parameters": ansatz.n_parameters,
                                      "restarts_successful": 0, "best_fidelity": float("nan")})
                    _checkpoint_oracle_progress(summaries, restart_rows, tangents, states, parameters)
                    continue
                best_result, best_theta = max(outcomes, key=lambda pair: pair[0]["fidelity"])
                fitted_state = ansatz.state(best_theta)
                exact_padded = exact
                exact_unpadded = exact[:len(psi0)]
                exact_unpadded = exact_unpadded / np.linalg.norm(exact_unpadded)
                tangent = tangent_projection(ansatz, best_theta, fitted_state,
                                             operator, target_state=exact_unpadded)
                field = fitted_state[:len(masses)] / np.sqrt(masses)
                mode = np.cos(M_MODE * theta) * np.cos(N_MODE * phi)
                modes = weighted_mode_diagnostics(field, masses, mode)
                row = {
                    "case_key": key, "beta": beta, "n_theta": nt, "n_phi": nphi,
                    "target_s": target_time, "depth": depth,
                    "parameters": ansatz.n_parameters,
                    "resource_depth": ansatz.circuit_resources(best_theta)["pennylane_resource_depth_including_stateprep"],
                    "restarts_requested": restarts, "restarts_successful": len(outcomes),
                    "restarts_failed": restarts - len(outcomes),
                    "restarts_converged": sum(bool(x[0]["converged"]) for x in outcomes),
                    "best_fidelity": best_result["fidelity"],
                    "best_random_restart_fidelity": best_result["fidelity"],
                    "best_source": "best of PennyLane random restarts",
                    "mean_successful_fidelity": float(np.mean([x[0]["fidelity"] for x in outcomes])),
                    "std_successful_fidelity": float(np.std([x[0]["fidelity"] for x in outcomes], ddof=1)) if len(outcomes) > 1 else 0.0,
                    "global_phase_aligned_error": phase_aligned_error(exact_padded, fitted_state),
                    "initial_state_fidelity_to_exact": fidelity(phi0, exact_padded),
                    "oracle_fidelity_to_initial": fidelity(phi0, fitted_state),
                    "best_iterations": best_result["iterations"],
                    "best_converged": best_result["converged"],
                    "total_runtime_seconds": sum(float(x[0]["runtime_seconds"]) for x in outcomes),
                    "device_executions": sum(int(x[0]["pennylane_device_executions"]) for x in outcomes),
                    "best_restart_runtime_seconds": float(best_result["runtime_seconds"]),
                    "initial_state_norm": initial_scale,
                    "target_norm_before_normalization": exact_norm,
                    "physical_norm_retention": exact_norm / initial_scale,
                    "surface_weighted_field_energy": modes["surface_weighted_field_energy"] * exact_norm**2,
                    "fourier_mode_coefficient_real": modes["fourier_mode_coefficient_real"] * exact_norm,
                    "fourier_mode_coefficient_imag": modes["fourier_mode_coefficient_imag"] * exact_norm,
                    "modal_leakage_fraction": modes["modal_leakage_fraction"],
                    **tangent,
                }
                summaries.append(row)
                states[key + "_exact"] = exact_padded
                states[key + "_oracle"] = fitted_state
                parameters[key] = best_theta
                vpath = DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
                if vpath.exists() and depth in DEPTHS:
                    z = np.load(vpath)
                    ix = int(round(target_time / DT))
                    vkey = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite"
                    if vkey in z:
                        vs = z[vkey][ix]
                        row["vqite_fidelity_to_exact"] = fidelity(exact_padded, vs)
                        row["vqite_fidelity_to_oracle"] = fidelity(fitted_state, vs)
                tangents.append({"case_key": key, **tangent})
                _checkpoint_oracle_progress(summaries, restart_rows, tangents, states, parameters)
                print(f"Fourier oracle beta={beta:g} {nt}x{nphi} s={target_time:g} d={depth} "
                      f"F={best_result['fidelity']:.7f} converged={best_result['converged']}", flush=True)
    _checkpoint_oracle_progress(summaries, restart_rows, tangents, states, parameters)
    return summaries, restart_rows, tangents


def _checkpoint_oracle_progress(summaries: list[dict], restarts: list[dict],
                                tangents: list[dict], states: dict,
                                parameters: dict) -> None:
    """Persist completed oracle cases so long runs can be audited/recovered."""
    DATA.mkdir(parents=True, exist_ok=True)
    if summaries:
        write_csv(DATA / "oracle_results.csv", summaries)
    if restarts:
        write_csv(DATA / "oracle_restarts.csv", restarts)
    if tangents:
        write_csv(DATA / "tangent_diagnostics.csv", tangents)
    if states:
        np.savez_compressed(DATA / "oracle_states_and_parameters.npz", **states,
                            **{"theta_" + k: v for k, v in parameters.items()})


def polish_fourier_oracles(max_iterations: int = 300) -> list[dict]:
    """Continue each best random-start fit, preserving restart statistics."""
    summary_path = DATA / "oracle_results.csv"
    tangent_path = DATA / "tangent_diagnostics.csv"
    archive_path = DATA / "oracle_states_and_parameters.npz"
    summaries = list(csv.DictReader(summary_path.open()))
    tangent_rows = list(csv.DictReader(tangent_path.open()))
    with np.load(archive_path) as packed:
        states = {key: packed[key] for key in packed.files if not key.startswith("theta_")}
        parameters = {key[6:]: packed[key] for key in packed.files if key.startswith("theta_")}
    polish_rows = []
    for row in summaries:
        key = row["case_key"]
        if int(row.get("restarts_successful", 0)) == 0 or key + "_exact" not in states:
            polish_rows.append({"case_key": key, "beta": row["beta"],
                                "n_theta": row["n_theta"], "n_phi": row["n_phi"],
                                "target_s": row["target_s"], "depth": row["depth"],
                                "improved": False, "converged": False,
                                "convergence_reason": "skipped_no_successful_random_fit",
                                "failure": "no successful random-start state to continue"})
            write_csv(DATA / "oracle_polish.csv", polish_rows)
            continue
        beta, nt, nphi, depth = float(row["beta"]), int(row["n_theta"]), int(row["n_phi"]), int(row["depth"])
        target_time = float(row["target_s"])
        xyz, triangles = build_mesh(beta, nt, nphi)
        _, masses, operator = build_operators(xyz, triangles)
        theta_grid, phi_grid, u0 = fourier_initial_condition(nt, nphi, B, A, M_MODE, N_MODE)
        psi0 = np.sqrt(masses) * u0
        phi0, _, _ = normalize_initial_amplitudes(psi0)
        ansatz = HardwareEfficientAnsatz(phi0, depth, operator)
        target = np.asarray(states[key + "_exact"], dtype=np.complex128)
        initial_theta = np.asarray(parameters[key], dtype=float)
        initial_state = np.asarray(states[key + "_oracle"], dtype=np.complex128)
        initial_fidelity = fidelity(target, initial_state)
        objective = make_fidelity_objective(ansatz, target)
        theta = pnp.array(initial_theta, requires_grad=True)
        optimizer = qml.AdamOptimizer(stepsize=0.04)
        tracker = qml.Tracker(ansatz.device)
        losses, gradient_norm = [], float("nan")
        converged, reason = False, "max_iterations"
        iterations, error = 0, ""
        start = time.perf_counter()
        try:
            with tracker:
                for iteration in range(1, max_iterations + 1):
                    theta = optimizer.step(objective, theta)
                    iterations = iteration
                    if iteration % 10 == 0 or iteration == max_iterations:
                        loss = float(objective(theta))
                        losses.append(loss)
                        gradient = np.asarray(qml.grad(objective)(theta), dtype=float)
                        gradient_norm = float(np.linalg.norm(gradient))
                        if gradient_norm < 1e-4:
                            converged, reason = True, "gradient_tolerance"
                            break
                        if (len(losses) >= 4 and max(losses[-4:]) - min(losses[-4:]) < 1e-8
                                and gradient_norm < 1e-3):
                            converged, reason = True, "loss_plateau_and_small_gradient"
                            break
                polished_theta = np.asarray(theta, dtype=float)
                polished_state = ansatz.state(polished_theta)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            polished_theta, polished_state = initial_theta, initial_state
            reason = "failed"
        runtime = time.perf_counter() - start
        polished_fidelity = fidelity(target, polished_state)
        improved = polished_fidelity > initial_fidelity + 1e-12
        polish_rows.append({
            "case_key": key, "beta": beta, "n_theta": nt, "n_phi": nphi,
            "target_s": target_time, "depth": depth,
            "initial_best_random_fidelity": initial_fidelity,
            "polished_fidelity": polished_fidelity,
            "fidelity_gain": polished_fidelity - initial_fidelity,
            "improved": improved, "converged": converged,
            "convergence_reason": reason, "iterations": iterations,
            "final_gradient_norm": gradient_norm,
            "runtime_seconds": runtime,
            "pennylane_device_executions": int(tracker.totals.get("executions", 0)),
            "failure": error,
        })
        row["best_random_restart_fidelity"] = initial_fidelity
        row["polish_fidelity"] = polished_fidelity
        row["polish_converged"] = converged
        row["polish_iterations"] = iterations
        row["polish_runtime_seconds"] = runtime
        if improved:
            states[key + "_oracle"] = polished_state
            parameters[key] = polished_theta
            row["best_fidelity"] = polished_fidelity
            row["best_source"] = "PennyLane Adam continuation from best random restart"
            row["global_phase_aligned_error"] = phase_aligned_error(target, polished_state)
            mode = np.cos(M_MODE * theta_grid) * np.cos(N_MODE * phi_grid)
            mode_metrics = weighted_mode_diagnostics(
                polished_state[:len(masses)] / np.sqrt(masses), masses, mode)
            target_norm = float(row["target_norm_before_normalization"])
            row["surface_weighted_field_energy"] = mode_metrics["surface_weighted_field_energy"] * target_norm**2
            row["fourier_mode_coefficient_real"] = mode_metrics["fourier_mode_coefficient_real"] * target_norm
            row["fourier_mode_coefficient_imag"] = mode_metrics["fourier_mode_coefficient_imag"] * target_norm
            row["modal_leakage_fraction"] = mode_metrics["modal_leakage_fraction"]
            tangent = tangent_projection(ansatz, polished_theta, polished_state,
                                         operator, target_state=target)
            row.update(tangent)
            for tr in tangent_rows:
                if tr["case_key"] == key:
                    tr.update(tangent)
                    break
        write_csv(summary_path, summaries)
        write_csv(tangent_path, tangent_rows)
        write_csv(DATA / "oracle_polish.csv", polish_rows)
        np.savez_compressed(archive_path, **states,
                            **{"theta_" + k: v for k, v in parameters.items()})
        print(f"Fourier polish {key} F={polished_fidelity:.7f} improved={improved} converged={converged}", flush=True)
    return polish_rows


def _gaussian_comparable(row: dict) -> dict:
    beta, nt, nphi, depth, target = (float(row["beta"]), int(row["n_theta"]),
                                     int(row["n_phi"]), int(row["depth"]),
                                     float(row["target_s"]))
    trajectory = np.load(ROOT / "results" / "data" / f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}.npz")
    index = int(round(target / float(trajectory["times"][1])))
    exact = trajectory["classical_states"][index]
    vqite = trajectory["vqite_states"][index]
    exact = exact / np.linalg.norm(exact)
    vqite = vqite / np.linalg.norm(vqite)
    initial = trajectory["vqite_states"][0]
    initial = initial / np.linalg.norm(initial)
    gaussian_summary = list(csv.DictReader(
        (ROOT / "results" / "data" / "experiment_summary.csv").open()))
    gaussian_metrics = next(r for r in gaussian_summary
                            if float(r["beta"]) == beta and int(r["n_theta"]) == nt
                            and int(r["depth"]) == depth and float(r["target_s"]) == target)
    fidelity_oracle, error_oracle = float("nan"), float("nan")
    archive_path = ROOT / "results" / "data" / "oracle_states_and_parameters.npz"
    if archive_path.exists():
        key = f"b{beta:g}_{nt}x{nphi}_s{target:g}_d{depth}_oracle"
        with np.load(archive_path) as z:
            if key in z:
                oracle = z[key]
                fidelity_oracle = fidelity(exact, oracle)
                error_oracle = phase_aligned_error(exact, oracle)
    return {
        "gaussian_vqite_fidelity": fidelity(exact, vqite),
        "gaussian_initial_fidelity_to_exact": fidelity(exact, initial),
        "gaussian_vqite_fidelity_to_initial": fidelity(initial, vqite),
        "gaussian_vqite_aligned_error": phase_aligned_error(exact, vqite),
        "gaussian_classical_norm_retention": float(gaussian_metrics["reference_norm_retention"]),
        "gaussian_vqite_norm_retention": float(gaussian_metrics["vqite_norm_retention"]),
        "gaussian_classical_surface_weighted_energy": float(gaussian_metrics["classical_initial_state_norm"])**2 * float(gaussian_metrics["reference_norm_retention"])**2,
        "gaussian_vqite_surface_weighted_field_energy": float(gaussian_metrics["classical_initial_state_norm"])**2 * float(gaussian_metrics["vqite_norm_retention"])**2,
        "gaussian_oracle_fidelity": fidelity_oracle,
        "gaussian_oracle_aligned_error": error_oracle,
    }


def make_outputs(vqite_rows: list[dict], oracle_rows: list[dict],
                 restart_rows: list[dict], tangent_rows: list[dict], metadata: list[dict]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    write_csv(DATA / "vqite_summary.csv", vqite_rows)
    write_csv(DATA / "oracle_summary.csv", oracle_rows)
    write_csv(DATA / "oracle_restarts.csv", restart_rows)
    write_csv(DATA / "tangent_diagnostics.csv", tangent_rows)
    write_csv(DATA / "case_metadata.csv", metadata)
    # VQITE trajectory observables: mode leakage and physical norm retention.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, [(0., 8, 16), (0., 16, 32), (.2, 8, 16), (.2, 16, 32)]):
        z = np.load(DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz")
        times = z["times"]
        ax.plot(times, z["classical_norm_retention"], color="black", lw=2, label="classical")
        for depth in DEPTHS:
            ax.plot(times, z[f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite_norm"],
                    linestyle="--", label=f"VQITE d{depth}")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}")
        ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("time s"); axes[1, 1].set_xlabel("time s")
    axes[0, 0].set_ylabel("physical norm retention"); axes[1, 0].set_ylabel("physical norm retention")
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "norm_retention.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, [(0., 8, 16), (0., 16, 32), (.2, 8, 16), (.2, 16, 32)]):
        z = np.load(DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz")
        times = z["times"]
        ax.plot(times, z["classical_surface_weighted_field_energy"], color="black", lw=2, label="classical")
        for depth in DEPTHS:
            ax.plot(times, z[f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite_energy"],
                    linestyle="--", label=f"VQITE d{depth}")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}"); ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("time s"); axes[1, 1].set_xlabel("time s")
    axes[0, 0].set_ylabel(r"surface energy $\int |u|^2 dA$"); axes[1, 0].set_ylabel(r"surface energy $\int |u|^2 dA$")
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "surface_weighted_energy.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, [(0., 8, 16), (0., 16, 32), (.2, 8, 16), (.2, 16, 32)]):
        z = np.load(DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz")
        times = z["times"]
        ax.plot(times, z[f"trajectory_b{beta:g}_{nt}x{nphi}_d1_classical_modal_leakage"],
                color="black", lw=2, label="classical")
        for depth in DEPTHS:
            ax.plot(times, z[f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite_modal_leakage"],
                    linestyle="--", label=f"VQITE d{depth}")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}"); ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("time s"); axes[1, 1].set_xlabel("time s")
    axes[0, 0].set_ylabel("mass-weighted modal leakage fraction"); axes[1, 0].set_ylabel("mass-weighted modal leakage fraction")
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "modal_leakage.png", dpi=160); plt.close(fig)

    depth_rows = [r for r in oracle_rows if float(r["target_s"]) == 1.0]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, [(0., 8, 16), (0., 16, 32), (.2, 8, 16), (.2, 16, 32)]):
        subset = sorted([r for r in depth_rows if float(r["beta"]) == beta and int(r["n_theta"]) == nt], key=lambda r: int(r["depth"]))
        ax.plot([int(r["depth"]) for r in subset], [float(r["best_fidelity"]) for r in subset], "o-")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}"); ax.set_xticks(ORACLE_DEPTHS); ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("ansatz depth"); axes[1, 1].set_xlabel("ansatz depth")
    axes[0, 0].set_ylabel("oracle fidelity"); axes[1, 0].set_ylabel("oracle fidelity")
    fig.suptitle("Fourier oracle fidelity at s=1"); fig.tight_layout()
    fig.savefig(FIGURES / "oracle_fidelity_vs_depth.png", dpi=160); plt.close(fig)

    comparison_rows = []
    for row in vqite_rows:
        g = _gaussian_comparable(row)
        o = next((x for x in oracle_rows if float(x["beta"]) == float(row["beta"])
                  and int(x["n_theta"]) == int(row["n_theta"])
                  and float(x["target_s"]) == float(row["target_s"])
                  and int(x["depth"]) == int(row["depth"])), None)
        comparison_rows.append({**{k: row[k] for k in ("beta", "n_theta", "n_phi", "depth", "target_s")},
                                **g,
                                "fourier_vqite_fidelity": row["vqite_fidelity_to_exact"],
                                "fourier_initial_fidelity_to_exact": row["initial_state_fidelity_to_exact"],
                                "fourier_vqite_fidelity_to_initial": row["vqite_fidelity_to_initial"],
                                "fourier_vqite_aligned_error": row["vqite_global_phase_aligned_error"],
                                "fourier_oracle_fidelity": float(o["best_fidelity"]) if o else float("nan"),
                                "fourier_oracle_aligned_error": float(o["global_phase_aligned_error"]) if o else float("nan"),
                                "fourier_oracle_norm_retention": float(o.get("physical_norm_retention", float("nan"))) if o else float("nan"),
                                "fourier_oracle_surface_weighted_energy": float(o.get("surface_weighted_field_energy", float("nan"))) if o else float("nan"),
                                "fourier_oracle_modal_leakage": float(o.get("modal_leakage_fraction", float("nan"))) if o else float("nan"),
                                "fourier_oracle_tangent_residual": float(o.get("relative_tangent_residual", float("nan"))) if o else float("nan")})
    write_csv(DATA / "gaussian_fourier_comparison.csv", comparison_rows)
    _write_comparison_report(comparison_rows, vqite_rows, oracle_rows, restart_rows)


def _write_comparison_report(comparison_rows: list[dict], vqite_rows: list[dict],
                             oracle_rows: list[dict], restart_rows: list[dict]) -> None:
    successful = [r for r in restart_rows if str(r.get("success")) == "True"]
    converged = [r for r in successful if str(r.get("converged")) == "True"]
    initial_fidelity_s1 = [float(r["initial_state_fidelity_to_exact"]) for r in vqite_rows
                           if float(r["target_s"]) == 1.0]
    initial_min = min(initial_fidelity_s1) if initial_fidelity_s1 else float("nan")
    initial_max = max(initial_fidelity_s1) if initial_fidelity_s1 else float("nan")
    lines = [
        "# Gaussian and Fourier initial-condition comparison", "",
        "The mesh, symmetric operator, PennyLane state preparation, hardware-efficient RY/RZ/IsingZZ ansatz, McLachlan solver, explicit Euler step (dt=0.05), and SciPy matrix-exponential reference are shared. Gaussian rows are read from the existing saved baseline; no Gaussian result files are rewritten by this experiment.", "",
        f"The Fourier field is `u0 = {B:g} + {A:g} cos({M_MODE} theta) cos({N_MODE} phi)`. Its symmetric state is `psi0=sqrt(m)*u0`; the unnormalized physical norm is stored separately, while `qml.StatePrep` receives `psi0/||psi0||`.", "",
        "Modal diagnostic: at each time, the surface field is projected by least squares onto the mass-weighted span of the constant function and the original Fourier mode. Coefficients solve `(Phi^T M Phi)c=Phi^T M u`; leakage is `||u-Phi c||_M^2/||u||_M^2`. Surface-weighted energy is `sum_i m_i |u_i|^2=||psi||_2^2`, including complex circuit amplitudes. Norm retention is the physical norm relative to the original unnormalized state.", "",
        f"All oracle targets are independently optimized at each time using PennyLane Adam (step size 0.04, {len(restart_rows) // max(1, len(oracle_rows))} starts per target, up to {ORACLE_MAX_ITERATIONS} iterations) and the same `default.qubit` QNodes. {len(converged)} of {len(successful)} successful starts met the gradient/plateau convergence test; failures and iteration limits are retained in the restart CSV. Best-found fidelity is an optimization lower bound, not a proof of global optimum. The tangent projection uses the shared gauge-fixed real McLachlan metric and SVD pseudoinverse.", "",
        "Simulator resource counts, parameter count, qubits, logical/resource depth, device executions, and runtime are retained in the CSVs. The runs use analytic `shots=None`; ideal state-preparation synthesis costs are excluded, and no hardware execution is claimed.", "",
        "Figures: [norm retention](../results/figures/fourier/norm_retention.png), [surface-weighted energy](../results/figures/fourier/surface_weighted_energy.png), [modal leakage](../results/figures/fourier/modal_leakage.png), and [oracle fidelity versus depth](../results/figures/fourier/oracle_fidelity_vs_depth.png).", "",
        "## Matched VQITE and oracle fidelity", "",
        "| beta | mesh | depth | s | Gaussian initial / VQITE / oracle F | Fourier initial / VQITE / oracle F | Fourier VQITE to initial F | Fourier modal leakage (exact / VQITE) | tangent residual |", "|---:|:---:|---:|---:|:---:|:---:|---:|---:|---:|",
    ]
    for c in comparison_rows:
        frow = next((r for r in vqite_rows if float(r["beta"]) == float(c["beta"]) and int(r["n_theta"]) == int(c["n_theta"]) and int(r["depth"]) == int(c["depth"]) and float(r["target_s"]) == float(c["target_s"])), None)
        orow = next((r for r in oracle_rows if float(r["beta"]) == float(c["beta"]) and int(r["n_theta"]) == int(c["n_theta"]) and int(r["depth"]) == int(c["depth"]) and float(r["target_s"]) == float(c["target_s"])), None)
        lines.append(f"| {float(c['beta']):.1f} | {c['n_theta']}x{c['n_phi']} | {c['depth']} | {float(c['target_s']):.1f} | {float(c['gaussian_initial_fidelity_to_exact']):.5f} / {float(c['gaussian_vqite_fidelity']):.5f} / {float(c['gaussian_oracle_fidelity']):.5f} | {float(c['fourier_initial_fidelity_to_exact']):.5f} / {float(c['fourier_vqite_fidelity']):.5f} / {float(c['fourier_oracle_fidelity']):.5f} | {float(c['fourier_vqite_fidelity_to_initial']):.5f} | {float(frow['classical_modal_leakage_fraction']):.4f} / {float(frow['vqite_modal_leakage_fraction']):.4f} | {float(orow['relative_tangent_residual']):.4f} |")
    lines += ["", "## Fourier state and physical diagnostics", "", "| beta | mesh | depth | s | Gaussian VQITE F / error | Fourier VQITE F / error | Gaussian exact / VQITE norm | Fourier exact / VQITE / oracle norm | Gaussian exact / VQITE energy | Fourier exact / VQITE / oracle energy | exact / VQITE / oracle mode coefficient (real) | exact / VQITE / oracle modal leakage | tangent residual | metric condition max |", "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in vqite_rows:
        o = next((r for r in oracle_rows if float(r["beta"]) == float(row["beta"])
                  and int(r["n_theta"]) == int(row["n_theta"])
                  and float(r["target_s"]) == float(row["target_s"])
                  and int(r["depth"]) == int(row["depth"])), None)
        c = next(r for r in comparison_rows if float(r["beta"]) == float(row["beta"])
                 and int(r["n_theta"]) == int(row["n_theta"])
                 and int(r["depth"]) == int(row["depth"])
                 and float(r["target_s"]) == float(row["target_s"]))
        o_tangent = float(o["relative_tangent_residual"]) if o else float("nan")
        oracle_norm = float(o.get("physical_norm_retention", float("nan"))) if o else float("nan")
        oracle_mode = float(o.get("fourier_mode_coefficient_real", float("nan"))) if o else float("nan")
        oracle_energy = float(o.get("surface_weighted_field_energy", float("nan"))) if o else float("nan")
        oracle_leakage = float(o.get("modal_leakage_fraction", float("nan"))) if o else float("nan")
        lines.append(f"| {float(row['beta']):.1f} | {row['n_theta']}x{row['n_phi']} | {row['depth']} | {float(row['target_s']):.1f} | {float(c['gaussian_vqite_fidelity']):.4f} / {float(c['gaussian_vqite_aligned_error']):.4f} | {float(c['fourier_vqite_fidelity']):.4f} / {float(c['fourier_vqite_aligned_error']):.4f} | {float(c['gaussian_classical_norm_retention']):.4f} / {float(c['gaussian_vqite_norm_retention']):.4f} | {float(row['classical_norm_retention']):.4f} / {float(row['vqite_norm_retention']):.4f} / {oracle_norm:.4f} | {float(c['gaussian_classical_surface_weighted_energy']):.4g} / {float(c['gaussian_vqite_surface_weighted_field_energy']):.4g} | {float(row['classical_surface_weighted_field_energy']):.4g} / {float(row['vqite_surface_weighted_field_energy']):.4g} / {oracle_energy:.4g} | {float(row['classical_fourier_mode_coefficient_real']):.4g} / {float(row['vqite_fourier_mode_coefficient_real']):.4g} / {oracle_mode:.4g} | {float(row['classical_modal_leakage_fraction']):.4g} / {float(row['vqite_modal_leakage_fraction']):.4g} / {oracle_leakage:.4g} | {o_tangent:.4g} | {float(row['metric_condition_number_max']):.3g} |")
    lines += ["", f"The Fourier normalized exact targets already have high overlap with the initial state: at s=1, this no-evolution fidelity ranges from {initial_min:.4f} to {initial_max:.4f} across the meshes and beta values. The depth-1 VQITE and oracle fidelities are almost the same as that baseline. Therefore high Fourier endpoint fidelity alone is not evidence that VQITE followed the heat trajectory; the high tangent residual and norm/energy gaps show that the full physical evolution is not accurately reproduced. In contrast, Gaussian depth-1 VQITE endpoint fidelity is lower (about 0.37–0.68 in the matching cases), but Fourier depth 2 remains ill-conditioned and inaccurate on several cases. The Fourier initial condition makes the normalized target easier to overlap with because its exact normalized state stays close to the prepared initial state, while the local tangent limitation remains.", "", "The tables separate endpoint representability (oracle fidelity), propagated-state accuracy (VQITE fidelity), and the local tangent mismatch. The complex Fourier coefficient has separate real/imaginary components in the data CSV; modal energy uses absolute squares, so imaginary circuit amplitudes are retained correctly. Optimization failures and non-convergence remain recorded in the restart data; no global optimum is presumed.", "", "Outputs are in `results/data/fourier/` and `results/figures/fourier/`. Run `.venv/bin/python experiments/run_fourier_experiment.py` to reproduce the Fourier experiment and this comparison."]
    (ROOT / "docs" / "fourier_comparison.md").write_text("\n".join(lines) + "\n")


def historical_gaussian_match(beta: float, nt: int, nphi: int,
                              depth: int, target: float) -> dict:
    """Read only the committed Gaussian depth-1/2 baseline; never synthesize gaps."""
    if depth not in (1, 2):
        return {"gaussian_status": "Not run"}
    root_data = ROOT / "results" / "data"
    trajectory_path = root_data / f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}.npz"
    summary_rows = list(csv.DictReader((root_data / "experiment_summary.csv").open()))
    summary = next(r for r in summary_rows if float(r["beta"]) == beta
                   and int(r["n_theta"]) == nt and int(r["depth"]) == depth
                   and float(r["target_s"]) == 1.0)
    z = np.load(trajectory_path)
    index = int(round(target / float(z["times"][1])))
    exact_raw = np.asarray(z["classical_states"][index], dtype=np.complex128)
    variational_raw = np.asarray(z["vqite_states"][index], dtype=np.complex128)
    exact = exact_raw / np.linalg.norm(exact_raw)
    variational = variational_raw / np.linalg.norm(variational_raw)
    initial_norm = float(np.linalg.norm(z["classical_states"][0]))
    exact_norm = float(z["classical_norm"][index])
    vqite_norm = float(z["vqite_norm"][index])
    exact_energy = float(np.vdot(exact_raw, exact_raw).real)
    vqite_energy = initial_norm**2 * vqite_norm**2
    condition = np.asarray(z["metric_condition"], dtype=float)
    metric_max = float(np.nanmax(condition[:index])) if index and np.any(np.isfinite(condition[:index])) else float("nan")
    oracle_rows = list(csv.DictReader((root_data / "oracle_expressibility.csv").open()))
    oracle = next((r for r in oracle_rows if float(r["beta"]) == beta
                   and int(r["n_theta"]) == nt and float(r["target_s"]) == target
                   and int(r["depth"]) == depth), None)
    tangents = list(csv.DictReader((root_data / "tangent_space_diagnostics.csv").open()))
    tangent = next((r for r in tangents if float(r["beta"]) == beta
                    and int(r["n_theta"]) == nt and float(r["target_s"]) == target
                    and int(r["depth"]) == depth), None)
    return {
        "gaussian_status": "Historical result",
        "gaussian_vqite_fidelity": fidelity(exact, variational),
        "gaussian_vqite_state_error": phase_aligned_error(exact, variational),
        "gaussian_norm_retention_exact": exact_norm,
        "gaussian_norm_retention_vqite": vqite_norm,
        "gaussian_norm_retention_abs_error": abs(exact_norm - vqite_norm),
        "gaussian_surface_energy_exact": exact_energy,
        "gaussian_surface_energy_vqite": vqite_energy,
        "gaussian_surface_energy_abs_error": abs(exact_energy - vqite_energy),
        "gaussian_metric_condition_max": metric_max,
        "gaussian_tangent_residual": float(tangent["relative_tangent_residual"]) if tangent else "Not recorded",
        "gaussian_oracle_fidelity": float(oracle["best_fidelity"]) if oracle else "Not recorded",
        "gaussian_oracle_state_error": float(oracle["best_global_phase_aligned_error"]) if oracle else "Not recorded",
        "gaussian_parameters": int(summary["parameters"]),
        "gaussian_runtime_seconds": float(summary["vqite_runtime_seconds"]),
        "gaussian_device_executions": int(summary["pennylane_device_executions"]),
        "gaussian_initial_norm": initial_norm,
    }


def build_historical_comparison(vqite_rows: list[dict], oracle_rows: list[dict]) -> list[dict]:
    comparison = []
    for row in vqite_rows:
        beta, nt, nphi, depth, target = (float(row["beta"]), int(row["n_theta"]),
                                         int(row["n_phi"]), int(row["depth"]),
                                         float(row["target_s"]))
        hist = historical_gaussian_match(beta, nt, nphi, depth, target)
        oracle = next((o for o in oracle_rows if float(o["beta"]) == beta
                      and int(o["n_theta"]) == nt and int(o["n_phi"]) == nphi
                      and int(o["depth"]) == depth and float(o["target_s"]) == target), None)
        comparison.append({
            "beta": beta, "n_theta": nt, "n_phi": nphi, "depth": depth,
            "target_s": target, **hist,
            "fourier_status": row.get("status", "completed"),
            "fourier_vqite_fidelity": row.get("vqite_fidelity_to_exact", "Not available"),
            "fourier_vqite_state_error": row.get("vqite_global_phase_aligned_error", "Not available"),
            "fourier_norm_retention_exact": row.get("classical_norm_retention", "Not available"),
            "fourier_norm_retention_vqite": row.get("vqite_norm_retention", "Not available"),
            "fourier_norm_retention_abs_error": abs(float(row["classical_norm_retention"])
                                                     - float(row["vqite_norm_retention"]))
                if row.get("status") == "completed" else "Not available",
            "fourier_surface_energy_exact": row.get("classical_surface_weighted_field_energy", "Not available"),
            "fourier_surface_energy_vqite": row.get("vqite_surface_weighted_field_energy", "Not available"),
            "fourier_surface_energy_abs_error": abs(float(row["classical_surface_weighted_field_energy"])
                                                    - float(row["vqite_surface_weighted_field_energy"]))
                if row.get("status") == "completed" else "Not available",
            "fourier_metric_condition_max": row.get("metric_condition_number_max", "Not available"),
            "fourier_tangent_residual": oracle.get("relative_tangent_residual", "Not available") if oracle else "Not available",
            "fourier_oracle_random_best_fidelity": oracle.get("best_random_restart_fidelity", "Not available") if oracle else "Not available",
            "fourier_oracle_continued_best_fidelity": oracle.get("best_fidelity", "Not available") if oracle else "Not available",
            "fourier_parameters": row.get("parameters", "Not available"),
            "fourier_runtime_seconds": row.get("runtime_seconds_to_s1", "Not available"),
            "fourier_device_executions": row.get("device_executions", "Not available"),
        })
    return comparison


def make_depth_study_figures(vqite_rows: list[dict], oracle_rows: list[dict],
                             resource_rows: list[dict], comparison_rows: list[dict]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    cases = [(0.0, 8, 16), (0.0, 16, 32), (0.2, 8, 16), (0.2, 16, 32)]
    colors = {0.1: "#2878b5", 0.5: "#e87500", 1.0: "#379447"}

    # Oracle plots show random-start statistics and the distinct continuation best.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for target in TARGETS:
            subset = sorted([r for r in oracle_rows if float(r["beta"]) == beta
                             and int(r["n_theta"]) == nt and float(r["target_s"]) == target],
                            key=lambda r: int(r["depth"]))
            depths = [int(r["depth"]) for r in subset]
            means = [float(r["mean_successful_fidelity"]) for r in subset]
            stds = [float(r["std_successful_fidelity"]) for r in subset]
            continued = [float(r.get("best_fidelity", "nan")) for r in subset]
            ax.errorbar(depths, means, yerr=stds, color=colors[target], marker="o",
                        capsize=2, label=f"random mean ± SD, s={target:g}")
            ax.plot(depths, continued, color=colors[target], marker="x", linestyle="--",
                    label=f"continued best, s={target:g}")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}")
        ax.set_xticks(DEPTHS); ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("ansatz depth"); axes[1, 1].set_xlabel("ansatz depth")
    axes[0, 0].set_ylabel("oracle fidelity"); axes[1, 0].set_ylabel("oracle fidelity")
    axes[0, 1].legend(fontsize=6, ncol=2)
    fig.suptitle("Oracle fidelity by depth: random starts and continuation")
    fig.tight_layout(); fig.savefig(FIGURES / "oracle_fidelity_vs_depth.png", dpi=170); plt.close(fig)

    plot_specs = [
        ("vqite_fidelity_vs_depth.png", "vqite_fidelity_to_exact", "VQITE fidelity to exact state", False),
        ("state_error_vs_depth.png", "vqite_global_phase_aligned_error", "Global-phase-aligned state error", False),
        ("norm_retention_error_vs_depth.png", "norm_retention_abs_error", "Absolute norm-retention error", False),
        ("metric_condition_vs_depth.png", "metric_condition_number_max", "Maximum McLachlan metric condition number", True),
    ]
    for filename, field, ylabel, logarithmic in plot_specs:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for ax, (beta, nt, nphi) in zip(axes.flat, cases):
            for target in TARGETS:
                subset = sorted([r for r in vqite_rows if float(r["beta"]) == beta
                                 and int(r["n_theta"]) == nt and float(r["target_s"]) == target
                                 and r.get("status") == "completed"], key=lambda r: int(r["depth"]))
                vals = [float(r[field]) for r in subset]
                ax.plot([int(r["depth"]) for r in subset], vals, marker="o",
                        color=colors[target], label=f"s={target:g}")
            ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}")
            ax.set_xticks(DEPTHS); ax.grid(alpha=.25)
            if logarithmic: ax.set_yscale("log")
        axes[1, 0].set_xlabel("ansatz depth"); axes[1, 1].set_xlabel("ansatz depth")
        axes[0, 0].set_ylabel(ylabel); axes[1, 0].set_ylabel(ylabel)
        axes[0, 1].legend(fontsize=8)
        fig.suptitle(f"{ylabel} versus depth")
        fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=170); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for target in TARGETS:
            subset = sorted([r for r in oracle_rows if float(r["beta"]) == beta
                             and int(r["n_theta"]) == nt and float(r["target_s"]) == target],
                            key=lambda r: int(r["depth"]))
            ax.plot([int(r["depth"]) for r in subset],
                    [float(r["relative_tangent_residual"]) for r in subset],
                    color=colors[target], marker="o", label=f"s={target:g}")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}")
        ax.set_xticks(DEPTHS); ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("ansatz depth"); axes[1, 1].set_xlabel("ansatz depth")
    axes[0, 0].set_ylabel("relative tangent residual"); axes[1, 0].set_ylabel("relative tangent residual")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("Tangent-space residual versus depth")
    fig.tight_layout(); fig.savefig(FIGURES / "tangent_residual_vs_depth.png", dpi=170); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        subset = sorted([r for r in resource_rows if r["method"] == "vqite"
                         and float(r["beta"]) == beta and int(r["n_theta"]) == nt],
                        key=lambda r: int(r["depth"]))
        depths = [int(r["depth"]) for r in subset]
        ax.plot(depths, [float(r["simulator_runtime_seconds"]) for r in subset], "o-",
                color="#2878b5", label="VQITE runtime (s)")
        twin = ax.twinx()
        twin.plot(depths, [int(r["parameters"]) for r in subset], "s--",
                  color="#e87500", label="trainable parameters")
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}")
        ax.set_xticks(DEPTHS); ax.grid(alpha=.2)
        if ax in (axes[1, 0], axes[1, 1]): ax.set_xlabel("ansatz depth")
        ax.set_ylabel("simulator runtime (s)"); twin.set_ylabel("parameters")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = twin.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.suptitle("VQITE runtime and parameter count versus depth")
    fig.tight_layout(); fig.savefig(FIGURES / "runtime_parameters_vs_depth.png", dpi=170); plt.close(fig)

    # Historical Gaussian data are drawn only where saved depth-1/2 rows exist.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for target in TARGETS:
            subset = [r for r in comparison_rows if float(r["beta"]) == beta
                      and int(r["n_theta"]) == nt and float(r["target_s"]) == target]
            subset.sort(key=lambda r: int(r["depth"]))
            fdepth = [int(r["depth"]) for r in subset if r["fourier_status"] == "completed"]
            fval = [float(r["fourier_vqite_fidelity"]) for r in subset if r["fourier_status"] == "completed"]
            ax.plot(fdepth, fval, color=colors[target], marker="o", linestyle="--",
                    label=f"Fourier, s={target:g}")
            gsubset = [r for r in subset if r.get("gaussian_status") == "Historical result"]
            if gsubset:
                ax.plot([int(r["depth"]) for r in gsubset],
                        [float(r["gaussian_vqite_fidelity"]) for r in gsubset],
                        color=colors[target], marker="s", linestyle="-",
                        label=f"historical Gaussian d1–2, s={target:g}")
        ax.text(.98, .04, "Gaussian depths 3–4: Not run", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7)
        ax.set_title(f"beta={beta:g}, mesh {nt}x{nphi}")
        ax.set_xticks(DEPTHS); ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("ansatz depth"); axes[1, 1].set_xlabel("ansatz depth")
    axes[0, 0].set_ylabel("VQITE fidelity to exact state"); axes[1, 0].set_ylabel("VQITE fidelity to exact state")
    axes[0, 1].legend(fontsize=6, ncol=2)
    fig.suptitle("VQITE comparison: Fourier depths 1–4; historical Gaussian depths 1–2 only")
    fig.tight_layout(); fig.savefig(FIGURES / "historical_gaussian_vs_fourier.png", dpi=170); plt.close(fig)


def write_depth_study_report(vqite_rows: list[dict], oracle_rows: list[dict],
                             restart_rows: list[dict], polish_rows: list[dict],
                             comparison_rows: list[dict], resource_rows: list[dict],
                             failures: list[dict], metadata: dict) -> None:
    def as_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "yes"}

    successful = [r for r in restart_rows if as_bool(r.get("success"))]
    converged = [r for r in successful if as_bool(r.get("converged"))]
    vqite_complete = [r for r in vqite_rows if r.get("status") == "completed"]
    vqite_failures = [r for r in vqite_rows if r.get("status") != "completed"]
    oracle_improved = sum(as_bool(r["improved"]) for r in polish_rows)
    polish_converged = sum(as_bool(r["converged"]) for r in polish_rows)
    max_heat_imag = max((abs(float(r.get("vqite_heat_fraction_imag", 0.0)))
                         for r in vqite_complete), default=float("nan"))
    lines = [
        "# Fourier VQITE depth 1–4 study", "",
        "## Configuration and preservation", "",
        f"Fourier initial field: `u0 = {B:g} + {A:g} cos({M_MODE} theta) cos({N_MODE} phi)`, with `psi0=sqrt(m)*u0`; PennyLane StatePrep uses the normalized state and the physical norm is tracked separately. Betas `{BETAS}`, meshes `{MESHES}`, VQITE depths `{DEPTHS}`, oracle depths `{ORACLE_DEPTHS}`, target times `{TARGETS}`, and `dt={DT}`. The simulator is PennyLane `default.qubit`, analytic `shots=None`; oracle optimization uses three starts and up to 200 PennyLane Adam steps per target, followed by up to 300 continuation steps.", "",
        f"The full classical Fourier trajectory was reused from the prior Fourier run for {sum(str(r['classical_reference_reused']).lower() == 'true' for r in metadata)} of {len(metadata)} meshes, after checking its initial state and independently verifying the requested target snapshots against `expm_multiply`. The Cartesian source stays fixed at `X_SRC={X_SRC.tolist()}` for both beta values; it is not moved with the deformed geometry. No Gaussian experiment was run. Gaussian columns below are read-only historical depth-1/2 data; Gaussian depths 3–4 are explicitly Not run.", "",
        f"Heat fraction is computed from the required linear amplitude sums, `h=(sum_near sqrt(m_i) psi_i)/(sum_all sqrt(m_i) psi_i)`. The CSV stores `Re(h)` as heat fraction and retains `Im(h)` separately for complex PennyLane circuit states; no probability or absolute-amplitude substitution is made. The maximum absolute imaginary component over completed VQITE target rows was {max_heat_imag:.6g}; this shows the amplitude quotient can be substantially complex, so its real part is the requested real-valued convention rather than a probability expectation.", "",
        "## Figures", "",
        "![Oracle fidelity versus depth](../results/figures/fourier/depth_1_to_4/oracle_fidelity_vs_depth.png)", "",
        "![VQITE fidelity versus depth](../results/figures/fourier/depth_1_to_4/vqite_fidelity_vs_depth.png)", "",
        "![State error versus depth](../results/figures/fourier/depth_1_to_4/state_error_vs_depth.png)", "",
        "![Norm error versus depth](../results/figures/fourier/depth_1_to_4/norm_retention_error_vs_depth.png)", "",
        "![Metric conditioning versus depth](../results/figures/fourier/depth_1_to_4/metric_condition_vs_depth.png)", "",
        "![Tangent residual versus depth](../results/figures/fourier/depth_1_to_4/tangent_residual_vs_depth.png)", "",
        "![Runtime and parameter count](../results/figures/fourier/depth_1_to_4/runtime_parameters_vs_depth.png)", "",
        "![Historical Gaussian versus Fourier](../results/figures/fourier/depth_1_to_4/historical_gaussian_vs_fourier.png)", "",
        "## VQITE results at s=1", "",
        "| beta | mesh | depth | params | VQITE fidelity | aligned error | norm error | energy error | metric condition max | minimum rank | runtime (s) | device calls |", "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted((r for r in vqite_rows if float(r["target_s"]) == 1.0),
                      key=lambda r: (float(r["beta"]), int(r["n_theta"]), int(r["depth"]))):
        if row.get("status") != "completed":
            lines.append(f"| {row['beta']} | {row['n_theta']}x{row['n_phi']} | {row['depth']} | {row.get('parameters','')} | Failed | — | — | — | — | — | — | — |")
            continue
        norm_err = abs(float(row["classical_norm_retention"]) - float(row["vqite_norm_retention"]))
        energy_err = abs(float(row["classical_surface_weighted_field_energy"]) - float(row["vqite_surface_weighted_field_energy"]))
        lines.append(f"| {float(row['beta']):.1f} | {row['n_theta']}x{row['n_phi']} | {row['depth']} | {row['parameters']} | {float(row['vqite_fidelity_to_exact']):.6f} | {float(row['vqite_global_phase_aligned_error']):.5f} | {norm_err:.5f} | {energy_err:.5g} | {float(row['metric_condition_number_max']):.3g} | {row['minimum_numerical_rank']} | {float(row['runtime_seconds_to_s1']):.2f} | {row['device_executions']} |")
    lines += ["", "## Oracle fit and optimizer convergence", "", f"{len(converged)} of {len(successful)} random starts converged under the stated PennyLane gradient/plateau criterion; {len(restart_rows)-len(successful)} starts failed. The 300-step continuation improved {oracle_improved} of {len(polish_rows)} best-random fits and converged on {polish_converged}. Random mean/SD are never replaced by continuation results. Every best fidelity is a finite-optimization lower bound, not a global optimum.", "", "| beta | mesh | s | depth | params | random mean ± SD | random best | continued best | continuation converged | tangent residual | condition retained |", "|---:|:---:|---:|---:|---:|:---:|---:|---:|:---:|---:|---:|"]
    for row in sorted(oracle_rows, key=lambda r: (float(r["beta"]), int(r["n_theta"]), float(r["target_s"]), int(r["depth"]))):
        lines.append(f"| {float(row['beta']):.1f} | {row['n_theta']}x{row['n_phi']} | {float(row['target_s']):.1f} | {row['depth']} | {row['parameters']} | {float(row.get('mean_successful_fidelity', float('nan'))):.6f} ± {float(row.get('std_successful_fidelity', float('nan'))):.3g} | {float(row.get('best_random_restart_fidelity', float('nan'))):.6f} | {float(row.get('best_fidelity', float('nan'))):.6f} | {row.get('polish_converged', 'Not run')} | {float(row.get('relative_tangent_residual', float('nan'))):.4f} | {float(row.get('metric_condition_retained', float('nan'))):.3g} |")
    lines += ["", "## Historical Gaussian comparison", "", "Only the saved Gaussian depth-1/2 results are included. Gaussian depth-3 and depth-4 are **Not run**; the comparison CSV records `Not run` for these rows, and the plot labels the missing depths. Compare only equal beta, mesh, depth, and target time. Endpoint fidelity, aligned error, norm/energy errors, metric conditioning, tangent residual, parameter count, runtime, and device calls are available in `gaussian_comparison.csv`.", "", "## Depth sensitivity and limitations", ""]
    for depth in DEPTHS:
        subset = [r for r in vqite_complete if int(r["depth"]) == depth]
        if subset:
            lines.append(f"- Depth {depth}: mean VQITE fidelity across completed beta/mesh/time cases is {np.mean([float(r['vqite_fidelity_to_exact']) for r in subset]):.5f}; mean absolute norm error is {np.mean([abs(float(r['classical_norm_retention'])-float(r['vqite_norm_retention'])) for r in subset]):.5f}; median maximum metric condition is {np.median([float(r['metric_condition_number_max']) for r in subset]):.3g}.")
        else:
            lines.append(f"- Depth {depth}: no VQITE cases completed.")
    lines += [f"", f"Completed {len(vqite_complete)} of {len(vqite_rows)} requested VQITE target rows; {len(vqite_failures)} target rows were marked failed. {len(failures)} captured runtime failures are recorded in `failures.csv`. Deeper circuits add parameters and simulation cost; measured fidelity, metric conditioning, norm error, and tangent residual are non-monotone, so depth alone does not establish improvement. State-preparation synthesis costs are excluded; all circuit execution is analytic statevector simulation with no hardware claim.", "", "Dependency versions recorded for this run: " + ", ".join(f"{name} {version}" for name, version in {"Python": sys.version.split()[0], "NumPy": np.__version__, "SciPy": scipy.__version__, "PennyLane": qml.__version__, "Matplotlib": matplotlib.__version__}.items()) + ".", "", "## Reproducibility", "", "Run `.venv/bin/python experiments/run_fourier_experiment.py --depth-1-to-4` to rerun this Fourier-only study. Default optimizer settings are three restarts × up to 200 iterations, then up to 300 continuation iterations. Run metadata, per-step singular values/rank/residual, individual restart records, and all output files are under `results/data/fourier/depth_1_to_4/`; figures are under `results/figures/fourier/depth_1_to_4/."]
    (ROOT / "docs" / "fourier_depth_1_to_4_report.md").write_text("\n".join(lines) + "\n")


def run_depth_1_to_4_study(args: argparse.Namespace) -> None:
    """Fourier-only depth sweep with a separate output namespace."""
    global DATA, FIGURES, DEPTHS, ORACLE_DEPTHS, TARGETS
    global ORACLE_RESTARTS, ORACLE_MAX_ITERATIONS
    DATA = ROOT / "results" / "data" / "fourier" / "depth_1_to_4"
    FIGURES = ROOT / "results" / "figures" / "fourier" / "depth_1_to_4"
    DEPTHS = (1, 2, 3, 4)
    ORACLE_DEPTHS = (1, 2, 3, 4)
    TARGETS = (0.1, 0.5, 1.0)
    ORACLE_RESTARTS, ORACLE_MAX_ITERATIONS = args.restarts, args.max_iterations
    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    case_metadata, vqite_rows, metric_rows = [], [], []
    resource_rows, failures = [], []
    start = time.perf_counter()
    for index, (beta, (nt, nphi)) in enumerate((b, mesh) for b in BETAS for mesh in MESHES):
        meta, case_vqite, case_metrics, case_resources, case_failures = compute_case(
            beta, nt, nphi, args.seed + index)
        case_metadata.append(meta)
        vqite_rows.extend(case_vqite)
        metric_rows.extend(case_metrics)
        resource_rows.extend(case_resources)
        failures.extend(case_failures)
        write_csv(DATA / "vqite_results.csv", vqite_rows)
        if metric_rows: write_csv(DATA / "metric_diagnostics.csv", metric_rows)
        if resource_rows: write_csv(DATA / "resource_summary.csv", resource_rows)
        if failures:
            write_csv(DATA / "failures.csv", failures)
        elif not (DATA / "failures.csv").exists():
            (DATA / "failures.csv").write_text("experiment,beta,n_theta,n_phi,depth,failure\n")
        write_csv(DATA / "case_metadata.csv", case_metadata)
        print(f"Fourier VQITE beta={beta:g} mesh={nt}x{nphi}: "
              f"{sum(r.get('status') == 'completed' for r in case_vqite)}/{len(case_vqite)} targets completed",
              flush=True)

    # The full VQITE grid is completed before spending time on oracle fits.
    oracle_rows, restart_rows, tangent_rows = run_oracles(
        args.restarts, args.max_iterations, args.seed,
        [(b, nt, nphi) for b in BETAS for nt, nphi in MESHES])
    polish_rows = polish_fourier_oracles(max_iterations=300)
    # Polishing updates best-fit values in the checkpointed oracle summary;
    # reload it so plots and the report distinguish random-start and continued best.
    oracle_rows = list(csv.DictReader((DATA / "oracle_results.csv").open()))
    write_csv(DATA / "vqite_results.csv", vqite_rows)
    write_csv(DATA / "oracle_results.csv", oracle_rows)
    write_csv(DATA / "oracle_restarts.csv", restart_rows)
    write_csv(DATA / "tangent_diagnostics.csv", tangent_rows)
    write_csv(DATA / "oracle_polish.csv", polish_rows)
    write_csv(DATA / "case_metadata.csv", case_metadata)
    if metric_rows: write_csv(DATA / "metric_diagnostics.csv", metric_rows)
    if failures:
        write_csv(DATA / "failures.csv", failures)
    else:
        (DATA / "failures.csv").write_text("experiment,beta,n_theta,n_phi,depth,failure\n")

    # Combine VQITE and oracle/continuation resource accounting without conflating runtimes.
    for row in oracle_rows:
        resource_rows.append({
            "method": "oracle_random_restarts", "beta": row["beta"],
            "n_theta": row["n_theta"], "n_phi": row["n_phi"],
            "target_s": row["target_s"], "depth": row["depth"],
            "qubits": int(np.ceil(np.log2(int(row["n_theta"]) * int(row["n_phi"])))),
            "parameters": row["parameters"], "pennylane_resource_depth": row["resource_depth"],
            "device_executions": row.get("device_executions", 0),
            "simulator_runtime_seconds": row.get("total_runtime_seconds", 0),
            "stateprep_cost_included": False, "status": "completed" if row.get("restarts_successful") else "failed",
        })
    by_key = {r["case_key"]: r for r in oracle_rows}
    for row in polish_rows:
        parent = by_key.get(row["case_key"], {})
        resource_rows.append({
            "method": "oracle_continuation", "beta": row.get("beta", parent.get("beta")),
            "n_theta": row.get("n_theta", parent.get("n_theta")),
            "n_phi": row.get("n_phi", parent.get("n_phi")),
            "target_s": row.get("target_s", parent.get("target_s")),
            "depth": row.get("depth", parent.get("depth")),
            "qubits": parent.get("qubits", ""), "parameters": parent.get("parameters", ""),
            "pennylane_resource_depth": parent.get("resource_depth", ""),
            "device_executions": row.get("pennylane_device_executions", 0),
            "simulator_runtime_seconds": row.get("runtime_seconds", 0),
            "stateprep_cost_included": False,
            "status": "failed" if row.get("failure") else "completed",
        })
    write_csv(DATA / "resource_summary.csv", resource_rows)

    comparison_rows = build_historical_comparison(vqite_rows, oracle_rows)
    write_csv(DATA / "gaussian_comparison.csv", comparison_rows)
    make_depth_study_figures(vqite_rows, oracle_rows, resource_rows, comparison_rows)
    metadata = {
        "experiment": "Fourier-only ansatz depth study",
        "initial_condition": "u0=1+0.5*cos(2*theta)*cos(3*phi)",
        "B": B, "A": A, "m": M_MODE, "n": N_MODE,
        "betas": BETAS, "meshes": MESHES, "depths": DEPTHS,
        "target_times": TARGETS, "dt": DT,
        "framework": "PennyLane", "device": "default.qubit", "shots": None,
        "fixed_source_cartesian": X_SRC.tolist(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "pennylane": qml.__version__,
                     "matplotlib": matplotlib.__version__},
        "restarts_per_oracle_target": args.restarts,
        "max_oracle_iterations_per_restart": args.max_iterations,
        "polish_max_iterations": 300, "seed": args.seed,
        "classical_fourier_trajectories_reused_from": str(HISTORICAL_FOURIER_DATA),
        "gaussian_results_read_only": True,
        "elapsed_runtime_seconds": time.perf_counter() - start,
    }
    (DATA / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    validation = validate_depth_study(vqite_rows, oracle_rows, case_metadata)
    (DATA / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    write_depth_study_report(vqite_rows, oracle_rows, restart_rows, polish_rows,
                             comparison_rows, resource_rows, failures, case_metadata)
    print(f"Fourier depth 1–4 study complete: {DATA}", flush=True)


def finalize_depth_1_to_4_study() -> None:
    """Rebuild summaries and figures from a completed, checkpointed Fourier run."""
    global DATA, FIGURES, DEPTHS, ORACLE_DEPTHS, TARGETS
    DATA = ROOT / "results" / "data" / "fourier" / "depth_1_to_4"
    FIGURES = ROOT / "results" / "figures" / "fourier" / "depth_1_to_4"
    DEPTHS = ORACLE_DEPTHS = (1, 2, 3, 4)
    TARGETS = (0.1, 0.5, 1.0)
    vqite_rows = list(csv.DictReader((DATA / "vqite_results.csv").open()))
    for row in vqite_rows:
        if row.get("status") == "completed":
            row["norm_retention_abs_error"] = abs(
                float(row["classical_norm_retention"]) - float(row["vqite_norm_retention"]))
    write_csv(DATA / "vqite_results.csv", vqite_rows)
    oracle_rows = list(csv.DictReader((DATA / "oracle_results.csv").open()))
    restart_rows = list(csv.DictReader((DATA / "oracle_restarts.csv").open()))
    tangent_rows = list(csv.DictReader((DATA / "tangent_diagnostics.csv").open()))
    polish_rows = list(csv.DictReader((DATA / "oracle_polish.csv").open()))
    oracle_rows, tangent_rows = restore_polished_oracle_summaries(
        oracle_rows, polish_rows)
    write_csv(DATA / "oracle_results.csv", oracle_rows)
    write_csv(DATA / "tangent_diagnostics.csv", tangent_rows)
    resource_rows = list(csv.DictReader((DATA / "resource_summary.csv").open()))
    case_metadata = list(csv.DictReader((DATA / "case_metadata.csv").open()))
    failures_path = DATA / "failures.csv"
    failures = list(csv.DictReader(failures_path.open())) if failures_path.exists() else []
    if not failures_path.exists():
        failures_path.write_text("experiment,beta,n_theta,n_phi,depth,failure\n")
    comparison_rows = build_historical_comparison(vqite_rows, oracle_rows)
    write_csv(DATA / "gaussian_comparison.csv", comparison_rows)
    make_depth_study_figures(vqite_rows, oracle_rows, resource_rows, comparison_rows)
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "scipy": scipy.__version__, "pennylane": qml.__version__,
                "matplotlib": matplotlib.__version__}
    metadata = {
        "experiment": "Fourier-only ansatz depth study",
        "initial_condition": "u0=1+0.5*cos(2*theta)*cos(3*phi)",
        "B": B, "A": A, "m": M_MODE, "n": N_MODE,
        "betas": BETAS, "meshes": MESHES, "depths": DEPTHS,
        "target_times": TARGETS, "dt": DT,
        "framework": "PennyLane", "device": "default.qubit", "shots": None,
        "fixed_source_cartesian": X_SRC.tolist(), "versions": versions,
        "restarts_per_oracle_target": ORACLE_RESTARTS,
        "max_oracle_iterations_per_restart": ORACLE_MAX_ITERATIONS,
        "polish_max_iterations": 300,
        "seed": 20261125, "gaussian_results_read_only": True,
        "classical_fourier_trajectories_reused_from": str(HISTORICAL_FOURIER_DATA),
        "command": ".venv/bin/python experiments/run_fourier_experiment.py --depth-1-to-4",
        "study_results_completed": True,
        "report_and_figures_rebuilt_from_saved_outputs": True,
    }
    (DATA / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    validation = validate_depth_study(vqite_rows, oracle_rows, case_metadata)
    (DATA / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    write_depth_study_report(vqite_rows, oracle_rows, restart_rows, polish_rows,
                             comparison_rows, resource_rows, failures, case_metadata)


def restore_polished_oracle_summaries(oracle_rows: list[dict],
                                     polish_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Recompute selected best-state diagnostics from saved PennyLane parameters."""
    def as_bool(value) -> bool:
        return value if isinstance(value, bool) else str(value).strip().lower() in {"true", "1", "yes"}

    polish_by_key = {row["case_key"]: row for row in polish_rows}
    archive_path = DATA / "oracle_states_and_parameters.npz"
    new_tangents = []
    with np.load(archive_path) as archive:
        for row in oracle_rows:
            key = row["case_key"]
            if key + "_oracle" not in archive or "theta_" + key not in archive:
                continue
            beta = float(row["beta"])
            nt, nphi, depth = int(row["n_theta"]), int(row["n_phi"]), int(row["depth"])
            target_time = float(row["target_s"])
            xyz, triangles = build_mesh(beta, nt, nphi)
            _, masses, operator = build_operators(xyz, triangles)
            _, _, u0 = fourier_initial_condition(nt, nphi, B, A, M_MODE, N_MODE)
            phi0, _, _ = normalize_initial_amplitudes(np.sqrt(masses) * u0)
            ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=20261125)
            theta = np.asarray(archive["theta_" + key], dtype=float)
            fitted = ansatz.state(theta)
            archived = np.asarray(archive[key + "_oracle"], dtype=np.complex128)
            if not np.allclose(fitted, archived, atol=2e-9, rtol=2e-9):
                raise ValueError(f"saved oracle state does not match PennyLane circuit parameters: {key}")
            exact = np.asarray(archive[key + "_exact"], dtype=np.complex128)
            polish = polish_by_key.get(key, {})
            improved = as_bool(polish.get("improved", False))
            if improved:
                tangent = tangent_projection(ansatz, theta, fitted, operator,
                                             target_state=exact[:len(masses)])
            else:
                tangent = {name: row[name] for name in (
                    "energy", "direction_norm", "relative_tangent_residual",
                    "absolute_tangent_residual", "raw_unprojected_relative_residual",
                    "effective_rank", "parameter_count", "metric_condition_retained",
                    "gauge_overlap_norm", "velocity_norm") if name in row}
            row.update({
                "best_fidelity": fidelity(exact, fitted),
                "global_phase_aligned_error": phase_aligned_error(exact, fitted),
                "best_source": ("PennyLane Adam continuation from best random restart"
                                if improved
                                else "best of PennyLane random restarts"),
                **tangent,
            })
            if polish:
                row.update({
                    "polish_fidelity": float(polish["polished_fidelity"]),
                    "polish_converged": as_bool(polish["converged"]),
                    "polish_iterations": int(float(polish["iterations"])),
                    "polish_runtime_seconds": float(polish["runtime_seconds"]),
                    "polish_improved": as_bool(polish["improved"]),
                })
            trajectory_path = DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
            with np.load(trajectory_path) as trajectory:
                index = int(round(target_time / DT))
                vkey = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite"
                if vkey in trajectory:
                    row["vqite_fidelity_to_exact"] = fidelity(exact, trajectory[vkey][index])
                    row["vqite_fidelity_to_oracle"] = fidelity(fitted, trajectory[vkey][index])
            new_tangents.append({"case_key": key, **tangent})
    return oracle_rows, new_tangents


def validate_depth_study(vqite_rows: list[dict], oracle_rows: list[dict],
                         metadata: list[dict]) -> dict:
    expected_parameters = {7: {d: 21*d for d in DEPTHS},
                           9: {d: 27*d for d in DEPTHS}}
    parameter_checks = []
    for row in vqite_rows:
        qubits = int(row.get("qubits", np.ceil(np.log2(int(row["n_theta"])*int(row["n_phi"])))) )
        expected = expected_parameters[qubits][int(row["depth"])]
        parameter_checks.append(int(row["parameters"]) == expected)
    state_checks = []
    for beta, nt, nphi in ((b, nt, nphi) for b in BETAS for nt, nphi in MESHES):
        path = DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
        if not path.exists():
            state_checks.append(False); continue
        with np.load(path) as z:
            for row in vqite_rows:
                if float(row["beta"]) != beta or int(row["n_theta"]) != nt or int(row["n_phi"]) != nphi or row.get("status") != "completed":
                    continue
                key = f"trajectory_b{beta:g}_{nt}x{nphi}_d{int(row['depth'])}_vqite"
                idx = int(round(float(row["target_s"]) / DT))
                state_checks.append(bool(np.isclose(np.linalg.norm(z[key][idx]), 1.0, atol=1e-8)))
                e = float(np.vdot(z["classical_states"][idx], z["classical_states"][idx]).real)
                state_checks.append(bool(np.isclose(e, float(row["classical_surface_weighted_field_energy"]), rtol=1e-10, atol=1e-10)))
    oracle_norm_checks = []
    archive_path = DATA / "oracle_states_and_parameters.npz"
    if archive_path.exists():
        with np.load(archive_path) as archive:
            for row in oracle_rows:
                key = row["case_key"] + "_oracle"
                if key in archive:
                    oracle_norm_checks.append(bool(np.isclose(np.linalg.norm(archive[key]), 1.0, atol=1e-8)))
    resource_path = DATA / "resource_summary.csv"
    resource_rows = list(csv.DictReader(resource_path.open())) if resource_path.exists() else []
    zero_parameter_rows = [r for r in resource_rows if r.get("method") == "vqite"]
    zero_parameter_checks = [float(r["zero_parameter_initial_state_aligned_error"]) <= 1e-10
                             for r in zero_parameter_rows]
    completed_rows = [r for r in vqite_rows if r.get("status") == "completed"]
    norm_bookkeeping_checks = []
    for row in completed_rows:
        init_norm = float(row["classical_initial_state_norm"])
        norm_bookkeeping_checks.append(bool(np.isclose(
            float(row["vqite_surface_weighted_field_energy"]),
            (init_norm * float(row["vqite_norm_retention"])) ** 2,
            rtol=1e-10, atol=1e-10)))
        norm_bookkeeping_checks.append(bool(np.isclose(
            float(row["classical_surface_weighted_field_energy"]),
            (init_norm * float(row["classical_norm_retention"])) ** 2,
            rtol=1e-10, atol=1e-10)))
    heat_imaginary_parts = [abs(float(r["vqite_heat_fraction_imag"]))
                            for r in completed_rows]
    source_geometry_checks = []
    for beta in BETAS:
        source_mesh, _ = build_mesh(beta, 8, 16)
        source_geometry_checks.append(bool(np.allclose(X_SRC, [4.0, 0.0, 0.0])
                                            and np.allclose(source_mesh[0] - X_SRC,
                                                            [beta, 0.0, 0.0], atol=1e-12)))
    return {
        "parameter_counts_pass": bool(parameter_checks and all(parameter_checks)),
        "zero_parameter_initial_state_preservation_pass": bool(
            zero_parameter_checks and all(zero_parameter_checks)),
        "vqite_and_reference_state_checks_pass": bool(state_checks and all(state_checks)),
        "oracle_state_normalization_pass": bool(oracle_norm_checks and all(oracle_norm_checks)),
        "physical_norm_energy_bookkeeping_pass": bool(
            norm_bookkeeping_checks and all(norm_bookkeeping_checks)),
        "heat_fraction_imaginary_finite": bool(heat_imaginary_parts
                                                and np.all(np.isfinite(heat_imaginary_parts))),
        "max_abs_vqite_heat_fraction_imaginary_part": max(heat_imaginary_parts, default=float("nan")),
        "fixed_cartesian_source": X_SRC.tolist(),
        "fixed_source_geometry_convention_pass": bool(source_geometry_checks and all(source_geometry_checks)),
        "parameter_cases_checked": len(parameter_checks),
        "zero_parameter_cases_checked": len(zero_parameter_checks),
        "normalized_states_checked": len(state_checks) // 2,
        "oracle_states_checked": len(oracle_norm_checks),
        "classical_initial_norms_retained": all(float(r["initial_state_norm"]) > 0 for r in metadata),
    }


def main() -> None:
    global B, A, M_MODE, N_MODE, ORACLE_RESTARTS, ORACLE_MAX_ITERATIONS
    parser = argparse.ArgumentParser()
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--B", type=float, default=B, help="constant Fourier offset")
    parser.add_argument("--A", type=float, default=A, help="Fourier modulation amplitude")
    parser.add_argument("--m", type=int, default=M_MODE, help="theta frequency")
    parser.add_argument("--n", type=int, default=N_MODE, help="phi frequency")
    parser.add_argument("--comparison-only", action="store_true",
                        help="regenerate the comparison from saved Fourier trajectories and summaries")
    parser.add_argument("--depth-1-to-4", action="store_true",
                        help="run only the Fourier ansatz depth 1–4 study in its own output namespace")
    parser.add_argument("--finalize-depth-1-to-4", action="store_true",
                        help="rebuild figures and validation/report from completed depth-study CSV/NPZ outputs")
    args = parser.parse_args()
    B, A, M_MODE, N_MODE = args.B, args.A, args.m, args.n
    ORACLE_RESTARTS, ORACLE_MAX_ITERATIONS = args.restarts, args.max_iterations
    if args.finalize_depth_1_to_4:
        finalize_depth_1_to_4_study()
        print(f"Finalized Fourier depth 1–4 outputs under {ROOT / 'results/data/fourier/depth_1_to_4'}")
        return
    if args.depth_1_to_4:
        run_depth_1_to_4_study(args)
        return
    DATA.mkdir(parents=True, exist_ok=True)
    if args.comparison_only:
        saved_metadata = json.loads((DATA / "run_metadata.json").read_text())
        B, A = float(saved_metadata["B"]), float(saved_metadata["A"])
        M_MODE, N_MODE = int(saved_metadata["m"]), int(saved_metadata["n"])
        ORACLE_RESTARTS = int(saved_metadata["restarts"])
        ORACLE_MAX_ITERATIONS = int(saved_metadata["max_iterations"])
        vqite_rows = list(csv.DictReader((DATA / "vqite_summary.csv").open()))
        oracle_rows = list(csv.DictReader((DATA / "oracle_summary.csv").open()))
        restart_rows = list(csv.DictReader((DATA / "oracle_restarts.csv").open()))
        tangent_rows = list(csv.DictReader((DATA / "tangent_diagnostics.csv").open()))
        metadata = list(csv.DictReader((DATA / "case_metadata.csv").open()))
        enrich_initial_fidelities(vqite_rows, oracle_rows)
        write_csv(DATA / "vqite_summary.csv", vqite_rows)
        write_csv(DATA / "oracle_summary.csv", oracle_rows)
        make_outputs(vqite_rows, oracle_rows, restart_rows, tangent_rows, metadata)
        print(f"Wrote comparison report to {ROOT / 'docs' / 'fourier_comparison.md'}")
        return
    case_metadata, vqite_rows, metric_rows, resource_rows, failures = [], [], [], [], []
    started = time.perf_counter()
    for index, (beta, (nt, nphi)) in enumerate((b, mesh) for b in BETAS for mesh in MESHES):
        meta, rows, metrics, resources, case_failures = compute_case(
            beta, nt, nphi, args.seed + index)
        case_metadata.append(meta)
        vqite_rows.extend(rows)
        metric_rows.extend(metrics)
        resource_rows.extend(resources)
        failures.extend(case_failures)
        print(f"Fourier VQITE beta={beta:g} mesh={nt}x{nphi} complete", flush=True)
    if args.skip_oracle:
        oracle_rows, restart_rows, tangent_rows = [], [], []
    else:
        oracle_rows, restart_rows, tangent_rows = run_oracles(
            args.restarts, args.max_iterations, args.seed, [(b, nt, np_) for b in BETAS for nt, np_ in MESHES])
    make_outputs(vqite_rows, oracle_rows, restart_rows, tangent_rows, case_metadata)
    if metric_rows:
        write_csv(DATA / "metric_diagnostics.csv", metric_rows)
    if resource_rows:
        write_csv(DATA / "resource_summary.csv", resource_rows)
    if failures:
        write_csv(DATA / "failures.csv", failures)
    metadata = {
        "initial_condition": "B + A*cos(m*theta)*cos(n*phi)",
        "B": B, "A": A, "m": M_MODE, "n": N_MODE,
        "meshes": MESHES, "betas": BETAS, "vqite_depths": DEPTHS,
        "oracle_depths": ORACLE_DEPTHS, "target_times": TARGETS, "dt": DT,
        "framework": "PennyLane", "device": "default.qubit", "shots": None,
        "oracle_optimizer": "shared PennyLane Adam optimizer helper",
        "restarts": args.restarts, "max_iterations": args.max_iterations,
        "seed": args.seed, "skip_oracle": args.skip_oracle,
        "elapsed_runtime_seconds": time.perf_counter() - started,
        "initial_norm_convention": "classical psi0=sqrt(m)*u0; retain ||psi0|| separately; StatePrep receives psi0/||psi0||",
    }
    (DATA / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote Fourier results to {DATA} and {FIGURES}")


def enrich_initial_fidelities(vqite_rows: list[dict], oracle_rows: list[dict]) -> None:
    """Add no-evolution baselines when rebuilding a report from saved states."""
    archive_path = DATA / "oracle_states_and_parameters.npz"
    archive = np.load(archive_path) if archive_path.exists() else None
    for row in vqite_rows:
        beta, nt, nphi, depth = float(row["beta"]), int(row["n_theta"]), int(row["n_phi"]), int(row["depth"])
        target = float(row["target_s"])
        z = np.load(DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz")
        index = int(round(target / DT))
        key = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite"
        initial = z[key][0]
        exact = z["classical_states"][index]
        row["initial_state_fidelity_to_exact"] = fidelity(exact / np.linalg.norm(exact), initial / np.linalg.norm(initial))
        vstate = z[key][index]
        row["vqite_fidelity_to_initial"] = fidelity(initial / np.linalg.norm(initial), vstate / np.linalg.norm(vstate))
    if archive is not None:
        for row in oracle_rows:
            key = row["case_key"]
            if key + "_exact" not in archive or key + "_oracle" not in archive:
                row["initial_state_fidelity_to_exact"] = float("nan")
                row["oracle_fidelity_to_initial"] = float("nan")
                continue
            beta, nt, nphi, depth = float(row["beta"]), int(row["n_theta"]), int(row["n_phi"]), int(row["depth"])
            z = np.load(DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz")
            init_key = f"trajectory_b{beta:g}_{nt}x{nphi}_d{DEPTHS[0]}_vqite"
            initial = z[init_key][0]
            target, oracle = archive[key + "_exact"], archive[key + "_oracle"]
            row["initial_state_fidelity_to_exact"] = fidelity(target, initial)
            row["oracle_fidelity_to_initial"] = fidelity(oracle, initial)
            row["physical_norm_retention"] = float(row["target_norm_before_normalization"]) / float(row["initial_state_norm"])
        archive.close()


if __name__ == "__main__":
    main()
