"""PennyLane oracle expressibility and tangent-space benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import X_SRC
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.expressibility import fidelity, make_fidelity_objective, tangent_projection
from bqp.observables import heat_fraction
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error


DEPTHS = (1, 2, 3, 4)
TARGET_TIMES = (0.1, 0.5, 1.0)
MESHES = ((8, 16), (16, 32))
DEFAULT_RESTARTS = 3
DEFAULT_MAX_ITERATIONS = 200
ADAM_STEP_SIZE = 0.04


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    with path.open("w", newline="") as stream:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def optimize_restart(ansatz, target: np.ndarray, seed: int, restart: int,
                     max_iterations: int) -> tuple[dict, np.ndarray | None]:
    objective = make_fidelity_objective(ansatz, target)
    rng = np.random.default_rng(seed)
    spread = (0.05, 0.3, 0.8)[restart % 3]
    theta = pnp.array(rng.normal(0.0, spread, ansatz.n_parameters), requires_grad=True)
    optimizer = qml.AdamOptimizer(stepsize=ADAM_STEP_SIZE)
    checkpoint_losses: list[float] = []
    grad_norm = float("nan")
    converged = False
    convergence_reason = "max_iterations"
    iterations = 0
    tracker = qml.Tracker(ansatz.device)
    started = time.perf_counter()
    error = ""
    success = False
    final_state = None
    final_fidelity = float("nan")
    try:
        with tracker:
            for iteration in range(1, max_iterations + 1):
                theta = optimizer.step(objective, theta)
                iterations = iteration
                if iteration % 10 == 0 or iteration == max_iterations:
                    loss = float(objective(theta))
                    checkpoint_losses.append(loss)
                    gradient = np.asarray(qml.grad(objective)(theta), dtype=float)
                    grad_norm = float(np.linalg.norm(gradient))
                    if grad_norm < 1e-4:
                        converged = True
                        convergence_reason = "gradient_tolerance"
                        break
                    if len(checkpoint_losses) >= 4:
                        recent = checkpoint_losses[-4:]
                        if max(recent) - min(recent) < 1e-8 and grad_norm < 1e-3:
                            converged = True
                            convergence_reason = "loss_plateau_and_small_gradient"
                            break
            final_state = ansatz.state(np.asarray(theta, dtype=float))
            final_fidelity = fidelity(target, final_state)
            success = bool(np.isfinite(final_fidelity)
                           and np.isclose(np.linalg.norm(final_state), 1.0, atol=1e-8))
    except Exception as exc:  # retain failures rather than aborting the benchmark
        error = f"{type(exc).__name__}: {exc}"
    runtime = time.perf_counter() - started
    row = {
        "restart": restart,
        "seed": seed,
        "success": success,
        "converged": converged,
        "convergence_reason": convergence_reason,
        "iterations": iterations,
        "final_gradient_norm": grad_norm,
        "fidelity": final_fidelity,
        "runtime_seconds": runtime,
        "pennylane_device_executions": int(tracker.totals.get("executions", 0)),
        "failure": error,
    }
    return row, (np.asarray(theta, dtype=float) if success else None)


def run_case(beta: float, nt: int, np_: int, target_time: float,
             depth: int, restarts: int, max_iterations: int,
             base_seed: int, connectivity: str = "ring") -> tuple[dict, list[dict], dict]:
    xyz, triangles = build_mesh(beta, nt, np_)
    _, masses, operator = build_operators(xyz, triangles)
    _, psi0 = initial_state(xyz, masses)
    phi0, scale, n_qubits = normalize_initial_amplitudes(psi0)
    exact_unnormalized = expm_multiply(-target_time * operator, psi0)
    exact_norm = float(np.linalg.norm(exact_unnormalized))
    exact_target_unpadded = exact_unnormalized / exact_norm
    hilbert_dimension = 1 << n_qubits
    exact_target = np.pad(exact_target_unpadded,
                          (0, hilbert_dimension - exact_target_unpadded.size))
    ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=base_seed,
                                     connectivity=connectivity)
    objective_successes = []
    restart_rows = []
    restart_parameters = []
    for restart in range(restarts):
        seed = base_seed + restart
        restart_result, theta = optimize_restart(ansatz, exact_target, seed,
                                                 restart, max_iterations)
        common = {"beta": beta, "n_theta": nt, "n_phi": np_,
                  "target_s": target_time, "depth": depth,
                  "parameters": ansatz.n_parameters,
                  "connectivity": connectivity}
        restart_rows.append({**common, **restart_result})
        if restart_result["success"] and theta is not None:
            objective_successes.append((restart_result, theta))
            restart_parameters.append((restart, theta))

    key = f"b{beta:g}_{nt}x{np_}_s{target_time:g}_d{depth}"
    if connectivity != "ring":
        key += f"_{connectivity}"
    if objective_successes:
        best_result, best_theta = max(objective_successes,
                                      key=lambda item: item[0]["fidelity"])
        oracle_state = ansatz.state(best_theta)
        qml_resources = ansatz.circuit_resources(best_theta)
        best_heat, best_heat_imag = heat_fraction(xyz, masses, oracle_state, X_SRC)
        exact_heat, exact_heat_imag = heat_fraction(xyz, masses, exact_target, X_SRC)

        trajectory_path = ROOT / "results" / "data" / f"trajectory_b{beta:g}_{nt}x{np_}_d{depth}.npz"
        if connectivity == "ring" and trajectory_path.exists():
            trajectory = np.load(trajectory_path)
            trajectory_index = int(round(target_time / float(trajectory["times"][1])))
            vqite_state = np.asarray(trajectory["vqite_states"][trajectory_index])
            vqite_heat = float(trajectory["vqite_heat"][trajectory_index])
            vqite_heat_imag = float(trajectory["vqite_heat_imag"][trajectory_index])
            vqite_f_exact = fidelity(exact_target, vqite_state)
            vqite_f_oracle = fidelity(oracle_state, vqite_state)
            vqite_err_exact = phase_aligned_error(exact_target, vqite_state)
            vqite_err_oracle = phase_aligned_error(oracle_state, vqite_state)
        else:
            vqite_state = np.full(hilbert_dimension, np.nan + 0j)
            vqite_heat = vqite_heat_imag = float("nan")
            vqite_f_exact = vqite_f_oracle = float("nan")
            vqite_err_exact = vqite_err_oracle = float("nan")
        success_fidelities = [float(item[0]["fidelity"]) for item in objective_successes]
        group_row = {
            "case_key": key, "connectivity": connectivity,
            "beta": beta, "n_theta": nt, "n_phi": np_,
            "qubits": n_qubits, "target_s": target_time, "depth": depth,
            "parameters": ansatz.n_parameters,
            "qml_resource_depth_including_stateprep": qml_resources["pennylane_resource_depth_including_stateprep"],
            "restarts_requested": restarts,
            "restarts_successful": len(objective_successes),
            "restarts_failed": restarts - len(objective_successes),
            "restarts_converged": sum(bool(x[0]["converged"]) for x in objective_successes),
            "best_fidelity": best_result["fidelity"],
            "mean_successful_fidelity": float(np.mean(success_fidelities)),
            "std_successful_fidelity": float(np.std(success_fidelities, ddof=1)) if len(success_fidelities) > 1 else 0.0,
            "best_global_phase_aligned_error": phase_aligned_error(exact_target, oracle_state),
            "best_iterations": best_result["iterations"],
            "mean_iterations": float(np.mean([x[0]["iterations"] for x in objective_successes])),
            "best_converged": best_result["converged"],
            "best_convergence_reason": best_result["convergence_reason"],
            "best_final_gradient_norm": best_result["final_gradient_norm"],
            "total_optimizer_runtime_seconds": float(sum(x[0]["runtime_seconds"] for x in objective_successes)),
            "best_restart_runtime_seconds": best_result["runtime_seconds"],
            "device_executions_successful_restarts": int(sum(x[0]["pennylane_device_executions"] for x in objective_successes)),
            "classical_initial_state_norm": scale,
            "exact_state_norm_before_normalization": exact_norm,
            "exact_heat_fraction": exact_heat,
            "exact_heat_fraction_imag": exact_heat_imag,
            "oracle_heat_fraction": best_heat,
            "oracle_heat_fraction_imag": best_heat_imag,
            "vqite_heat_fraction": vqite_heat,
            "vqite_heat_fraction_imag": vqite_heat_imag,
            "vqite_trajectory_available": bool(connectivity == "ring" and trajectory_path.exists()),
            "vqite_fidelity_to_exact": vqite_f_exact,
            "vqite_fidelity_to_oracle": vqite_f_oracle,
            "vqite_global_phase_aligned_error_to_exact": vqite_err_exact,
            "vqite_global_phase_aligned_error_to_oracle": vqite_err_oracle,
        }
        best_record = {"key": key, "parameters": best_theta,
                       "oracle_state": oracle_state, "exact_state": exact_target,
                       "vqite_state": vqite_state}
    else:
        group_row = {"case_key": key, "connectivity": connectivity,
                     "beta": beta, "n_theta": nt, "n_phi": np_,
                     "target_s": target_time, "depth": depth, "parameters": ansatz.n_parameters,
                     "restarts_requested": restarts, "restarts_successful": 0,
                     "restarts_failed": restarts, "best_fidelity": float("nan")}
        best_record = {"key": key, "parameters": np.full(ansatz.n_parameters, np.nan),
                       "oracle_state": np.full(hilbert_dimension, np.nan + 0j),
                       "exact_state": exact_target, "vqite_state": np.full(hilbert_dimension, np.nan + 0j)}
    return group_row, restart_rows, best_record


def run(restarts: int = DEFAULT_RESTARTS, max_iterations: int = DEFAULT_MAX_ITERATIONS,
        base_seed: int = 20261125, limit_groups: int | None = None) -> None:
    summary_rows, restart_rows, tangent_rows = [], [], []
    best_parameters = {}
    best_states = {}
    groups_done = 0
    data_dir = ROOT / "results" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for beta in (0.0, 0.2):
        for nt, np_ in MESHES:
            for target_time in TARGET_TIMES:
                for depth in DEPTHS:
                    seed = base_seed + int(beta * 10000) + nt * 100 + int(target_time * 10) + depth * 1000
                    summary, restarts_for_case, best = run_case(
                        beta, nt, np_, target_time, depth, restarts, max_iterations, seed)
                    summary_rows.append(summary)
                    restart_rows.extend(restarts_for_case)
                    best_parameters[best["key"]] = best["parameters"]
                    best_states[best["key"] + "_oracle"] = best["oracle_state"]
                    best_states[best["key"] + "_exact"] = best["exact_state"]
                    best_states[best["key"] + "_vqite"] = best["vqite_state"]
                    if summary.get("restarts_successful", 0):
                        xyz, triangles = build_mesh(beta, nt, np_)
                        _, masses, operator = build_operators(xyz, triangles)
                        _, psi0 = initial_state(xyz, masses)
                        phi0, _, _ = normalize_initial_amplitudes(psi0)
                        n_qubits = int(np.ceil(np.log2(len(psi0))))
                        exact = expm_multiply(-target_time * operator, psi0)
                        exact = exact / np.linalg.norm(exact)
                        exact = np.pad(exact, (0, (1 << n_qubits) - exact.size))
                        ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=seed,
                                                         connectivity="ring")
                        best_theta = best_parameters[best["key"]]
                        best_state = best_states[best["key"] + "_oracle"]
                        tangent = tangent_projection(ansatz, best_theta, best_state,
                                                     operator, target_state=exact)
                        tangent_rows.append({"beta": beta, "n_theta": nt, "n_phi": np_,
                                             "target_s": target_time, "depth": depth,
                                             "oracle_fidelity": summary["best_fidelity"],
                                             **tangent})
                    groups_done += 1
                    write_csv(data_dir / "oracle_expressibility.csv", summary_rows)
                    write_csv(data_dir / "oracle_restarts.csv", restart_rows)
                    write_csv(data_dir / "tangent_space_diagnostics.csv", tangent_rows)
                    np.savez_compressed(data_dir / "oracle_states_and_parameters.npz",
                                        **best_states,
                                        **{"theta_" + key: value for key, value in best_parameters.items()})
                    print(f"oracle beta={beta:g} mesh={nt}x{np_} s={target_time:g} depth={depth} "
                          f"F={summary['best_fidelity']:.8f} converged="
                          f"{summary.get('best_converged', False)} "+
                          f"restarts={summary.get('restarts_successful', 0)}/{restarts}", flush=True)
                    if limit_groups is not None and groups_done >= limit_groups:
                        break
                if limit_groups is not None and groups_done >= limit_groups:
                    break
            if limit_groups is not None and groups_done >= limit_groups:
                break
        if limit_groups is not None and groups_done >= limit_groups:
            break

    write_csv(data_dir / "oracle_expressibility.csv", summary_rows)
    write_csv(data_dir / "oracle_restarts.csv", restart_rows)
    write_csv(data_dir / "tangent_space_diagnostics.csv", tangent_rows)
    np.savez_compressed(data_dir / "oracle_states_and_parameters.npz",
                        **best_states,
                        **{"theta_" + key: value for key, value in best_parameters.items()})
    (data_dir / "oracle_run_metadata.json").write_text(json.dumps({
        "framework": "PennyLane", "device": "default.qubit", "shots": None,
        "optimizer": "PennyLane AdamOptimizer", "adam_step_size": ADAM_STEP_SIZE,
        "restarts": restarts, "max_iterations": max_iterations,
        "depths": DEPTHS, "target_times": TARGET_TIMES, "seed": base_seed,
        "convergence": "gradient norm < 1e-4, or stable loss with gradient norm < 1e-3",
        "fidelity": "1 - (1 - |<target|state>|^2), evaluated using PennyLane state QNode and Autograd",
        "tangent_projection": "gauge-horizontal real McLachlan metric; SVD pseudoinverse rcond=1e-10",
        "optimizer_is_oracle_not_training_trajectory": True,
    }, indent=2) + "\n")
    print(f"wrote {len(summary_rows)} oracle groups, {len(restart_rows)} restart rows, "
          f"and {len(tangent_rows)} tangent diagnostics", flush=True)


def run_alternative(restarts: int = DEFAULT_RESTARTS,
                    max_iterations: int = DEFAULT_MAX_ITERATIONS,
                    base_seed: int = 20261125) -> None:
    """Compare all-to-all ZZ connectivity on the difficult fine-mesh beta=.2 targets."""
    rows, restart_rows, tangent_rows, states = [], [], [], {}
    beta, nt, nphi = 0.2, 16, 32
    for target_time in (0.5, 1.0):
        for depth in DEPTHS:
            seed = base_seed + int(beta * 10000) + nt * 100 + int(target_time * 10) + depth * 1000
            summary, restart_detail, best = run_case(
                beta, nt, nphi, target_time, depth, restarts, max_iterations,
                seed, connectivity="all_to_all")
            rows.append(summary)
            restart_rows.extend(restart_detail)
            states[best["key"] + "_oracle"] = best["oracle_state"]
            states[best["key"] + "_exact"] = best["exact_state"]
            states["theta_" + best["key"]] = best["parameters"]
            if summary.get("restarts_successful", 0):
                xyz, triangles = build_mesh(beta, nt, nphi)
                _, masses, operator = build_operators(xyz, triangles)
                _, psi0 = initial_state(xyz, masses)
                phi0, _, _ = normalize_initial_amplitudes(psi0)
                n_qubits = int(np.ceil(np.log2(len(psi0))))
                exact = expm_multiply(-target_time * operator, psi0)
                exact /= np.linalg.norm(exact)
                exact = np.pad(exact, (0, (1 << n_qubits) - exact.size))
                ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=seed,
                                                 connectivity="all_to_all")
                tangent = tangent_projection(ansatz, best["parameters"],
                                             best["oracle_state"], operator,
                                             target_state=exact)
                tangent_rows.append({"connectivity": "all_to_all", "beta": beta,
                                     "n_theta": nt, "n_phi": nphi,
                                     "target_s": target_time, "depth": depth,
                                     "oracle_fidelity": summary["best_fidelity"], **tangent})
            print(f"alternative all_to_all beta={beta:g} mesh={nt}x{nphi} "
                  f"s={target_time:g} depth={depth} F={summary['best_fidelity']:.8f} "
                  f"converged={summary.get('best_converged', False)}", flush=True)
    data_dir = ROOT / "results" / "data"
    write_csv(data_dir / "alternative_ansatz_oracle.csv", rows)
    write_csv(data_dir / "alternative_ansatz_restarts.csv", restart_rows)
    write_csv(data_dir / "alternative_ansatz_tangent.csv", tangent_rows)
    np.savez_compressed(data_dir / "alternative_ansatz_oracle_states.npz", **states)
    (data_dir / "alternative_ansatz_metadata.json").write_text(json.dumps({
        "structure": "same PennyLane RY/RZ layers with all-to-all IsingZZ edges",
        "device": "default.qubit", "shots": None,
        "optimizer": "PennyLane AdamOptimizer", "step_size": ADAM_STEP_SIZE,
        "restarts": restarts, "max_iterations": max_iterations,
        "targets": [0.5, 1.0], "beta": beta, "mesh": [nt, nphi],
        "seed": base_seed,
    }, indent=2) + "\n")


def polish_existing_oracles(max_iterations: int = 300) -> None:
    """Continue PennyLane Adam from each saved best state; retain best objective."""
    data_dir = ROOT / "results" / "data"
    archives = np.load(data_dir / "oracle_states_and_parameters.npz")
    main_archive = {key: archives[key] for key in archives.files}
    alt_archives = np.load(data_dir / "alternative_ansatz_oracle_states.npz")
    alternative_archive = {key: alt_archives[key] for key in alt_archives.files}
    summary_sets = [
        ("oracle_expressibility.csv", "tangent_space_diagnostics.csv", "ring"),
        ("alternative_ansatz_oracle.csv", "alternative_ansatz_tangent.csv", "all_to_all"),
    ]
    polish_rows = []
    for summary_name, tangent_name, connectivity in summary_sets:
        archive = main_archive if connectivity == "ring" else alternative_archive
        summary_path = data_dir / summary_name
        summary_rows = list(csv.DictReader(summary_path.open()))
        tangent_path = data_dir / tangent_name
        tangent_rows = list(csv.DictReader(tangent_path.open()))
        for row in summary_rows:
            beta, nt, nphi = float(row["beta"]), int(row["n_theta"]), int(row["n_phi"])
            target_time, depth = float(row["target_s"]), int(row["depth"])
            key = row["case_key"]
            xyz, triangles = build_mesh(beta, nt, nphi)
            _, masses, operator = build_operators(xyz, triangles)
            _, psi0 = initial_state(xyz, masses)
            phi0, _, n_qubits = normalize_initial_amplitudes(psi0)
            exact = expm_multiply(-target_time * operator, psi0)
            exact /= np.linalg.norm(exact)
            exact = np.pad(exact, (0, (1 << n_qubits) - exact.size))
            ansatz = HardwareEfficientAnsatz(phi0, depth, operator,
                                             connectivity=connectivity)
            objective = make_fidelity_objective(ansatz, exact)
            initial_theta = np.asarray(archive["theta_" + key], dtype=float)
            initial_oracle_state = np.asarray(archive[key + "_oracle"], dtype=complex)
            initial_fidelity = fidelity(exact, initial_oracle_state)
            theta = pnp.array(initial_theta, requires_grad=True)
            optimizer = qml.AdamOptimizer(stepsize=ADAM_STEP_SIZE)
            tracker = qml.Tracker(ansatz.device)
            gradient_norm = float("nan")
            converged = False
            reason = "max_iterations"
            losses = []
            started = time.perf_counter()
            iterations = 0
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
                        if len(losses) >= 4 and max(losses[-4:]) - min(losses[-4:]) < 1e-8 and gradient_norm < 1e-3:
                            converged, reason = True, "loss_plateau_and_small_gradient"
                            break
                polished_theta = np.asarray(theta, dtype=float)
                polished_state = ansatz.state(polished_theta)
            runtime = time.perf_counter() - started
            polished_fidelity = fidelity(exact, polished_state)
            improved = polished_fidelity > initial_fidelity + 1e-12
            polish_rows.append({
                "case_key": key, "connectivity": connectivity, "beta": beta,
                "n_theta": nt, "n_phi": nphi, "target_s": target_time,
                "depth": depth, "parameters": ansatz.n_parameters,
                "initial_best_random_fidelity": initial_fidelity,
                "polished_fidelity": polished_fidelity,
                "fidelity_gain": polished_fidelity - initial_fidelity,
                "improved": improved, "converged": converged,
                "convergence_reason": reason, "iterations": iterations,
                "final_gradient_norm": gradient_norm,
                "runtime_seconds": runtime,
                "pennylane_device_executions": int(tracker.totals.get("executions", 0)),
            })
            if improved:
                archive["theta_" + key] = polished_theta
                archive[key + "_oracle"] = polished_state
                row["best_random_restart_fidelity"] = initial_fidelity
                row["best_fidelity"] = polished_fidelity
                row["best_source"] = "PennyLane Adam continuation from best random restart"
                row["best_random_restart_iterations"] = row["best_iterations"]
                row["best_iterations"] = iterations
                row["best_converged"] = converged
                row["best_convergence_reason"] = reason
                row["best_final_gradient_norm"] = gradient_norm
                row["best_global_phase_aligned_error"] = phase_aligned_error(exact, polished_state)
                best_heat, best_heat_imag = heat_fraction(xyz, masses, polished_state, X_SRC)
                row["oracle_heat_fraction"] = best_heat
                row["oracle_heat_fraction_imag"] = best_heat_imag
                if row.get("vqite_trajectory_available") == "True":
                    zpath = data_dir / f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}.npz"
                    z = np.load(zpath)
                    idx = int(round(target_time / float(z["times"][1])))
                    vstate = np.asarray(z["vqite_states"][idx])
                    row["vqite_fidelity_to_oracle"] = fidelity(polished_state, vstate)
                    row["vqite_global_phase_aligned_error_to_oracle"] = phase_aligned_error(polished_state, vstate)
                tangent = tangent_projection(ansatz, polished_theta, polished_state,
                                             operator, target_state=exact)
                for tr in tangent_rows:
                    if (tr["case_key"] == key if "case_key" in tr else
                        float(tr["beta"]) == beta and int(tr["n_theta"]) == nt
                        and float(tr["target_s"]) == target_time and int(tr["depth"]) == depth):
                        tr.update(tangent)
                        tr["oracle_fidelity"] = polished_fidelity
                        break
            else:
                row.setdefault("best_random_restart_fidelity", initial_fidelity)
                row.setdefault("best_source", "best of random restarts")
                row.setdefault("best_random_restart_iterations", row["best_iterations"])
            row["polish_fidelity"] = polished_fidelity
            row["polish_converged"] = converged
            row["polish_iterations"] = iterations
            row["polish_runtime_seconds"] = runtime
        write_csv(summary_path, summary_rows)
        write_csv(tangent_path, tangent_rows)
        np.savez_compressed(data_dir / ("oracle_states_and_parameters.npz" if connectivity == "ring"
                                        else "alternative_ansatz_oracle_states.npz"), **archive)
        print(f"polished {connectivity} oracle family", flush=True)
    write_csv(data_dir / "oracle_polish.csv", polish_rows)
    (data_dir / "oracle_polish_metadata.json").write_text(json.dumps({
        "optimizer": "PennyLane AdamOptimizer continuation",
        "step_size": ADAM_STEP_SIZE, "max_additional_iterations": max_iterations,
        "convergence": "gradient norm < 1e-4, or stable loss with gradient norm < 1e-3",
        "runs": len(polish_rows),
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--restarts", type=int, default=DEFAULT_RESTARTS)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--limit-groups", type=int, default=None,
                        help="run only the first N groups for a quick smoke run")
    parser.add_argument("--include-alternative", action="store_true",
                        help="also run the selected all-to-all ZZ comparison cases")
    parser.add_argument("--alternative-only", action="store_true",
                        help="run only the selected all-to-all ZZ comparison cases")
    parser.add_argument("--polish-only", action="store_true",
                        help="continue from saved best parameters for all existing oracle cases")
    parser.add_argument("--polish-iterations", type=int, default=300)
    args = parser.parse_args()
    if args.polish_only:
        polish_existing_oracles(args.polish_iterations)
        return
    if not args.alternative_only:
        run(args.restarts, args.max_iterations, args.seed, args.limit_groups)
    if args.include_alternative or args.alternative_only:
        run_alternative(args.restarts, args.max_iterations, args.seed)
    if args.include_alternative:
        polish_existing_oracles(args.polish_iterations)


if __name__ == "__main__":
    main()
