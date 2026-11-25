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
from scipy.sparse.linalg import expm_multiply

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from shell_mesh import build_mesh
from shell_operator import build_operators
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.expressibility import fidelity, tangent_projection
from bqp.fourier_initial import fourier_initial_condition
from bqp.integrator import evolve_vqite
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


def compute_case(beta: float, nt: int, nphi: int, seed: int) -> tuple[dict, list[dict]]:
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
    classical_started = time.perf_counter()
    vqite_rows, trajectory_payload = [], {}
    exact_states, exact_energies = [], []
    times = np.arange(round(1.0 / DT) + 1) * DT
    for t in times:
        exact = expm_multiply(-float(t) * operator, psi0)
        exact_states.append(exact)
        exact_energies.append(float(np.vdot(exact, exact).real))
    exact_states = np.asarray(exact_states)
    exact_energy = np.asarray(exact_energies)
    classical_norm = np.linalg.norm(exact_states, axis=1) / initial_scale
    classical_runtime = time.perf_counter() - classical_started

    for depth in DEPTHS:
        ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=seed)
        result = evolve_vqite(ansatz, np.zeros(ansatz.n_parameters), xyz, masses,
                              np.zeros(3), 1.0, DT)
        v_norm = result["norm_retention"]
        v_physical_states = initial_scale * v_norm[:, None] * result["states"]
        v_energy = initial_scale**2 * v_norm**2
        exact_mode = [weighted_mode_diagnostics(
            state / np.sqrt(masses), masses, mode) for state in exact_states]
        v_mode = [weighted_mode_diagnostics(
            state / np.sqrt(masses), masses, mode) for state in v_physical_states]
        key = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}"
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
            energy_v = v_energy[idx]
            mode_exact = weighted_mode_diagnostics(exact / np.sqrt(masses), masses, mode)
            mode_v = weighted_mode_diagnostics(
                v_physical_states[idx] / np.sqrt(masses), masses, mode)
            vqite_rows.append({
                "beta": beta, "n_theta": nt, "n_phi": nphi, "target_s": target,
                "depth": depth, "parameters": ansatz.n_parameters,
                "qubits": n_qubits, "logical_circuit_depth": ansatz.logical_ansatz_depth,
                "pennylane_resource_depth": ansatz.circuit_resources()["pennylane_resource_depth_including_stateprep"],
                "gate_count_excluding_stateprep": ansatz.gate_count,
                "stateprep_cost_included": False,
                "runtime_seconds_to_s1": result["runtime_seconds"],
                "device_executions": result["device_executions"],
                "classical_initial_state_norm": initial_scale,
                "classical_norm_retention": classical_norm[idx],
                "vqite_norm_retention": v_norm[idx],
                "classical_surface_weighted_field_energy": exact_energy[idx],
                "vqite_surface_weighted_field_energy": energy_v,
                "vqite_fidelity_to_exact": fidelity(qexact, qv),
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
            })
    trajectory_payload["times"] = times
    trajectory_payload["classical_states"] = exact_states
    trajectory_payload["classical_norm_retention"] = classical_norm
    trajectory_payload["classical_surface_weighted_field_energy"] = exact_energy
    trajectory_payload["fourier_mode"] = mode
    trajectory_payload["masses"] = masses
    np.savez_compressed(DATA / f"trajectory_b{beta:g}_{nt}x{nphi}.npz", **trajectory_payload)
    metadata = {
        "beta": beta, "n_theta": nt, "n_phi": nphi,
        "initial_condition": "B + A*cos(m*theta)*cos(n*phi)",
        "B": B, "A": A, "m": M_MODE, "n": N_MODE,
        "initial_state_norm": initial_scale,
        "qubits": n_qubits, "vertices": len(u0),
        "classical_runtime_seconds": classical_runtime,
        "total_case_runtime_seconds": time.perf_counter() - started,
    }
    return metadata, vqite_rows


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
        for target_time in TARGETS:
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
                    "mean_successful_fidelity": float(np.mean([x[0]["fidelity"] for x in outcomes])),
                    "std_successful_fidelity": float(np.std([x[0]["fidelity"] for x in outcomes], ddof=1)) if len(outcomes) > 1 else 0.0,
                    "global_phase_aligned_error": phase_aligned_error(exact_padded, fitted_state),
                    "initial_state_fidelity_to_exact": fidelity(phi0, exact_padded),
                    "oracle_fidelity_to_initial": fidelity(phi0, fitted_state),
                    "best_iterations": best_result["iterations"],
                    "best_converged": best_result["converged"],
                    "total_runtime_seconds": sum(float(x[0]["runtime_seconds"]) for x in outcomes),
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
                    vs = z[f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}_vqite"][ix]
                    row["vqite_fidelity_to_exact"] = fidelity(exact_padded, vs)
                    row["vqite_fidelity_to_oracle"] = fidelity(fitted_state, vs)
                tangents.append({"case_key": key, **tangent})
                print(f"Fourier oracle beta={beta:g} {nt}x{nphi} s={target_time:g} d={depth} "
                      f"F={best_result['fidelity']:.7f} converged={best_result['converged']}", flush=True)
    np.savez_compressed(DATA / "oracle_states_and_parameters.npz", **states,
                        **{"theta_" + k: v for k, v in parameters.items()})
    return summaries, restart_rows, tangents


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
    args = parser.parse_args()
    B, A, M_MODE, N_MODE = args.B, args.A, args.m, args.n
    ORACLE_RESTARTS, ORACLE_MAX_ITERATIONS = args.restarts, args.max_iterations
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
    case_metadata, vqite_rows = [], []
    started = time.perf_counter()
    for index, (beta, (nt, nphi)) in enumerate((b, mesh) for b in BETAS for mesh in MESHES):
        meta, rows = compute_case(beta, nt, nphi, args.seed + index)
        case_metadata.append(meta)
        vqite_rows.extend(rows)
        print(f"Fourier VQITE beta={beta:g} mesh={nt}x{nphi} complete", flush=True)
    if args.skip_oracle:
        oracle_rows, restart_rows, tangent_rows = [], [], []
    else:
        oracle_rows, restart_rows, tangent_rows = run_oracles(
            args.restarts, args.max_iterations, args.seed, [(b, nt, np_) for b in BETAS for nt, np_ in MESHES])
    make_outputs(vqite_rows, oracle_rows, restart_rows, tangent_rows, case_metadata)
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
