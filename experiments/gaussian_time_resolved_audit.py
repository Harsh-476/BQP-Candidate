"""Gaussian-only time-resolved VQITE norm, state, and direction audit.

The existing PennyLane ansatz and production McLachlan functions are called
without changing their settings. New artifacts are isolated in the requested
Gaussian audit CSV/figure paths; original trajectories are read-only.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.expressibility import fidelity
from bqp.mclachlan import metric_and_force, solve_metric
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error
from bqp.observables import norm_retention_from_energies


BETAS = (0.0, 0.2)
MESHES = ((8, 16), (16, 32))
DEPTHS = (1, 2)
DT = 0.05
FINAL_TIME = 1.0
TIMES = np.arange(round(FINAL_TIME / DT) + 1) * DT
DATA = ROOT / "results" / "data"
FIGURES = ROOT / "results" / "figures"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def safe_relative_error(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 1e-14 else float("nan")


def direction_angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return float("nan")
    cosine = float(np.real(np.vdot(a, b)) / (na * nb))
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def horizontal_tangents(state: np.ndarray, derivatives: np.ndarray) -> np.ndarray:
    overlap = derivatives.conj() @ state
    return derivatives - overlap.conj()[:, None] * state[None, :]


def relative_complex_error(candidate: np.ndarray, reference: np.ndarray) -> float:
    return safe_relative_error(float(np.linalg.norm(candidate - reference)),
                               float(np.linalg.norm(reference)))


def run_configuration(beta: float, nt: int, nphi: int, depth: int,
                      case_index: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    xyz, triangles = build_mesh(beta, nt, nphi)
    _, masses, operator = build_operators(xyz, triangles)
    u0, psi0 = initial_state(xyz, masses)
    phi0, initial_norm, n_qubits = normalize_initial_amplitudes(psi0)
    # Match the existing production call: seed 7, default ring connectivity,
    # truncated-SVD solver, rcond=1e-10, and default regularization argument.
    ansatz = HardwareEfficientAnsatz(phi0, depth, operator, seed=7)
    theta = np.zeros(ansatz.n_parameters)
    exact_states = np.asarray([expm_multiply(-float(t) * operator, psi0) for t in TIMES])
    exact_norms = np.linalg.norm(exact_states, axis=1)
    exact_retention = exact_norms / initial_norm
    exact_normalized = exact_states / exact_norms[:, None]
    exact_energies = np.asarray([
        float(np.real(np.vdot(q, operator @ q))) for q in exact_normalized
    ])
    exact_direction = np.asarray([
        -(operator @ q - energy * q)
        for q, energy in zip(exact_normalized, exact_energies)
    ])

    states, energies = [], []
    norm_rows, direction_rows, state_rows, metrics = [], [], [], []
    step_records = []
    started = time.perf_counter()
    for k, t in enumerate(TIMES):
        state = ansatz.state(theta)
        derivatives = ansatz.derivatives(theta)
        energy = ansatz.energy(theta)
        energy_gradient = ansatz.energy_gradient(theta)
        metric, force, energy = metric_and_force(state, derivatives, energy, energy_gradient)
        horizontal = horizontal_tangents(state, derivatives)
        target_direction = -(operator @ state - energy * state)
        velocity, solver_info = solve_metric(metric, force, "truncated_svd", 1e-10, 1e-8)
        mclachlan_direction = velocity @ horizontal

        singular = np.asarray(solver_info["singular_values"], dtype=float)
        cutoff = 1e-10 * singular[0] if singular.size else 0.0
        retained = singular[singular > cutoff]
        raw_condition = (float(singular[0] / singular[-1])
                         if singular.size and singular[-1] > 0 else float("inf"))
        effective_condition = (float(retained[0] / retained[-1])
                               if retained.size else float("inf"))
        tangent_error = relative_complex_error(mclachlan_direction, target_direction)
        classical_error = relative_complex_error(mclachlan_direction, exact_direction[k])
        c_norm = float(np.linalg.norm(force))
        linear_residual = safe_relative_error(
            float(np.linalg.norm(metric @ velocity + force)), c_norm)
        update_norm = float(DT * np.linalg.norm(velocity)) if k < len(TIMES) - 1 else float("nan")

        states.append(state)
        energies.append(float(energy))
        step_records.append({
            "theta": theta.copy(), "state": state.copy(),
            "derivatives": derivatives.copy(), "metric": metric.copy(),
            "force": force.copy(), "velocity": velocity.copy(),
            "solver": solver_info, "target_direction": target_direction.copy(),
            "mclachlan_direction": mclachlan_direction.copy(),
            "tangent_error": tangent_error, "classical_error": classical_error,
            "angle": direction_angle(exact_direction[k], mclachlan_direction),
            "linear_residual": linear_residual, "raw_condition": raw_condition,
            "effective_condition": effective_condition, "update_norm": update_norm,
            "singular": singular.copy(),
        })
        if k < len(TIMES) - 1:
            theta = theta + DT * velocity

    states = np.asarray(states)
    energies = np.asarray(energies)
    vqite_retention = norm_retention_from_energies(TIMES, energies)
    exact_energy_trapezoid = norm_retention_from_energies(TIMES, exact_energies)
    vqite_trapezoid = norm_retention_from_energies(TIMES, energies)
    for k, t in enumerate(TIMES):
        state = states[k]
        reconstructed = initial_norm * vqite_retention[k] * state[:len(masses)]
        temperature = reconstructed / np.sqrt(masses)
        exact = exact_states[k]
        exact_u = exact / np.sqrt(masses)
        phase_overlap = np.vdot(exact_normalized[k], state[:len(masses)])
        phase = float(np.angle(phase_overlap))
        raw_state_error = relative_complex_error(state[:len(masses)], exact_normalized[k])
        state_err_aligned = phase_aligned_error(exact_normalized[k], state[:len(masses)])
        reconstructed_norm = initial_norm * vqite_retention[k]
        norm_error = abs(reconstructed_norm - exact_norms[k])
        norm_rows.append({
            "beta": beta, "n_theta": nt, "n_phi": nphi, "depth": depth,
            "s": float(t), "initial_norm": initial_norm,
            "vqite_retention": float(vqite_retention[k]),
            "exact_retention": float(exact_retention[k]),
            "reconstructed_physical_norm": reconstructed_norm,
            "exact_physical_norm": float(exact_norms[k]),
            "retention_error_abs": abs(float(vqite_retention[k] - exact_retention[k])),
            "physical_norm_error_abs": norm_error,
            "physical_norm_error_relative": safe_relative_error(norm_error, float(exact_norms[k])),
            "vqite_energy": float(energies[k]),
            "exact_energy": float(exact_energies[k]),
            "energy_error_abs": abs(float(energies[k] - exact_energies[k])),
            "exact_energy_trapezoid_retention": float(exact_energy_trapezoid[k]),
            "vqite_energy_trapezoid_retention": float(vqite_trapezoid[k]),
            "delta_log_vqite_retention": (float(np.log(vqite_retention[k]) - np.log(vqite_retention[k-1])) if k else 0.0),
            "trapezoid_log_increment": (-float(.5 * DT * (energies[k-1] + energies[k])) if k else 0.0),
            "log_increment_consistency_abs_error": (abs(float(np.log(vqite_retention[k]) - np.log(vqite_retention[k-1]) + .5 * DT * (energies[k-1] + energies[k]))) if k else 0.0),
        })
        direction = step_records[k]
        direction_rows.append({
            "beta": beta, "n_theta": nt, "n_phi": nphi, "depth": depth,
            "s": float(t), "tangent_projection_error": direction["tangent_error"],
            "classical_direction_error": direction["classical_error"],
            "direction_angle_rad": direction["angle"],
            "exact_direction_norm": float(np.linalg.norm(exact_direction[k])),
            "vqite_target_direction_norm": float(np.linalg.norm(direction["target_direction"])),
            "mclachlan_direction_norm": float(np.linalg.norm(direction["mclachlan_direction"])),
            "metric_raw_condition_number": direction["raw_condition"],
            "metric_effective_condition_number": direction["effective_condition"],
            "numerical_rank": int(direction["solver"]["rank"]),
            "parameter_count": ansatz.n_parameters,
            "linear_system_relative_residual": direction["linear_residual"],
            "parameter_update_norm": direction["update_norm"],
            "metric_singular_values": json.dumps(direction["singular"].tolist()),
            "svd_relative_cutoff": 1e-10,
        })
        state_rows.append({
            "beta": beta, "n_theta": nt, "n_phi": nphi, "depth": depth,
            "s": float(t), "normalized_state_error": state_err_aligned,
            "normalized_state_raw_error": raw_state_error,
            "normalized_fidelity": fidelity(exact_normalized[k], state[:len(masses)]),
            "physical_transformed_state_error": relative_complex_error(reconstructed, exact),
            "physical_temperature_error": relative_complex_error(temperature, exact_u),
            "mass_weighted_temperature_error": safe_relative_error(
                float(np.sqrt(np.sum(masses * np.abs(temperature - exact_u) ** 2))),
                float(np.sqrt(np.sum(masses * np.abs(exact_u) ** 2)))),
            "global_phase_rad": phase,
            "vqite_temperature_max_abs_imaginary": float(np.max(np.abs(np.imag(temperature)))),
            "reconstructed_temperature_max_abs_error": float(np.max(np.abs(temperature - exact_u))),
        })

    metadata = {
        "beta": beta, "n_theta": nt, "n_phi": nphi, "depth": depth,
        "qubits": n_qubits, "parameters": ansatz.n_parameters,
        "runtime_seconds": time.perf_counter() - started,
        "solver": "truncated_svd", "rcond": 1e-10,
        "connectivity": "ring", "seed": 7,
        "max_linear_residual": max(r["linear_residual"] for r in step_records if np.isfinite(r["linear_residual"])),
    }
    return norm_rows, direction_rows, state_rows, metadata


def make_figures(norm_rows: list[dict], direction_rows: list[dict],
                 state_rows: list[dict]) -> None:
    cases = [(b, nt, nphi, d) for b in BETAS for nt, nphi in MESHES for d in DEPTHS]
    colors = {1: "#2878b5", 2: "#d55e00"}
    plot_specs = [
        ("gaussian_norm_retention_vs_time.png", "vqite_retention", "exact_retention", "Norm retention", False),
        ("gaussian_physical_norm_vs_time.png", "reconstructed_physical_norm", "exact_physical_norm", "Physical norm", False),
        ("gaussian_energy_vs_time.png", "vqite_energy", "exact_energy", "Energy expectation", False),
    ]
    FIGURES.mkdir(parents=True, exist_ok=True)
    for filename, vfield, efield, ylabel, _ in plot_specs:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for ax, (beta, nt, nphi) in zip(axes.flat, [(b, *mesh) for b in BETAS for mesh in MESHES]):
            for depth in DEPTHS:
                rows = [r for r in norm_rows if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi and int(r["depth"]) == depth]
                rows.sort(key=lambda x: float(x["s"]))
                ax.plot([float(r["s"]) for r in rows], [float(r[vfield]) for r in rows], color=colors[depth], label=f"VQITE d{depth}")
            exact_rows = [r for r in norm_rows if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi and int(r["depth"]) == 1]
            exact_rows.sort(key=lambda x: float(x["s"]))
            ax.plot([float(r["s"]) for r in exact_rows], [float(r[efield]) for r in exact_rows], "k--", label="exact classical")
            ax.set_title(f"beta={beta:g}, {nt}x{nphi}"); ax.set_ylabel(ylabel); ax.grid(alpha=.25)
        for ax in axes[-1, :]: ax.set_xlabel("evolution time s")
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=170); plt.close(fig)

    for filename, field, ylabel in (
        ("gaussian_tangent_error_vs_time.png", "tangent_projection_error", "Tangent-space projection error"),
        ("gaussian_direction_error_vs_time.png", "classical_direction_error", "Error versus exact classical direction"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for ax, (beta, nt, nphi) in zip(axes.flat, [(b, *mesh) for b in BETAS for mesh in MESHES]):
            for depth in DEPTHS:
                rows = [r for r in direction_rows if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi and int(r["depth"]) == depth]
                rows.sort(key=lambda x: float(x["s"]))
                ax.plot([float(r["s"]) for r in rows], [float(r[field]) for r in rows], color=colors[depth], label=f"depth {depth}")
            ax.set_title(f"beta={beta:g}, {nt}x{nphi}"); ax.set_ylabel(ylabel); ax.grid(alpha=.25)
        for ax in axes[-1, :]: ax.set_xlabel("evolution time s")
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=170); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, [(b, *mesh) for b in BETAS for mesh in MESHES]):
        for depth in DEPTHS:
            rows = [r for r in state_rows if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi and int(r["depth"]) == depth]
            rows.sort(key=lambda x: float(x["s"]))
            ax.plot([float(r["s"]) for r in rows], [float(r["normalized_state_error"]) for r in rows], color=colors[depth], label=f"normalized d{depth}")
            ax.plot([float(r["s"]) for r in rows], [float(r["physical_transformed_state_error"]) for r in rows], color=colors[depth], linestyle="--", label=f"psi d{depth}")
            ax.plot([float(r["s"]) for r in rows], [float(r["physical_temperature_error"]) for r in rows], color=colors[depth], linestyle=":", label=f"u d{depth}")
        ax.set_title(f"beta={beta:g}, {nt}x{nphi}"); ax.set_ylabel("relative error"); ax.grid(alpha=.25)
    for ax in axes[-1, :]: ax.set_xlabel("evolution time s")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIGURES / "gaussian_state_error_vs_time.png", dpi=170); plt.close(fig)


def main() -> None:
    all_norm, all_direction, all_state, metadata = [], [], [], []
    for case_index, (beta, (nt, nphi), depth) in enumerate(
            (b, mesh, d) for b in BETAS for mesh in MESHES for d in DEPTHS):
        norm_rows, direction_rows, state_rows, meta = run_configuration(
            beta, nt, nphi, depth, case_index)
        all_norm.extend(norm_rows); all_direction.extend(direction_rows)
        all_state.extend(state_rows); metadata.append(meta)
        # Checkpoint after each Gaussian run so an interrupted audit can resume
        # from saved diagnostic output without touching production trajectories.
        write_csv(DATA / "gaussian_time_resolved_norm.csv", all_norm)
        write_csv(DATA / "gaussian_time_resolved_direction.csv", all_direction)
        write_csv(DATA / "gaussian_time_resolved_state_error.csv", all_state)
        write_csv(DATA / "gaussian_time_resolved_metadata.csv", metadata)
        print(f"Gaussian audit beta={beta:g} mesh={nt}x{nphi} depth={depth} complete", flush=True)
    make_figures(all_norm, all_direction, all_state)


if __name__ == "__main__":
    main()
