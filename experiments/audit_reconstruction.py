"""Audit t=0 reconstruction and the saved first VQITE timestep.

This diagnostic reads and writes only its dedicated audit CSVs. Circuit states
are obtained from the existing PennyLane QNode; no gates are applied to a
NumPy statevector here.
"""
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
from shell_reference import X_SRC
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.fourier_initial import fourier_initial_condition
from bqp.observables import norm_retention_from_energies
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error


BETAS = (0.0, 0.2)
MESHES = ((8, 16), (16, 32))
DT = 0.05
DATA = ROOT / "results" / "data"
FOURIER_DATA = DATA / "fourier" / "depth_1_to_4"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no diagnostic rows for {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def initial_field(kind: str, beta: float, nt: int, nphi: int,
                  masses: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if kind == "gaussian":
        u0, psi0 = initial_state(xyz, masses)
        return np.asarray(u0, dtype=float), np.asarray(psi0, dtype=float)
    if kind == "fourier":
        _, _, u0 = fourier_initial_condition(nt, nphi)
        return np.asarray(u0, dtype=float), np.sqrt(masses) * u0
    raise ValueError(f"unknown initial field: {kind}")


def physical_errors(u_rec: np.ndarray, psi_rec: np.ndarray,
                    u0: np.ndarray, psi0: np.ndarray,
                    masses: np.ndarray) -> dict:
    du = u_rec - u0
    dpsi = psi_rec - psi0
    base_psi = float(np.linalg.norm(psi0))
    base_u = float(np.linalg.norm(u0))
    weighted_error = float(np.sqrt(np.sum(masses * np.abs(du) ** 2)))
    weighted_base = float(np.sqrt(np.sum(masses * np.abs(u0) ** 2)))
    energy_rec = float(np.sum(masses * np.abs(u_rec) ** 2))
    energy_ref = float(np.vdot(psi0, psi0).real)
    return {
        "psi_abs_error_l2": float(np.linalg.norm(dpsi)),
        "psi_relative_error_l2": float(np.linalg.norm(dpsi) / base_psi),
        "psi_max_abs_component_error": float(np.max(np.abs(dpsi))),
        "u_abs_error_l2": float(np.linalg.norm(du)),
        "u_relative_error_l2": float(np.linalg.norm(du) / base_u),
        "u_max_abs_component_error": float(np.max(np.abs(du))),
        "u_mass_weighted_relative_error": weighted_error / weighted_base,
        "energy_rec": energy_rec,
        "energy_reference": energy_ref,
        "energy_identity_abs_error": abs(energy_rec - energy_ref),
        "energy_identity_relative_error": abs(energy_rec - energy_ref) / energy_ref,
        "psi_max_abs_imaginary_residual": float(np.max(np.abs(np.imag(psi_rec)))),
        "u_max_abs_imaginary_residual": float(np.max(np.abs(np.imag(u_rec)))),
    }


def t0_diagnostics() -> list[dict]:
    rows = []
    for kind in ("gaussian", "fourier"):
        for beta in BETAS:
            for nt, nphi in MESHES:
                xyz, triangles = build_mesh(beta, nt, nphi)
                _, masses, operator = build_operators(xyz, triangles)
                u0, psi0 = initial_field(kind, beta, nt, nphi, masses, xyz)
                phi0, initial_norm, n_qubits = normalize_initial_amplitudes(psi0)
                ansatz = HardwareEfficientAnsatz(phi0, 1, operator, seed=20261125)
                zero_parameters = np.zeros(ansatz.n_parameters)
                qstate = ansatz.state(zero_parameters)
                n = len(masses)
                R0 = float(norm_retention_from_energies(
                    np.array([0.0, DT]), np.array([
                        np.vdot(phi0, operator @ phi0).real,
                        np.vdot(phi0, operator @ phi0).real,
                    ]))[0])
                psi_rec = initial_norm * R0 * qstate[:n]
                u_rec = psi_rec / np.sqrt(masses)
                state_error = qstate - np.pad(phi0, (0, qstate.size - n))
                overlap = np.vdot(np.pad(phi0, (0, qstate.size - n)), qstate)
                errors = physical_errors(u_rec, psi_rec, u0, psi0, masses)
                rows.append({
                    "initial_condition": kind, "beta": beta,
                    "n_theta": nt, "n_phi": nphi, "vertices": n,
                    "qubits": n_qubits, "state_dimension": qstate.size,
                    "padded_amplitudes": qstate.size - n,
                    "initial_physical_norm_r0": initial_norm,
                    "circuit_state_norm": float(np.linalg.norm(qstate)),
                    "R0": R0, "R0_abs_error_from_one": abs(R0 - 1.0),
                    "statevector_raw_abs_error_l2": float(np.linalg.norm(state_error)),
                    "statevector_raw_max_abs_error": float(np.max(np.abs(state_error))),
                    "statevector_phase_aligned_error": phase_aligned_error(
                        np.pad(phi0, (0, qstate.size - n)), qstate),
                    "statevector_global_phase_rad": float(np.angle(overlap)),
                    "max_abs_component_invariant_error": float(np.max(np.abs(
                        psi_rec - np.sqrt(masses) * u0))),
                    **errors,
                })
    return rows


def first_step_diagnostics() -> list[dict]:
    rows = []
    for kind in ("gaussian", "fourier"):
        for beta in BETAS:
            for nt, nphi in MESHES:
                xyz, triangles = build_mesh(beta, nt, nphi)
                _, masses, operator = build_operators(xyz, triangles)
                u0, psi0 = initial_field(kind, beta, nt, nphi, masses, xyz)
                phi0, initial_norm, n_qubits = normalize_initial_amplitudes(psi0)
                exact0 = np.asarray(psi0, dtype=np.complex128)
                exact1 = expm_multiply(-DT * operator, psi0)
                exact_norm0 = float(np.linalg.norm(exact0))
                exact_norm1 = float(np.linalg.norm(exact1))
                exact_phi0 = exact0 / exact_norm0
                exact_phi1 = exact1 / exact_norm1
                exact_energies = np.asarray([
                    float(np.real(np.vdot(state, operator @ state)))
                    for state in (exact_phi0, exact_phi1)
                ])
                exact_trapezoid_retention = float(norm_retention_from_energies(
                    np.array([0.0, DT]), exact_energies)[1])

                if kind == "gaussian":
                    depths = (1, 2)
                    path = DATA
                else:
                    depths = (1, 2, 3, 4)
                    path = FOURIER_DATA
                for depth in depths:
                    filename = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}.npz" if kind == "gaussian" else f"trajectory_b{beta:g}_{nt}x{nphi}.npz"
                    trajectory_path = path / filename
                    if not trajectory_path.exists():
                        raise FileNotFoundError(trajectory_path)
                    with np.load(trajectory_path) as archive:
                        times = np.asarray(archive["times"], dtype=float)
                        if not np.allclose(times[:2], [0.0, DT], atol=1e-14, rtol=0):
                            raise ValueError(f"unexpected first trajectory times in {trajectory_path}")
                        if kind == "gaussian":
                            phi_states = np.asarray(archive["vqite_states"][:2], dtype=np.complex128)
                            retention = np.asarray(archive["vqite_norm"][:2], dtype=float)
                            stored_energies = np.asarray(archive["vqite_energy"][:2], dtype=float)
                            stored_physical = None
                        else:
                            prefix = f"trajectory_b{beta:g}_{nt}x{nphi}_d{depth}"
                            phi_states = np.asarray(archive[prefix + "_vqite"][:2], dtype=np.complex128)
                            retention = np.asarray(archive[prefix + "_vqite_norm"][:2], dtype=float)
                            stored_physical = np.asarray(archive[prefix + "_vqite_physical"][:2], dtype=np.complex128)
                            stored_energies = None

                    energies = np.asarray([
                        float(np.real(np.vdot(state, operator @ state)))
                        for state in phi_states
                    ])
                    if stored_energies is not None:
                        energy_source = "saved PennyLane expectation"
                        energy_gap = float(np.max(np.abs(stored_energies - energies)))
                        integration_energies = stored_energies
                    else:
                        energy_source = "independent sparse expectation of saved PennyLane state"
                        energy_gap = 0.0
                        integration_energies = energies
                    retention_expected = norm_retention_from_energies(
                        np.array([0.0, DT]), integration_energies)
                    psi_rec0 = initial_norm * retention[0] * phi_states[0, :len(masses)]
                    u_rec0 = psi_rec0 / np.sqrt(masses)
                    psi_rec1 = initial_norm * retention[1] * phi_states[1, :len(masses)]
                    u_rec1 = psi_rec1 / np.sqrt(masses)
                    errors0 = physical_errors(u_rec0, psi_rec0, u0, psi0, masses)
                    errors1 = physical_errors(u_rec1, psi_rec1, exact1 / np.sqrt(masses), exact1, masses)
                    overlap = np.vdot(exact_phi1, phi_states[1, :len(masses)])
                    row = {
                        "initial_condition": kind, "beta": beta,
                        "n_theta": nt, "n_phi": nphi, "depth": depth,
                        "time_s": DT, "vertices": len(masses),
                        "qubits": n_qubits,
                        "initial_physical_norm_r0": initial_norm,
                        "R0_saved": float(retention[0]),
                        "R0_abs_error_from_one": abs(float(retention[0]) - 1.0),
                        "R1_saved": float(retention[1]),
                        "R1_from_trapezoid_energy": float(retention_expected[1]),
                        "R1_integration_abs_error": abs(float(retention[1] - retention_expected[1])),
                        "R1_integration_relative_error": abs(float(retention[1] - retention_expected[1])) / abs(float(retention_expected[1])),
                        "energy_source": energy_source,
                        "saved_vs_recomputed_energy_max_abs_error": energy_gap,
                        "energy_t0": float(integration_energies[0]),
                        "energy_dt": float(integration_energies[1]),
                        "classical_energy_t0": float(exact_energies[0]),
                        "classical_energy_dt": float(exact_energies[1]),
                        "vqite_energy_t0_abs_error_vs_classical": abs(
                            float(integration_energies[0] - exact_energies[0])),
                        "vqite_energy_dt_abs_error_vs_classical": abs(
                            float(integration_energies[1] - exact_energies[1])),
                        "classical_exact_trapezoid_R1": exact_trapezoid_retention,
                        "classical_trapezoid_abs_error_vs_exact_R1": abs(
                            exact_trapezoid_retention - exact_norm1 / exact_norm0),
                        "vqite_R1_abs_error_vs_classical_trapezoid": abs(
                            float(retention[1]) - exact_trapezoid_retention),
                        "circuit_state_norm_t0": float(np.linalg.norm(phi_states[0])),
                        "circuit_state_norm_dt": float(np.linalg.norm(phi_states[1])),
                        "exact_physical_norm_dt": exact_norm1,
                        "reconstructed_physical_norm_dt": float(np.linalg.norm(psi_rec1)),
                        "exact_norm_retention_dt": exact_norm1 / exact_norm0,
                        "reconstructed_norm_retention_dt": float(retention[1]),
                        "norm_retention_vs_classical_abs_error": abs(
                            float(retention[1]) - exact_norm1 / exact_norm0),
                        "normalized_state_fidelity_vs_classical": float(abs(overlap) ** 2),
                        "normalized_state_raw_error_l2": float(np.linalg.norm(
                            phi_states[1, :len(masses)] - exact_phi1)),
                        "normalized_state_phase_aligned_error": phase_aligned_error(
                            exact_phi1, phi_states[1, :len(masses)]),
                        "normalized_state_global_phase_rad": float(np.angle(overlap)),
                        "t0_psi_relative_error": errors0["psi_relative_error_l2"],
                        "t0_u_relative_error": errors0["u_relative_error_l2"],
                        "first_step_psi_relative_error_vs_classical": errors1["psi_relative_error_l2"],
                        "first_step_u_relative_error_vs_classical": errors1["u_relative_error_l2"],
                        "first_step_u_mass_weighted_relative_error_vs_classical": errors1["u_mass_weighted_relative_error"],
                        "first_step_u_max_abs_error_vs_classical": errors1["u_max_abs_component_error"],
                        "first_step_u_max_abs_imaginary_residual": float(np.max(np.abs(np.imag(u_rec1)))),
                        "first_step_psi_max_abs_imaginary_residual": float(np.max(np.abs(np.imag(psi_rec1)))),
                        "stored_physical_state_reconstruction_max_abs_error": (
                            float(np.max(np.abs(stored_physical[0] - psi_rec0)))
                            if stored_physical is not None else "not stored"),
                    }
                    rows.append(row)
    return rows


def main() -> None:
    t0_rows = t0_diagnostics()
    first_rows = first_step_diagnostics()
    write_csv(DATA / "reconstruction_t0_diagnostics.csv", t0_rows)
    write_csv(DATA / "reconstruction_first_step_diagnostics.csv", first_rows)
    print(f"t=0 diagnostics: {len(t0_rows)} rows")
    print(f"first-step diagnostics: {len(first_rows)} rows")


if __name__ == "__main__":
    main()
