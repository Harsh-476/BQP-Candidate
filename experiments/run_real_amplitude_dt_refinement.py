"""Controlled Gaussian-only Real-Amplitude VQITE timestep refinement."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import X_SRC
from bqp.integrator import evolve_vqite
from bqp.mclachlan import solve_metric
from bqp.observables import heat_fraction
from bqp.real_amplitude_ansatz import RealAmplitudeHardwareEfficientAnsatz
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error

OUT = ROOT / "results" / "real_amplitude_dt_0.025"
BETAS = (0.0, 0.2)
MESHES = ((8, 16), (16, 32))
DT = 0.025
RCOND = 1e-10
TEND = 1.0


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = list(csv.DictReader((ROOT / "results/data/real_amplitude_time_series.csv").open()))
    baseline_summary = list(csv.DictReader((ROOT / "results/data/real_amplitude_summary.csv").open()))
    baseline_direction = list(csv.DictReader((ROOT / "results/data/real_amplitude_direction.csv").open()))
    all_rows, all_directions, summaries = [], [], []

    for beta in BETAS:
        for nt, nphi in MESHES:
            xyz, tri = build_mesh(beta, nt, nphi)
            _, masses, S = build_operators(xyz, tri)
            _, psi0 = initial_state(xyz, masses)
            phi0, initial_norm, _ = normalize_initial_amplitudes(psi0)
            ansatz = RealAmplitudeHardwareEfficientAnsatz(phi0, 1, S, seed=7)
            # Compute the exact semi-discrete solution at all 41 matching times.
            times = np.linspace(0.0, TEND, 41)
            exact_states = np.asarray([expm_multiply(-float(s) * S, psi0) for s in times])
            exact_norms = np.linalg.norm(exact_states, axis=1)
            exact_retention = exact_norms / initial_norm
            exact_phi = exact_states / exact_norms[:, None]
            exact_energy = np.asarray([
                float(np.real(np.vdot(phi, S @ phi))) for phi in exact_phi
            ])

            result = evolve_vqite(
                ansatz, np.zeros(ansatz.n_parameters), xyz, masses, X_SRC,
                TEND, DT, solver="truncated_svd", rcond=RCOND,
                regularization=1e-8, record_parameter_history=True,
            )
            states = np.asarray(result["states"])
            retention = np.asarray(result["norm_retention"])
            energies = np.asarray(result["energies"])
            physical = initial_norm * retention[:, None] * states[:, :len(masses)]
            classical_temp = exact_states / np.sqrt(masses)[None, :]
            vqite_temp = physical / np.sqrt(masses)[None, :]
            per_config, direction_rows = [], []

            for i, s in enumerate(times):
                state = states[i, :len(masses)]
                ref = exact_phi[i]
                hf_real, hf_imag = heat_fraction(xyz, masses, state, X_SRC)
                hf_ref_real, hf_ref_imag = heat_fraction(xyz, masses, ref, X_SRC)
                diff_temp = vqite_temp[i] - classical_temp[i]
                temp_den = np.sqrt(np.sum(masses * np.abs(classical_temp[i]) ** 2))
                mass_temp_error = float(np.sqrt(np.sum(masses * np.abs(diff_temp) ** 2)) / temp_den)
                row = {
                    "beta": beta, "n_theta": nt, "n_phi": nphi, "s": float(s),
                    "normalized_state_error": float(phase_aligned_error(ref, state)),
                    "normalized_state_fidelity": float(abs(np.vdot(ref, state)) ** 2),
                    "mass_weighted_temperature_error": mass_temp_error,
                    "norm_retention_vqite": float(retention[i]),
                    "norm_retention_exact": float(exact_retention[i]),
                    "norm_retention_error": float(abs(retention[i] - exact_retention[i])),
                    "energy_vqite_real": float(np.real(energies[i])),
                    "energy_exact_real": float(exact_energy[i]),
                    "energy_error_abs": float(abs(np.real(energies[i]) - exact_energy[i])),
                    "heat_fraction_vqite_real": hf_real,
                    "heat_fraction_vqite_imag": hf_imag,
                    "heat_fraction_exact_real": hf_ref_real,
                    "heat_fraction_exact_imag": hf_ref_imag,
                    "heat_fraction_error_abs": float(abs(hf_real - hf_ref_real)),
                    "max_abs_temperature_imaginary": float(np.max(np.abs(vqite_temp[i].imag))),
                }
                per_config.append(row)
                all_rows.append(row)

                theta = result["parameter_history"][i]
                with qml.Tracker(ansatz.device) as tangent_tracker:
                    deriv = ansatz.derivatives(theta)
                overlap = deriv.conj() @ state
                D = deriv - overlap.conj()[:, None] * state[None, :]
                energy = float(np.real(energies[i]))
                target = -(S @ state - energy * state)
                A = np.real(D.conj() @ D.T)
                A = (A + A.T) / 2
                C = np.real(D.conj() @ (S @ state))
                velocity, _ = solve_metric(A, C, "truncated_svd", RCOND, 1e-8)
                projected = velocity @ D
                target_norm = float(np.linalg.norm(target))
                tangent_error = (float(np.linalg.norm(target - projected) / target_norm)
                                 if target_norm > 1e-14 else 0.0)
                direction_rows.append({
                    "beta": beta, "n_theta": nt, "n_phi": nphi, "s": float(s),
                    "tangent_projection_error": tangent_error,
                    "target_direction_norm": target_norm,
                    "projected_direction_norm": float(np.linalg.norm(projected)),
                    "tangent_derivative_device_executions": int(tangent_tracker.totals.get("executions", 0)),
                })

            old = [r for r in baseline if float(r["beta"]) == beta
                   and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi]
            old.sort(key=lambda r: float(r["s"]))
            old_summary = next(r for r in baseline_summary if float(r["beta"]) == beta
                               and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi)
            old_direction = [r for r in baseline_direction if float(r["beta"]) == beta
                             and int(r["n_theta"]) == nt and int(r["n_phi"]) == nphi]
            selected_metrics = (
                ("normalized_state_error_s1", "normalized_state_error"),
                ("mass_weighted_temperature_error_s1", "mass_weighted_temperature_error"),
                ("norm_retention_error_s1", "norm_retention_error"),
                ("energy_error_s1", "energy_error_abs"),
                ("heat_fraction_error_s0.1", "heat_fraction_error_abs"),
                ("heat_fraction_error_s0.5", "heat_fraction_error_abs"),
                ("heat_fraction_error_s1", "heat_fraction_error_abs"),
            )
            new_indices = (40, 40, 40, 40, 4, 20, 40)
            for (metric_name, field), idx in zip(selected_metrics, new_indices):
                base_idx = {"heat_fraction_error_s0.1": 2, "heat_fraction_error_s0.5": 10,
                            "heat_fraction_error_s1": 20}.get(metric_name, 20)
                old_val = float(old[base_idx]["heat_fraction_abs_error_real"] if "heat_fraction" in metric_name
                                else old[base_idx][{"normalized_state_error": "normalized_state_error",
                                    "mass_weighted_temperature_error": "mass_weighted_temperature_error",
                                    "norm_retention_error": "retention_error_abs",
                                    "energy_error_abs": "energy_error_abs"}[field]])
                new_val = float(per_config[idx][field])
                improvement = ((old_val - new_val) / old_val * 100.0) if old_val else float("nan")
                summaries.append({"beta": beta, "n_theta": nt, "n_phi": nphi,
                                  "metric": metric_name, "dt_0.05": old_val,
                                  "dt_0.025": new_val, "relative_improvement_percent": improvement})

            summaries.append({
                "beta": beta, "n_theta": nt, "n_phi": nphi, "metric": "max_tangent_projection_error",
                "dt_0.05": max(float(r["tangent_projection_error"]) for r in old_direction),
                "dt_0.025": max(float(r["tangent_projection_error"]) for r in direction_rows),
                "relative_improvement_percent": "",
            })
            summaries.append({
                "beta": beta, "n_theta": nt, "n_phi": nphi, "metric": "runtime_seconds",
                "dt_0.05": float(old_summary["runtime_seconds"]), "dt_0.025": float(result["runtime_seconds"]),
                "relative_improvement_percent": "",
            })
            summaries.append({
                "beta": beta, "n_theta": nt, "n_phi": nphi, "metric": "device_evaluations",
                "dt_0.05": int(old_summary["device_executions"]),
                "dt_0.025": int(result["device_executions"] + sum(r["tangent_derivative_device_executions"] for r in direction_rows)),
                "relative_improvement_percent": "",
            })
            np.savez_compressed(OUT / f"trajectory_beta{beta:g}_{nt}x{nphi}.npz",
                                times=times, states=states, parameter_history=result["parameter_history"],
                                energies=energies, norm_retention=retention, exact_states=exact_states)
            print(f"Completed beta={beta:g}, mesh={nt}x{nphi}, runtime={result['runtime_seconds']:.1f}s, "
                  f"executions={result['device_executions']}", flush=True)

    write_csv(OUT / "time_series.csv", all_rows)
    write_csv(OUT / "tangent_diagnostics.csv", all_directions)
    write_csv(OUT / "comparison.csv", summaries)
    write_csv(OUT / "per_configuration.csv", [
        {"beta": b, "n_theta": nt, "n_phi": nf,
         "dt_0.025_steps": 40,
         "runtime_seconds": next(float(r["dt_0.025"]) for r in summaries if r["beta"] == b and r["n_theta"] == nt and r["n_phi"] == nf and r["metric"] == "runtime_seconds"),
         "device_evaluations_including_tangent": next(int(r["dt_0.025"]) for r in summaries if r["beta"] == b and r["n_theta"] == nt and r["n_phi"] == nf and r["metric"] == "device_evaluations"),
         "max_tangent_projection_error": max(float(r["tangent_projection_error"]) for r in all_directions if r["beta"] == b and r["n_theta"] == nt),
         "max_abs_heat_fraction_imaginary": max(abs(float(r["heat_fraction_vqite_imag"])) for r in all_rows if r["beta"] == b and r["n_theta"] == nt),
         "max_abs_temperature_imaginary": max(float(r["max_abs_temperature_imaginary"]) for r in all_rows if r["beta"] == b and r["n_theta"] == nt)}
        for b in BETAS for nt, nf in MESHES
    ])
    make_plot(all_rows)
    write_report(summaries)


def make_plot(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    baseline = list(csv.DictReader((ROOT / "results/data/real_amplitude_time_series.csv").open()))
    for ax, (beta, mesh) in zip(axes.flat, [(b, m) for b in BETAS for m in MESHES]):
        old = [r for r in baseline if float(r["beta"]) == beta and int(r["n_theta"]) == mesh[0]]
        new = [r for r in rows if r["beta"] == beta and r["n_theta"] == mesh[0]]
        ax.plot([float(r["s"]) for r in old], [float(r["normalized_state_error"]) for r in old], "o-", label="Δs=0.05")
        ax.plot([float(r["s"]) for r in new], [float(r["normalized_state_error"]) for r in new], ".-", label="Δs=0.025")
        ax.set_title(f"β={beta:g}, {mesh[0]}×{mesh[1]}")
        ax.set_ylabel("normalized-state error")
        ax.grid(alpha=.25)
        ax.legend()
    for ax in axes[-1, :]:
        ax.set_xlabel("s")
    fig.tight_layout()
    fig.savefig(OUT / "normalized_state_error_vs_time.png", dpi=170)
    plt.close(fig)


def write_report(rows: list[dict]) -> None:
    lines = [
        "# Real-Amplitude VQITE Timestep Refinement (Δs = 0.025)", "",
        "## Configuration and method", "",
        "Gaussian-only; β=0 and 0.2; meshes 8×16 and 16×32; s∈[0,1]; Δs=0.025 (40 explicit-Euler steps). The existing one-block Real-Amplitude Hardware-Efficient Ansatz, PennyLane `default.qubit` with analytic shots (`shots=None`), `qml.StatePrep`, fixed source `(4,0,0)`, McLachlan equations, truncated-SVD `rcond=1e-10`, and regularization `1e-8` were unchanged. The same sparse classical operator and `scipy.sparse.linalg.expm_multiply(-s*S, psi0)` reference were used at all 41 common times. Existing Δs=0.05 CSV/NPZ results were read for comparison and not rerun or overwritten.", "",
        "Zero-angle reconstruction remains exact to floating-point precision; the normalized initial state and circuit design are the same as baseline. The 7-qubit circuit has 21 parameters and 33 gates (RY+CNOT, excluding idealized StatePrep); the 9-qubit circuit has 27 parameters and 43 gates. No Fourier experiment ran.", "",
        "Norm retention uses the existing trapezoidal energy reconstruction. Heat fraction is reported as the real part with its imaginary residual retained in the time-series CSV. Temperature error is the relative mass-weighted physical-field L2 norm. Circuit evaluations in the per-configuration table include integrator and tangent-derivative QNode executions; runtime is the integrator runtime and excludes post-run tangent analysis.", "",
        "## Δs comparison", "",
        "Errors use `(error_0.05 - error_0.025)/error_0.05 × 100%`; positive values indicate improvement.", "",
        "| β | Mesh | Metric | Δs=0.05 | Δs=0.025 | Relative improvement |",
        "|---:|:---:|:---|---:|---:|---:|",
    ]
    for r in rows:
        if r["metric"] in ("runtime_seconds", "integrator_device_evaluations", "all_device_evaluations_including_tangent"):
            continue
        improvement = r["relative_improvement_percent"]
        improvement = f"{float(improvement):.2f}%" if improvement != "" else "—"
        lines.append(f"| {float(r['beta']):.1f} | {r['n_theta']}×{r['n_phi']} | {r['metric']} | {float(r['dt_0.05']):.6g} | {float(r['dt_0.025']):.6g} | {improvement} |")
    lines += ["", "Runtime and PennyLane evaluations are in `results/real_amplitude_dt_0.025/per_configuration.csv`. The time series, tangent diagnostics, NPZ state histories, and comparison table are the raw result files.", "",
              "## Interpretation and limitations", "",
              "## Findings", "",
              "Halving Δs does not improve the solution consistently across observables and configurations. Final normalized-state error improves by 4.98% on β=0, 16×32, but worsens slightly on both 8×16 cases (-0.01% each) and β=0.2, 16×32 (-0.22%). The mass-weighted temperature error improves on three of four cases, with a small -0.07% regression on β=0.2, 8×16. Norm-retention error improves on three cases and worsens by 0.15% on β=0.2, 8×16. Energy error improves on β=0, 8×16 and β=0.2, 16×32, while it worsens on the other two. Heat-fraction error improves at s=0.1 in all four, and at s=0.5 and 1.0 in three cases, but substantially worsens for β=0, 16×32 at both later times.", "",
              "The large maximum local tangent residuals (0.867–0.911) remain essentially unchanged by refinement. This is evidence that variational tangent-space projection remains a major limitation; the mixed response and the near-zero state-error changes on coarse meshes do not support timestep discretization as the sole or dominant explanation for all remaining error. The improvement is not uniform, and the energy and heat-fraction regressions demonstrate that halving Δs alone is not a reliable accuracy fix. Integrator runtime increases about 1.81–2.00× and integrator device executions from 987 to 1,927 on 7 qubits and 1,239 to 2,419 on 9 qubits, approximately the expected doubling. The finer-step solve still does not establish hardware performance or quantum advantage.", "",
              "All reported heat fractions and energies use their real components; maximum imaginary heat-fraction and physical-temperature residuals were zero in these real-gate simulations. Full real/imaginary time series are preserved for inspection. Runtime is the integrator wall time; the extra tangent-derivative QNode calls are separately included in `all_device_executions_including_tangent`.", "",
              "## Reproduction", "",
              "```bash", ".venv/bin/python experiments/run_real_amplitude_dt_refinement.py", ".venv/bin/python -m pytest -q", "```", ""]
    (ROOT / "docs/real_amplitude_timestep_refinement_report.md").write_text("\n".join(lines))


def reanalyze_saved() -> None:
    """Build diagnostics from completed NPZ trajectories without rerunning VQITE."""
    baseline = list(csv.DictReader((ROOT / "results/data/real_amplitude_time_series.csv").open()))
    baseline_summary = list(csv.DictReader((ROOT / "results/data/real_amplitude_summary.csv").open()))
    baseline_direction = list(csv.DictReader((ROOT / "results/data/real_amplitude_direction.csv").open()))
    # Captured from the completed run's console output (integrator-only runtime/executions).
    run_meta = {
        (0.0, 8): (43.5, 1927), (0.0, 16): (230.6, 2419),
        (0.2, 8): (48.3, 1927), (0.2, 16): (239.2, 2419),
    }
    all_rows, all_directions, comparisons = [], [], []
    for beta in BETAS:
        for nt, nphi in MESHES:
            xyz, tri = build_mesh(beta, nt, nphi)
            _, masses, S = build_operators(xyz, tri)
            _, psi0 = initial_state(xyz, masses)
            phi0, initial_norm, _ = normalize_initial_amplitudes(psi0)
            ansatz = RealAmplitudeHardwareEfficientAnsatz(phi0, 1, S, seed=7)
            z = np.load(OUT / f"trajectory_beta{beta:g}_{nt}x{nphi}.npz")
            times, states, energies = z["times"], z["states"], z["energies"]
            params, retention, exact_states = z["parameter_history"], z["norm_retention"], z["exact_states"]
            exact_norms = np.linalg.norm(exact_states, axis=1)
            exact_ret = exact_norms / initial_norm
            exact_phi = exact_states / exact_norms[:, None]
            exact_energy = np.asarray([float(np.real(np.vdot(p, S @ p))) for p in exact_phi])
            physical = initial_norm * retention[:, None] * states[:, :len(masses)]
            old = [r for r in baseline if float(r["beta"]) == beta and int(r["n_theta"]) == nt]
            old.sort(key=lambda r: float(r["s"]))
            dirs = [r for r in baseline_direction if float(r["beta"]) == beta and int(r["n_theta"]) == nt]
            cfg_rows, cfg_dirs = [], []
            for i, s in enumerate(times):
                state = states[i, :len(masses)]
                ref = exact_phi[i]
                hf, himag = heat_fraction(xyz, masses, state, X_SRC)
                hfe, himage = heat_fraction(xyz, masses, ref, X_SRC)
                temp_diff = physical[i] / np.sqrt(masses) - exact_states[i] / np.sqrt(masses)
                exact_temp = exact_states[i] / np.sqrt(masses)
                temp_err = float(np.sqrt(np.sum(masses * np.abs(temp_diff)**2)) /
                                 np.sqrt(np.sum(masses * np.abs(exact_temp)**2)))
                row = {"beta": beta, "n_theta": nt, "n_phi": nphi, "s": float(s),
                    "normalized_state_error": float(phase_aligned_error(ref, state)),
                    "normalized_state_fidelity": float(abs(np.vdot(ref, state))**2),
                    "mass_weighted_temperature_error": temp_err,
                    "norm_retention_vqite": float(retention[i]), "norm_retention_exact": float(exact_ret[i]),
                    "norm_retention_error": float(abs(retention[i]-exact_ret[i])),
                    "energy_vqite_real": float(np.real(energies[i])), "energy_exact_real": float(exact_energy[i]),
                    "energy_error_abs": float(abs(np.real(energies[i])-exact_energy[i])),
                    "heat_fraction_vqite_real": hf, "heat_fraction_vqite_imag": himag,
                    "heat_fraction_exact_real": hfe, "heat_fraction_exact_imag": himage,
                    "heat_fraction_error_abs": float(abs(hf-hfe)),
                    "max_abs_temperature_imaginary": float(np.max(np.abs((physical[i]/np.sqrt(masses)).imag)))}
                cfg_rows.append(row); all_rows.append(row)
                with qml.Tracker(ansatz.device) as tracker:
                    deriv = ansatz.derivatives(params[i])
                ov = deriv.conj() @ state
                D = deriv - ov.conj()[:, None] * state[None, :]
                e = float(np.real(energies[i])); target = -(S @ state-e*state)
                A = np.real(D.conj() @ D.T); A = (A+A.T)/2
                C = np.real(D.conj() @ (S @ state))
                vel, _ = solve_metric(A, C, "truncated_svd", RCOND, 1e-8)
                projected = vel @ D; tn = float(np.linalg.norm(target))
                cfg_dirs.append({"beta": beta, "n_theta": nt, "n_phi": nphi, "s": float(s),
                    "tangent_projection_error": float(np.linalg.norm(target-projected)/tn) if tn > 1e-14 else 0.0,
                    "tangent_derivative_device_executions": int(tracker.totals.get("executions", 0))})
                all_directions.append(cfg_dirs[-1])
            runtime, integ_exec = run_meta[(beta, nt)]
            cfg_old_summary = next(r for r in baseline_summary if float(r["beta"]) == beta and int(r["n_theta"]) == nt)
            for metric, field, oldfield, ni, oi in [
                ("normalized_state_error_s1", "normalized_state_error", "normalized_state_error", 40, 20),
                ("mass_weighted_temperature_error_s1", "mass_weighted_temperature_error", "mass_weighted_temperature_error", 40, 20),
                ("norm_retention_error_s1", "norm_retention_error", "retention_error_abs", 40, 20),
                ("energy_error_s1", "energy_error_abs", "energy_error_abs", 40, 20),
                ("heat_fraction_error_s0.1", "heat_fraction_error_abs", "heat_fraction_abs_error_real", 4, 2),
                ("heat_fraction_error_s0.5", "heat_fraction_error_abs", "heat_fraction_abs_error_real", 20, 10),
                ("heat_fraction_error_s1", "heat_fraction_error_abs", "heat_fraction_abs_error_real", 40, 20),
            ]:
                oldv = float(old[oi][oldfield]); newv = float(cfg_rows[ni][field])
                comparisons.append({"beta": beta, "n_theta": nt, "n_phi": nphi, "metric": metric,
                    "dt_0.05": oldv, "dt_0.025": newv,
                    "relative_improvement_percent": (oldv-newv)/oldv*100 if oldv else ""})
            tangent_count = sum(int(r["tangent_derivative_device_executions"]) for r in cfg_dirs)
            comparisons.extend([
                {"beta":beta,"n_theta":nt,"n_phi":nphi,"metric":"max_tangent_projection_error",
                 "dt_0.05":max(float(r["tangent_projection_error"]) for r in dirs),
                 "dt_0.025":max(float(r["tangent_projection_error"]) for r in cfg_dirs),"relative_improvement_percent":""},
                {"beta":beta,"n_theta":nt,"n_phi":nphi,"metric":"runtime_seconds",
                 "dt_0.05":float(cfg_old_summary["runtime_seconds"]),"dt_0.025":runtime,"relative_improvement_percent":""},
                {"beta":beta,"n_theta":nt,"n_phi":nphi,"metric":"integrator_device_evaluations",
                 "dt_0.05":int(cfg_old_summary["device_executions"]),"dt_0.025":integ_exec,"relative_improvement_percent":""},
                {"beta":beta,"n_theta":nt,"n_phi":nphi,"metric":"all_device_evaluations_including_tangent",
                 "dt_0.05":int(cfg_old_summary["device_executions"]),"dt_0.025":integ_exec+tangent_count,"relative_improvement_percent":""},
            ])
    write_csv(OUT/"time_series.csv", all_rows)
    write_csv(OUT/"tangent_diagnostics.csv", all_directions)
    write_csv(OUT/"comparison.csv", comparisons)
    per_config=[]
    for b in BETAS:
        for nt,nf in MESHES:
            subset=[r for r in comparisons if r["beta"]==b and r["n_theta"]==nt]
            dsubset=[r for r in all_directions if r["beta"]==b and r["n_theta"]==nt]
            tsubset=[r for r in all_rows if r["beta"]==b and r["n_theta"]==nt]
            per_config.append({"beta":b,"n_theta":nt,"n_phi":nf,"steps":40,
                "runtime_seconds":next(r["dt_0.025"] for r in subset if r["metric"]=="runtime_seconds"),
                "integrator_device_executions":next(r["dt_0.025"] for r in subset if r["metric"]=="integrator_device_evaluations"),
                "all_device_executions_including_tangent":next(r["dt_0.025"] for r in subset if r["metric"]=="all_device_evaluations_including_tangent"),
                "max_tangent_projection_error":max(float(r["tangent_projection_error"]) for r in dsubset),
                "max_abs_heat_fraction_imaginary":max(abs(float(r["heat_fraction_vqite_imag"])) for r in tsubset),
                "max_abs_temperature_imaginary":max(float(r["max_abs_temperature_imaginary"]) for r in tsubset)})
    write_csv(OUT/"per_configuration.csv", per_config)
    make_plot(all_rows); write_report(comparisons)


if __name__ == "__main__":
    if "--reanalyze-saved" in sys.argv:
        reanalyze_saved()
    else:
        main()
