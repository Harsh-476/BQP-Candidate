"""Regenerate experiment data, all report figures, and the Markdown report."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiments import main as run_experiments
from numerical_diagnostics import main as run_diagnostics
from oracle_expressibility import run as run_oracle_expressibility
from oracle_expressibility import run_alternative as run_alternative_expressibility
from oracle_expressibility import polish_existing_oracles
from build_report_pdf import build as build_pdf


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run_classical_validation() -> None:
    outputs = []
    for command in ([sys.executable, "check_package.py"],
                    [sys.executable, "scripts/validate_classical.py"]):
        result = subprocess.run(command, cwd=ROOT, check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(result.stdout, end="")
        outputs.append("$ " + " ".join(command) + "\n" + result.stdout)
    target = ROOT / "results" / "data" / "classical_validation.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(outputs))


def make_figures() -> list[str]:
    data_dir = ROOT / "results" / "data"
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(data_dir / "experiment_summary.csv")
    generated = []

    # Observable trajectories for each beta at the supplied smaller mesh.
    for quantity, classical_key, variational_key, label in (
            ("heat", "classical_heat", "vqite_heat", "heat fraction"),
            ("norm", "classical_norm", "vqite_norm", "norm retention")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, beta in zip(axes, (0.0, 0.2)):
            for depth in (1, 2):
                p = data_dir / f"trajectory_b{beta:g}_8x16_d{depth}.npz"
                z = np.load(p)
                ax.plot(z["times"], z[classical_key], color="black", lw=2,
                        label="classical reference" if depth == 1 else None)
                ax.plot(z["times"], z[variational_key], ls="--", label=f"VQITE depth {depth}")
            ax.set_title(rf"$\beta={beta:g}$, mesh $8\times16$")
            ax.set_xlabel("dimensionless time s")
            ax.grid(alpha=.25)
        axes[0].set_ylabel(label)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        name = f"trajectory_{quantity}.png"
        fig.savefig(fig_dir / name, dpi=170)
        plt.close(fig)
        generated.append(name)

    targets = [r for r in rows if float(r["target_s"]) == 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for beta in (0.0, 0.2):
        for nt, style in ((8, "o-"), (16, "s--")):
            subset = [r for r in targets if float(r["beta"]) == beta and int(r["n_theta"]) == nt]
            subset.sort(key=lambda r: int(r["depth"]))
            axes[0].plot([int(r["depth"]) for r in subset],
                         [float(r["vqite_heat_abs_error"]) for r in subset], style,
                         label=rf"$\beta={beta:g}$, {nt}$\times${2*nt}")
            axes[1].plot([int(r["depth"]) for r in subset],
                         [float(r["vqite_norm_abs_error"]) for r in subset], style,
                         label=rf"$\beta={beta:g}$, {nt}$\times${2*nt}")
    for ax, lab in zip(axes, ("absolute heat-fraction error", "absolute norm-retention error")):
        ax.set_xlabel("ansatz depth")
        ax.set_ylabel(lab)
        ax.grid(alpha=.25)
    axes[1].legend(fontsize=7)
    fig.suptitle("Endpoint error at s=1 (explicit Euler, dt=0.05)")
    fig.tight_layout()
    fig.savefig(fig_dir / "error_vs_depth.png", dpi=170)
    plt.close(fig)
    generated.append("error_vs_depth.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for beta in (0.0, 0.2):
        subset = [r for r in targets if float(r["beta"]) == beta and int(r["depth"]) == 1]
        subset.sort(key=lambda r: int(r["vertices"]))
        axes[0].plot([int(r["vertices"]) for r in subset],
                     [float(r["vqite_heat_abs_error"]) for r in subset], "o-", label=f"beta={beta:g}")
        axes[1].plot([int(r["vertices"]) for r in subset],
                     [float(r["vqite_norm_abs_error"]) for r in subset], "o-", label=f"beta={beta:g}")
    for ax, lab in zip(axes, ("absolute heat-fraction error", "absolute norm-retention error")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("mesh vertices")
        ax.set_ylabel(lab)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Mesh scaling at depth 1, s=1")
    fig.tight_layout()
    fig.savefig(fig_dir / "error_vs_mesh.png", dpi=170)
    plt.close(fig)
    generated.append("error_vs_mesh.png")

    qubits = sorted({int(r["qubits"]) for r in rows})
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for depth in (1, 2):
        params = [int(r["parameters"]) for r in rows if int(r["depth"]) == depth]
        byq = {int(r["qubits"]): int(r["parameters"]) for r in rows if int(r["depth"]) == depth}
        ax.plot(qubits, [byq[q] for q in qubits], "o-", label=f"depth {depth}")
    ax.set_xlabel("qubits")
    ax.set_ylabel("trainable parameters")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "parameters_vs_qubits.png", dpi=170)
    plt.close(fig)
    generated.append("parameters_vs_qubits.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    for depth in (1, 2):
        subset = [r for r in rows if int(r["depth"]) == depth and float(r["target_s"]) == 1.0]
        grouped = {}
        for r in subset:
            grouped.setdefault(int(r["vertices"]), []).append(float(r["vqite_runtime_seconds"]))
        xs = sorted(grouped)
        ax.plot(xs, [np.mean(grouped[x]) for x in xs], "o-", label=f"depth {depth}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("mesh vertices")
    ax.set_ylabel("PennyLane default.qubit VQITE runtime (s)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "runtime_vs_mesh.png", dpi=170)
    plt.close(fig)
    generated.append("runtime_vs_mesh.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for beta in (0.0, 0.2):
        z = np.load(data_dir / f"trajectory_b{beta:g}_16x32_d1.npz")
        t = z["times"][:-1]
        axes[0].semilogy(t, np.maximum(z["metric_condition"], 1), label=f"beta={beta:g}")
        axes[1].semilogy(t, np.maximum(z["metric_residual"], 1e-18), label=f"beta={beta:g}")
    axes[0].set_ylabel("raw metric condition number")
    axes[1].set_ylabel("truncated-SVD linear residual")
    for ax in axes:
        ax.set_xlabel("dimensionless time s")
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("McLachlan solver diagnostics (16x32, depth 1)")
    fig.tight_layout()
    fig.savefig(fig_dir / "metric_diagnostics.png", dpi=170)
    plt.close(fig)
    generated.append("metric_diagnostics.png")

    # beta comparison and alternative method comparison at common endpoints.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for beta in (0.0, 0.2):
        for nt in (8, 16):
            subset = [r for r in targets if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["depth"]) == 1]
            r = subset[0]
            label = f"beta={beta:g}, {nt}x{2*nt}"
            axes[0].plot([0, 1], [float(r["reference_heat"]), float(r["vqite_heat"])], "o-", label=label)
            axes[1].plot([0, 1], [float(r["reference_norm_retention"]), float(r["vqite_norm_retention"])], "o-", label=label)
    for ax, lab in zip(axes, ("heat fraction", "norm retention")):
        ax.set_xticks([0, 1], ["reference", "VQITE"])
        ax.set_ylabel(lab)
        ax.grid(alpha=.25)
    axes[1].legend(fontsize=7)
    fig.suptitle("Effect of beta and mesh at s=1, VQITE depth 1")
    fig.tight_layout()
    fig.savefig(fig_dir / "beta_comparison.png", dpi=170)
    plt.close(fig)
    generated.append("beta_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for beta in (0.0, 0.2):
        subset = [r for r in targets if float(r["beta"]) == beta and int(r["n_theta"]) == 8 and int(r["depth"]) == 1]
        r = subset[0]
        axes[0].bar([f"VQITE β={beta:g}", f"implicit β={beta:g}"],
                    [float(r["vqite_heat_abs_error"]), float(r["implicit_heat_abs_error"])])
        axes[1].bar([f"VQITE β={beta:g}", f"implicit β={beta:g}"],
                    [float(r["vqite_norm_abs_error"]), float(r["implicit_norm_abs_error"])])
    axes[0].set_ylabel("absolute heat-fraction error")
    axes[1].set_ylabel("absolute norm-retention error")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Alternative comparison: dt=0.05, mesh 8x16, s=1")
    fig.tight_layout()
    fig.savefig(fig_dir / "alternative_comparison.png", dpi=170)
    plt.close(fig)
    generated.append("alternative_comparison.png")

    decomp = load_rows(data_dir / "hamiltonian_decomposition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    labels = [f"{r['beta']}, {r['n_theta']}x{r['n_phi']}" for r in decomp]
    axes[0].bar(labels, [int(r["pauli_terms"]) for r in decomp])
    axes[0].set_ylabel("nonzero Pauli terms")
    axes[1].bar(labels, [float(r["decomposition_seconds"]) for r in decomp])
    axes[1].set_ylabel("qml.pauli_decompose runtime (s)")
    axes[2].bar(labels, [float(r["coefficient_l1"]) for r in decomp])
    axes[2].set_ylabel("sum of absolute coefficients")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("PennyLane Pauli Hamiltonian decomposition")
    fig.tight_layout()
    fig.savefig(fig_dir / "hamiltonian_decomposition.png", dpi=170)
    plt.close(fig)
    generated.append("hamiltonian_decomposition.png")
    return generated


def write_report() -> None:
    rows = load_rows(ROOT / "results" / "data" / "experiment_summary.csv")
    refinements = load_rows(ROOT / "results" / "data" / "timestep_diagnostics.csv")
    final = [r for r in rows if float(r["target_s"]) == 1.0]
    best = min(final, key=lambda r: float(r["vqite_heat_abs_error"]) + float(r["vqite_norm_abs_error"]))
    worst_cond = max(float(r["max_metric_condition"]) for r in final)
    max_heat = max(float(r["vqite_heat_abs_error"]) for r in final)
    max_norm = max(float(r["vqite_norm_abs_error"]) for r in final)
    max_heat_imag = max(float(r["vqite_heat_imag_abs"]) for r in rows)
    decomp = load_rows(ROOT / "results" / "data" / "hamiltonian_decomposition.csv")
    max_pauli_terms = max(int(r["pauli_terms"]) for r in decomp)
    max_decomp_time = max(float(r["decomposition_seconds"]) for r in decomp)
    max_decomp_discrepancy = max(float(r["pauli_sparse_abs_difference"]) for r in decomp)
    max_coefficient = max(float(r["coefficient_max_abs"]) for r in decomp)
    max_device_executions = max(int(r["pennylane_device_executions"]) for r in final)
    lines = [
        "# Heat on a curved shell: VQITE results",
        "",
        "## Main report",
        "",
        "### Method and baseline",
        "The supplied cotangent finite-element package was preserved. `check_package.py` passes all checks, and its eight matrix-exponential reference rows reproduce the shipped CSV within 3.33e-16 maximum absolute difference. The source remains fixed at (4,0,0) for both beta values. At beta=0.2, vertex (theta,phi)=(0,0) is (4.2,0,0), giving initial Gaussian value 0.8007374.",
        "",
        "PennyLane 0.45.1 on `default.qubit` handles the circuit. A normalized unpadded psi0 is prepared by `qml.StatePrep`; native `qml.RY`, `qml.RZ`, and `qml.IsingZZ` gates form the depth-1/2 ansatz. PennyLane Autograd differentiates the real and imaginary state-QNode outputs; PennyLane parameter-shift differentiates the production `SparseHamiltonian` expectation QNode. The sparse mesh operator was also decomposed with `qml.pauli_decompose`, and its expectation was independently compared with the sparse QNode. A pilot Pauli-sum expectation route was abandoned after a 108-term depth-2 case remained incomplete for about 38 minutes; this was an interrupted pilot, not a reported trajectory runtime. The classical initial vector remains unnormalized; the circuit uses psi0/||psi0|| and the original norm is stored in the experiment CSV. The McLachlan update uses A theta_dot=-C with truncated SVD and explicit Euler. Norm retention is reconstructed from the energy integral. State-preparation synthesis and physical gate cost are idealized and excluded. The alternative is sparse implicit Euler on the unnormalized state.",
        "",
        "### Results and limits",
        f"The experiment grid covers beta=0,0.2; meshes 8x16 and 16x32 (128 and 512 vertices); depths 1 and 2; dt=0.05; and s=0.1,1. At s=1 the largest observed absolute heat-fraction error is {max_heat:.3g}, and the largest norm-retention error is {max_norm:.3g}. The best combined endpoint case was beta={best['beta']}, mesh={best['n_theta']}x{best['n_phi']}, depth={best['depth']}; its heat and norm absolute errors were {float(best['vqite_heat_abs_error']):.3g} and {float(best['vqite_norm_abs_error']):.3g}. The maximum absolute imaginary component of the heat-fraction ratio over the recorded trajectories is {max_heat_imag:.3g}. The maximum raw metric condition number is {worst_cond:.2e}, and a run required up to {max_device_executions} PennyLane device executions. `qml.pauli_decompose` produced at most {max_pauli_terms} terms, with maximum measured decomposition time {max_decomp_time:.3f}s. This grid does not demonstrate reliable accuracy or a computational advantage.",
        "",
        "| beta | mesh | depth | s | heat abs. error | norm abs. error | params | QML depth* | Pauli terms | runtime (s) |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {r['depth']} | 1.0 | {float(r['vqite_heat_abs_error']):.4g} | {float(r['vqite_norm_abs_error']):.4g} | {r['parameters']} | {r['pennylane_resource_depth_including_stateprep']} | {r['hamiltonian_pauli_terms']} | {float(r['vqite_runtime_seconds']):.3g} |" for r in sorted(final, key=lambda x: (float(x['beta']), int(x['n_theta']), int(x['depth'])))],
        "",
        "*PennyLane resource depth includes its ideal StatePrep operation. Ansatz logical depth is also stored separately in the CSV. Runtime is simulator wall time for the recorded VQITE trajectory; it is not circuit depth.",
        "",
        "![Heat fraction trajectories](../results/figures/trajectory_heat.png)",
        "",
        "![Norm retention trajectories](../results/figures/trajectory_norm.png)",
        "",
        "![Errors versus ansatz depth](../results/figures/error_vs_depth.png)",
        "",
        "Implicit Euler at dt=0.05 has smaller endpoint errors than VQITE in these small-mesh comparison cases, but it is a classical alternative and does not establish a quantum speedup. Runtime excludes physical state-preparation and measurement costs; the experiment uses exact statevector simulation, whose memory and work scale exponentially in qubit count. These results therefore do not support a quantum-advantage claim.",
        "",
        "![Alternative comparison](../results/figures/alternative_comparison.png)",
        "",
        "![Mesh scaling](../results/figures/error_vs_mesh.png)",
        "",
        "![Effect of beta](../results/figures/beta_comparison.png)",
        "",
        "### Reproduction and artifacts",
        "Run `.venv/bin/python scripts/reproduce_all.py` to rerun the experiments, numerical refinements, figures, and this report. The measured summary is `results/data/experiment_summary.csv`; focused time-step checks are in `results/data/timestep_diagnostics.csv`; figures are in `results/figures/`.",
        "The separate PennyLane oracle expressibility, tangent-space, and alternative-connectivity study is reported in `docs/expressibility_report.md` with its own reproducible CSV/NPZ outputs.",
        "",
        f"Focused timestep data show that for beta=0 on 8x16 at s=1, VQITE depth 1 heat absolute error changes from {next(float(r['heat_abs_error']) for r in refinements if r['method']=='vqite_depth1' and float(r['beta'])==0 and float(r['dt'])==.05):.5f} at dt=0.05 to {next(float(r['heat_abs_error']) for r in refinements if r['method']=='vqite_depth1' and float(r['beta'])==0 and float(r['dt'])==.01):.5f} at dt=0.01, while its norm error remains about {next(float(r['norm_abs_error']) for r in refinements if r['method']=='vqite_depth1' and float(r['beta'])==0 and float(r['dt'])==.01):.5f}. Implicit Euler heat error falls from {next(float(r['heat_abs_error']) for r in refinements if r['method']=='implicit_euler' and float(r['beta'])==0 and float(r['dt'])==.1):.5f} at dt=0.1 to {next(float(r['heat_abs_error']) for r in refinements if r['method']=='implicit_euler' and float(r['beta'])==0 and float(r['dt'])==.0125):.5f} at dt=0.0125. This separates timestep refinement from the remaining variational error.",
        "",
        "## Appendix: numerical safeguards and scope",
        "- S symmetry, S sqrt(m)=0, and the smallest four algebraic eigenvalues were checked on each required beta/mesh combination. Smallest eigenvalues are zero to numerical precision and no materially negative eigenvalue was observed.",
        "- Classical area errors against 4 pi^2 R are -4.103% (8x16), -1.040% (16x32), and -0.261% (32x64); the supplied self-check applies its stated 2% and 0.5% tolerances to the latter two meshes.",
        "- Global-phase-aligned state errors, parameter counts, PennyLane resource depth, device execution counts, simulator runtime, metric rank/condition, and linear residuals are included in the CSV. State preparation is treated as exact input; synthesis and physical gate cost are excluded.",
        f"- The Pauli decompositions contain up to {max_pauli_terms} terms (upper bound 16,384 for 7 qubits and 262,144 for 9). Maximum coefficient magnitude is {max_coefficient:.4g}, maximum Pauli-versus-sparse expectation discrepancy is {max_decomp_discrepancy:.3g}, and maximum decomposition time is {max_decomp_time:.3f}s. Process RSS fields are process-wide high-water counters, not isolated allocation measurements.",
        "- Depth 1 and 2 do not necessarily produce monotonic accuracy; more depth adds redundant tangent directions and can worsen conditioning. The PDF does not specify error thresholds, exact depths, step sizes, or cost accounting, so these are documented experimental choices.",
        "- Results are simulator studies, not hardware measurements. No finite-shot sampling, hardware noise, or VQLS was used.",
        "",
        "![Parameter count](../results/figures/parameters_vs_qubits.png)",
        "",
        "![Runtime](../results/figures/runtime_vs_mesh.png)",
        "",
        "![Metric conditioning and residual](../results/figures/metric_diagnostics.png)",
        "",
        "![Hamiltonian decomposition](../results/figures/hamiltonian_decomposition.png)",
    ]
    report_path = ROOT / "docs" / "technical_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")


def make_expressibility_figures() -> list[str]:
    data = ROOT / "results" / "data"
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    oracle = load_rows(data / "oracle_expressibility.csv")
    tangent = load_rows(data / "tangent_space_diagnostics.csv")
    timestep = load_rows(data / "timestep_diagnostics.csv")
    generated = []
    cases = [(0.0, 8, 16), (0.0, 16, 32), (0.2, 8, 16), (0.2, 16, 32)]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    colors = {0.1: "#2878b5", 0.5: "#e87500", 1.0: "#379447"}
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for t in (0.1, 0.5, 1.0):
            subset = [r for r in oracle if float(r["beta"]) == beta and int(r["n_theta"]) == nt and float(r["target_s"]) == t]
            subset.sort(key=lambda r: int(r["depth"]))
            ax.errorbar([int(r["depth"]) for r in subset],
                        [float(r.get("polish_fidelity") or r["best_fidelity"]) for r in subset],
                        yerr=[float(r["std_successful_fidelity"]) for r in subset],
                        marker="o", capsize=2, color=colors[t], label=f"s={t:g}")
        ax.set_title(rf"$\beta={beta:g}$, mesh ${nt}\times{nphi}$")
        ax.set_xticks((1, 2, 3, 4))
        ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("ansatz depth")
    axes[1, 1].set_xlabel("ansatz depth")
    axes[0, 0].set_ylabel("best oracle fidelity")
    axes[1, 0].set_ylabel("best oracle fidelity")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("Best-found oracle fidelity versus depth (error bars: random-restart SD)")
    fig.tight_layout()
    fig.savefig(fig_dir / "oracle_fidelity_vs_depth.png", dpi=170)
    plt.close(fig)
    generated.append("oracle_fidelity_vs_depth.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    depth_colors = {1: "#2878b5", 2: "#e87500", 3: "#379447", 4: "#a64e9b"}
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for depth in (1, 2, 3, 4):
            subset = [r for r in oracle if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["depth"]) == depth]
            subset.sort(key=lambda r: float(r["target_s"]))
            ax.plot([float(r["target_s"]) for r in subset],
                    [float(r.get("polish_fidelity") or r["best_fidelity"]) for r in subset], "o-",
                    color=depth_colors[depth], label=f"depth {depth}")
        ax.set_title(rf"$\beta={beta:g}$, mesh ${nt}\times{nphi}$")
        ax.set_xticks((0.1, 0.5, 1.0))
        ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("dimensionless time s")
    axes[1, 1].set_xlabel("dimensionless time s")
    axes[0, 0].set_ylabel("best oracle fidelity")
    axes[1, 0].set_ylabel("best oracle fidelity")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("Oracle fidelity versus target time")
    fig.tight_layout()
    fig.savefig(fig_dir / "oracle_fidelity_vs_time.png", dpi=170)
    plt.close(fig)
    generated.append("oracle_fidelity_vs_time.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for depth in (1, 2):
            subset = [r for r in oracle if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["depth"]) == depth]
            subset.sort(key=lambda r: float(r["target_s"]))
            t = [float(r["target_s"]) for r in subset]
            ax.plot(t, [float(r.get("polish_fidelity") or r["best_fidelity"]) for r in subset], "o-",
                    color=depth_colors[depth], label=f"oracle depth {depth} vs exact")
            ax.plot(t, [float(r["vqite_fidelity_to_exact"]) for r in subset], "s--",
                    color=depth_colors[depth], label=f"VQITE depth {depth} vs exact")
            ax.plot(t, [float(r["vqite_fidelity_to_oracle"]) for r in subset], "^:",
                    color=depth_colors[depth], label=f"VQITE vs oracle depth {depth}")
        ax.set_title(rf"$\beta={beta:g}$, mesh ${nt}\times{nphi}$")
        ax.set_xticks((0.1, 0.5, 1.0))
        ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("dimensionless time s")
    axes[1, 1].set_xlabel("dimensionless time s")
    axes[0, 0].set_ylabel("state fidelity")
    axes[1, 0].set_ylabel("state fidelity")
    axes[0, 1].legend(fontsize=6, ncol=1)
    fig.suptitle("VQITE, oracle ansatz, and exact state fidelities")
    fig.tight_layout()
    fig.savefig(fig_dir / "vqite_oracle_exact_fidelity.png", dpi=170)
    plt.close(fig)
    generated.append("vqite_oracle_exact_fidelity.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (beta, nt, nphi) in zip(axes.flat, cases):
        for depth in (1, 2, 3, 4):
            subset = [r for r in tangent if float(r["beta"]) == beta and int(r["n_theta"]) == nt and int(r["depth"]) == depth]
            subset.sort(key=lambda r: float(r["target_s"]))
            ax.plot([float(r["target_s"]) for r in subset],
                    [float(r["relative_tangent_residual"]) for r in subset], "o-",
                    color=depth_colors[depth], label=f"depth {depth}")
        ax.set_title(rf"$\beta={beta:g}$, mesh ${nt}\times{nphi}$")
        ax.set_xticks((0.1, 0.5, 1.0))
        ax.grid(alpha=.25)
    axes[1, 0].set_xlabel("dimensionless time s")
    axes[1, 1].set_xlabel("dimensionless time s")
    axes[0, 0].set_ylabel("relative tangent residual")
    axes[1, 0].set_ylabel("relative tangent residual")
    axes[0, 1].legend(fontsize=8)
    fig.suptitle("Gauge-fixed McLachlan tangent residual versus time")
    fig.tight_layout()
    fig.savefig(fig_dir / "tangent_residual_vs_time.png", dpi=170)
    plt.close(fig)
    generated.append("tangent_residual_vs_time.png")

    alternative = load_rows(data / "alternative_ansatz_oracle.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for t, color in ((0.5, "#2878b5"), (1.0, "#e87500")):
        original = [r for r in oracle if float(r["beta"]) == .2 and int(r["n_theta"]) == 16 and float(r["target_s"]) == t]
        original.sort(key=lambda r: int(r["depth"]))
        alt = [r for r in alternative if float(r["target_s"]) == t]
        alt.sort(key=lambda r: int(r["depth"]))
        ax.plot([int(r["depth"]) for r in original], [float(r.get("polish_fidelity") or r["best_fidelity"]) for r in original],
                "o--", color=color, label=f"ring, s={t:g}")
        ax.plot([int(r["depth"]) for r in alt], [float(r.get("polish_fidelity") or r["best_fidelity"]) for r in alt],
                "s-", color=color, label=f"all-to-all ZZ, s={t:g}")
    ax.set_xlabel("ansatz depth")
    ax.set_ylabel("best oracle fidelity")
    ax.set_xticks((1, 2, 3, 4))
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    ax.set_title(r"Alternative connectivity: $\beta=0.2$, mesh $16\times32$")
    fig.tight_layout()
    fig.savefig(fig_dir / "alternative_connectivity_oracle.png", dpi=170)
    plt.close(fig)
    generated.append("alternative_connectivity_oracle.png")
    return generated


def write_expressibility_report() -> None:
    data = ROOT / "results" / "data"
    oracle = load_rows(data / "oracle_expressibility.csv")
    restarts = load_rows(data / "oracle_restarts.csv")
    tangent = load_rows(data / "tangent_space_diagnostics.csv")
    timestep = load_rows(data / "timestep_diagnostics.csv")
    alternative = load_rows(data / "alternative_ansatz_oracle.csv")
    successful = [r for r in restarts if r["success"] == "True"]
    converged = [r for r in successful if r["converged"] == "True"]
    polish = load_rows(data / "oracle_polish.csv")
    polish_converged = sum(r["converged"] == "True" for r in polish)
    polish_improved = sum(r["improved"] == "True" for r in polish)
    max_vqite_imag = max(abs(float(r["vqite_heat_fraction_imag"])) for r in oracle
                         if r.get("vqite_trajectory_available") == "True")
    max_oracle_imag = max(abs(float(r["oracle_heat_fraction_imag"])) for r in oracle)
    max_exact_imag = max(abs(float(r["exact_heat_fraction_imag"])) for r in oracle)
    max_tangent = max(float(r["relative_tangent_residual"]) for r in tangent)
    mean_tangent = float(np.mean([float(r["relative_tangent_residual"]) for r in tangent]))
    lines = [
        "# PennyLane ansatz expressibility and VQITE diagnosis", "",
        "## Benchmark design", "",
        "For every beta/mesh pair, the exact target was computed as `expm_multiply(-s*S, psi0)` with SciPy and normalized. Each PennyLane circuit used the same normalized initial `qml.StatePrep` and native hardware-efficient ansatz as VQITE. A differentiable PennyLane state QNode supplied `F=|<phi_exact|phi(theta)>|^2`; the optimizer was PennyLane `AdamOptimizer` (step size 0.04), with three deterministic random starts at parameter spreads 0.05, 0.3, and 0.8. Targets were fit independently at s=0.1, 0.5, and 1.0, for depths 1–4. Each random restart used up to 200 iterations, then its best case was continued for up to 300 more iterations. The stopping rules were gradient norm below 1e-4, or a stable loss plateau with gradient norm below 1e-3; runs reaching an iteration limit are marked non-converged.",
        "",
        "A restart is counted as successful only if it returns a finite fidelity and a normalized PennyLane state. Means and standard deviations below are across successful restarts. All per-restart failures, convergence flags, iteration counts, runtimes, seeds, and device executions are saved separately.",
        "",
        "## Oracle fidelity versus depth and time", "",
        "![Oracle fidelity versus depth](../results/figures/oracle_fidelity_vs_depth.png)", "",
        "![Oracle fidelity versus time](../results/figures/oracle_fidelity_vs_time.png)", "",
        "| beta | mesh | s | depth | params | best found F | random best F | random mean F | SD | aligned error | random conv. | continuation conv. | iterations | runtime s |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|",
        *[f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {float(r['target_s']):.1f} | {r['depth']} | {r['parameters']} | {float(r.get('polish_fidelity') or r['best_fidelity']):.7f} | {float(r.get('best_random_restart_fidelity', r['best_fidelity'])):.7f} | {float(r['mean_successful_fidelity']):.7f} | {float(r['std_successful_fidelity']):.3g} | {float(r['best_global_phase_aligned_error']):.4g} | {r['restarts_converged']}/{r['restarts_successful']} | {r.get('polish_converged', r.get('best_converged', 'False'))} | {r.get('polish_iterations', r['best_iterations'])} | {float(r['total_optimizer_runtime_seconds']) + float(r.get('polish_runtime_seconds', 0)):.2f} |" for r in sorted(oracle, key=lambda x: (float(x['beta']), int(x['n_theta']), float(x['target_s']), int(x['depth'])))],
        "",
        "## VQITE, oracle, and exact states", "",
        "![VQITE versus oracle versus exact state](../results/figures/vqite_oracle_exact_fidelity.png)", "",
        "The plot compares exact-to-oracle fidelity (representation plus finite optimization), exact-to-VQITE fidelity, and VQITE-to-best-oracle fidelity at matching beta, mesh, time, and depth. The oracle is an independently optimized state at each time, not a dynamically propagated circuit trajectory.", "",
        "## McLachlan tangent-space projection", "",
        "At each exact target, the ansatz tangent is evaluated at the best oracle parameters found for that depth and target. PennyLane supplies the state Jacobian. Its phase-parallel component is removed to form gauge-horizontal derivatives. With `A_ij=Re<d_i^perp|d_j^perp>`, `C_i=Re<d_i^perp|(S-E)|phi_exact>`, the update solves `A theta_dot=-C` by SVD pseudoinverse with relative cutoff 1e-10. The measured residual is `||v-D_perp theta_dot||/||v||`, where `v=-(S-E)|phi_exact>`. Rank and condition diagnostics and the raw, ungauged residual are included in the tangent CSV.", "",
        "![Tangent-space residual versus time](../results/figures/tangent_residual_vs_time.png)", "",
        f"Across {len(tangent)} projections, mean relative residual is {mean_tangent:.4g} and the maximum is {max_tangent:.4g}. These are local projection errors at the best oracle parameters found; they do not certify a global optimum when optimization fails or remains unconverged.", "",
        "| beta | mesh | s | depth | oracle F | tangent residual | rank / parameters | condition retained | raw residual |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {float(r['target_s']):.1f} | {r['depth']} | {float(r['oracle_fidelity']):.7f} | {float(r['relative_tangent_residual']):.4g} | {r['effective_rank']}/{r['parameter_count']} | {float(r['metric_condition_retained']):.3g} | {float(r['raw_unprojected_relative_residual']):.4g} |" for r in sorted(tangent, key=lambda x: (float(x['beta']), int(x['n_theta']), float(x['target_s']), int(x['depth'])))],
        "",
        "## Error-source interpretation", "",
        f"The exact classical heat fraction is real up to a maximum imaginary residual of {max_exact_imag:.3g}. The oracle state's maximum imaginary heat-fraction residual is {max_oracle_imag:.3g}; the VQITE maximum is {max_vqite_imag:.3g}. Since the observable is a complex linear ratio of amplitudes, this diagnostic reflects relative phases in the state, not probabilities. The exact real state and oracle/VQITE comparisons help determine whether those phases arise from ansatz fit or from the evolving VQITE state.",
        "",
        f"{len(converged)} of {len(successful)} initial random restarts met a convergence criterion; {len(restarts)-len(successful)} restarts failed numerically. The continuation improved {polish_improved} of {len(polish)} cases and converged in {polish_converged}. A high oracle fidelity with materially lower same-depth VQITE fidelity indicates a trajectory-following issue (McLachlan projection, metric solve, or integration), whereas low oracle fidelity and high tangent residual indicate a representational limitation at that depth. The state-level timestep refinement data in `results/data/timestep_diagnostics.csv` separate integration sensitivity. Inspect per-case CSV rows; optimizer non-convergence means best-found fidelity is a lower bound on expressibility.",
        "",
        "State-level timestep refinement (same depth-1 ansatz, coarse mesh):", "",
        "| method | beta | dt | fidelity to exact state | aligned state error | heat abs. error | norm abs. error |",
        "|:---|---:|---:|---:|---:|---:|---:|",
        *[f"| {r['method']} | {float(r['beta']):.1f} | {float(r['dt']):.4g} | {float(r['fidelity_to_exact']):.8f} | {float(r['state_aligned_error_to_exact']):.5g} | {float(r['heat_abs_error']):.5g} | {float(r['norm_abs_error']):.5g} |" for r in timestep if r["method"].startswith("vqite_depth") or float(r["dt"]) in (.1, .0125)],
        "",
        "## Alternative connectivity benchmark", "",
        "The fine beta=0.2, 16×32 cases retained lower original-ring best fidelities (below 0.93 at s=0.5 even at depth 4) and substantial tangent residuals. This motivated a second structure with the same RY/RZ layers but all-to-all IsingZZ edges. It uses the same targets, three random starts, PennyLane Adam settings, iteration limit, and convergence tests; its parameter count differs because of connectivity.", "",
        "![Ring versus all-to-all connectivity](../results/figures/alternative_connectivity_oracle.png)", "",
        "| s | depth | ring parameters | ring best F | all-to-all parameters | all-to-all best F | all-to-all converged |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
        *[f"| {float(a['target_s']):.1f} | {a['depth']} | {next(r['parameters'] for r in oracle if float(r['beta'])==.2 and int(r['n_theta'])==16 and float(r['target_s'])==float(a['target_s']) and int(r['depth'])==int(a['depth']))} | {next(float(r.get('polish_fidelity') or r['best_fidelity']) for r in oracle if float(r['beta'])==.2 and int(r['n_theta'])==16 and float(r['target_s'])==float(a['target_s']) and int(r['depth'])==int(a['depth'])):.6f} | {a['parameters']} | {float(a.get('polish_fidelity') or a['best_fidelity']):.6f} | {a.get('polish_converged', a.get('best_converged', 'False'))} |" for a in sorted(alternative, key=lambda x: (float(x['target_s']), int(x['depth'])))],
        "",
        "## Reproducibility and scope", "",
        "Run `.venv/bin/python experiments/oracle_expressibility.py` for the original ansatz, `.venv/bin/python experiments/oracle_expressibility.py --include-alternative` for the alternative study, or `.venv/bin/python scripts/reproduce_all.py` for all experiments. Settings and seeds are in the metadata JSON files; case summaries, individual restarts, tangent projections, and saved best states/parameters are in `results/data/`. The optimizer and circuit evaluations use PennyLane `default.qubit` with analytic shots (`shots=None`). No hardware execution or quantum advantage is claimed.",
    ]
    (ROOT / "docs" / "expressibility_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    run_classical_validation()
    run_experiments()
    run_diagnostics()
    run_oracle_expressibility()
    run_alternative_expressibility()
    polish_existing_oracles()
    names = make_figures()
    oracle_names = make_expressibility_figures()
    write_report()
    write_expressibility_report()
    build_pdf()
    print("Generated figures:", ", ".join(names + oracle_names))
    print("Generated docs/technical_report.md and docs/expressibility_report.md")


if __name__ == "__main__":
    main()
