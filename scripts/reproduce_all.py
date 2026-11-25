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


def main() -> None:
    run_classical_validation()
    run_experiments()
    run_diagnostics()
    names = make_figures()
    write_report()
    build_pdf()
    print("Generated figures:", ", ".join(names))
    print("Generated docs/technical_report.md")


if __name__ == "__main__":
    main()
