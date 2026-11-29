# Reproducibility

## Recorded environment

The currently configured project environment is `.venv/bin/python`, Python 3.12.16. Direct runtime versions read from that interpreter:

| Package | Version |
|---|---:|
| NumPy | 2.3.3 |
| SciPy | 1.16.2 |
| PennyLane | 0.45.1 |
| Matplotlib | 3.10.7 |
| pytest | 8.4.2 |
| ReportLab | 4.4.4 |
| PennyLane-Lightning (installed, unused as a device) | 0.45.0 |

The resolved package set is pinned in `requirements-lock.txt`; the direct dependencies are pinned in `requirements.txt` and `pyproject.toml`. `.vscode/settings.json` selects `.venv/bin/python`. The quantum device used by the project is PennyLane `default.qubit`, analytic mode (`shots=None`). PennyLane-Lightning is installed in the environment but is not selected for project circuit execution. This is a statevector simulation study; no hardware runs are included. State QNodes use PennyLane Autograd backpropagation; sparse-Hamiltonian expectation gradients use PennyLane parameter-shift.

## Environment setup and checks

From the repository root on a system with Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python check_package.py
.venv/bin/python scripts/validate_classical.py
```

Do not run `shell_reference.py` as a script when preserving the shipped CSV: its command-line entry point writes `reference_values.csv`. The project reproduction driver instead invokes the read-only reference API and checker.

## Experiment configurations and commands

Experiments use β=0 and 0.2 and 8×16 and 16×32 meshes. Gaussian runs use the fixed source `(4,0,0)`, Gaussian width 0.3, and the existing initial-state convention. The baseline hardware-efficient study uses depths 1 and 2 and Δs=0.05; the Real-Amplitude study uses one block and Δs=0.05; timestep refinement uses the same ansatz at Δs=0.025 for 40 steps. Oracle studies optimize exact classical targets independently. Fourier is a separate completed experiment, with data under `results/data/fourier/`.

Run specific experiments with:

```bash
# Classical validation only; these do not rewrite the reference CSV.
.venv/bin/python check_package.py
.venv/bin/python scripts/validate_classical.py

# Baseline VQITE, oracle diagnostics, plots and primary report.
.venv/bin/python scripts/reproduce_all.py

# Gaussian Real-Amplitude trajectory (Δs=0.05).
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_gaussian.py

# Real-Amplitude timestep refinement (Δs=0.025); outputs stay in their separate directory.
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_dt_refinement.py

# Rebuild refinement analysis from the already saved refined NPZ trajectories only.
MPLCONFIGDIR=.matplotlib-cache .venv/bin/python experiments/run_real_amplitude_dt_refinement.py --reanalyze-saved

# Completed Fourier experiment (separate initial condition and result directory).
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_fourier_experiment.py
```

The top-level `scripts/reproduce_all.py` and individual full-run experiment drivers regenerate outputs at their documented result paths and may overwrite those files. Review and back up any local result edits before rerunning them. The `--reanalyze-saved` refinement mode reads its saved NPZs and rewrites only the files inside `results/real_amplitude_dt_0.025/`. No experiment is needed to run tests or inspect the current result manifest.

Additional oracle options are recorded in `docs/expressibility_report.md` and `experiments/oracle_expressibility.py` help; they have longer simulator runtimes and should be launched deliberately.

## Result map

`results/manifests/experiment_manifest.csv` indexes existing configurations and their source data locations. Baseline and historical Gaussian/raw experiment outputs are retained in `results/data/` and `results/figures/`; Fourier outputs are in the corresponding `fourier/` subdirectories; the Δs=0.025 refinement is grouped in `results/real_amplitude_dt_0.025/`. Reports remain in `docs/`, and the existing generated PDF remains in `output/pdf/`.

State-preparation synthesis costs, finite-shot sampling, noise, hardware wall-clock runtime, and hardware execution are not modeled. Classical references use SciPy `expm_multiply` with the same sparse semi-discrete operator.
