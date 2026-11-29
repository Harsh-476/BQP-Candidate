# Repository cleanup report

## Scope and preservation

The audit started from 127 Git-tracked paths plus existing working-tree changes. At the outset, `src/bqp/integrator.py` was modified and many additional source, report, CSV, NPZ, and figure artifacts were untracked. Those existing research files and their paths were preserved. The supplied source package (`shell_mesh.py`, `shell_operator.py`, `shell_reference.py`, `check_package.py`, and `reference_values.csv`), historical PDF/report files, Gaussian/Fourier data and plots, and the new timestep-refinement artifacts remain available.

The initial repository already had sensible logical boundaries: supplied classical code at the root; PennyLane/VQITE components in `src/bqp/`; run drivers in `experiments/`; validation/reproduction in `scripts/`; tests, docs, and result data/figures in their own locations. A wholesale package migration would have changed established imports and many report/data paths. The architecture was therefore documented and indexed rather than moved. No mathematical methods, circuit structures, parameter settings, or experimental configurations were changed.

## Original and final structure

**Original:** root-level supplied reference package, `src/bqp/`, `experiments/`, `scripts/`, `tests/`, `docs/`, `results/data/`, `results/figures/`, `output/pdf/`, and local environment/cache directories.

**Final:** the same stable source/result layout, plus:

- Root `README.md` as the project entry point; `README_PROJECT.md` retained as a compatibility/history pointer.
- `results/manifests/experiment_manifest.csv` indexing 35 extant experiment/configuration groups without copying result files.
- `results/real_amplitude_dt_0.025/` holding its configuration, runtime record, CSV results, NPZ state histories, and plot together.
- `docs/repository_cleanup_plan.md`, `docs/experiment_log.md`, and this report.

Existing final reports were not overwritten. `docs/reproducibility.md` was updated with the observed environment and commands.

## Moves, consolidation, and deletions

- **Files moved:** 0. Legacy file paths remain stable.
- **Duplicates consolidated:** 0. A SHA-256 inventory found no byte-identical repository files (excluding `.git`, `.venv`, and caches); no scientific file was copied or deduplicated.
- **Files deleted:** 41, all generated cache content inside these 7 repository-local directories. No source, test, scientific result, report, or user document was deleted.

Cache directories removed:
- `.matplotlib-cache/`
- `.pytest_cache/`
- `__pycache__/`
- `experiments/__pycache__/`
- `scripts/__pycache__/`
- `tests/__pycache__/`
- `src/bqp/__pycache__/`

Exact generated cache files removed:
- `.matplotlib-cache/fontlist-v390.json`
- `.pytest_cache/.gitignore`
- `.pytest_cache/CACHEDIR.TAG`
- `.pytest_cache/README.md`
- `.pytest_cache/v/cache/lastfailed`
- `.pytest_cache/v/cache/nodeids`
- `__pycache__/shell_mesh.cpython-312.pyc`
- `__pycache__/shell_operator.cpython-312.pyc`
- `__pycache__/shell_reference.cpython-312.pyc`
- `experiments/__pycache__/audit_reconstruction.cpython-312.pyc`
- `experiments/__pycache__/gaussian_time_resolved_audit.cpython-312.pyc`
- `experiments/__pycache__/oracle_expressibility.cpython-312.pyc`
- `experiments/__pycache__/run_experiments.cpython-312.pyc`
- `experiments/__pycache__/run_fourier_experiment.cpython-312.pyc`
- `experiments/__pycache__/run_real_amplitude_dt_refinement.cpython-312.pyc`
- `experiments/__pycache__/run_real_amplitude_gaussian.cpython-312.pyc`
- `experiments/__pycache__/run_real_amplitude_gaussian.cpython-314.pyc`
- `experiments/__pycache__/validate_gaussian_metric_cutoffs.cpython-312.pyc`
- `scripts/__pycache__/build_report_pdf.cpython-312.pyc`
- `scripts/__pycache__/numerical_diagnostics.cpython-312.pyc`
- `scripts/__pycache__/reproduce_all.cpython-312.pyc`
- `scripts/__pycache__/validate_classical.cpython-312.pyc`
- `src/bqp/__pycache__/__init__.cpython-312.pyc`
- `src/bqp/__pycache__/alternatives.cpython-312.pyc`
- `src/bqp/__pycache__/ansatz.cpython-312.pyc`
- `src/bqp/__pycache__/expressibility.cpython-312.pyc`
- `src/bqp/__pycache__/fourier_initial.cpython-312.pyc`
- `src/bqp/__pycache__/integrator.cpython-312.pyc`
- `src/bqp/__pycache__/integrator.cpython-314.pyc`
- `src/bqp/__pycache__/mclachlan.cpython-312.pyc`
- `src/bqp/__pycache__/observables.cpython-312.pyc`
- `src/bqp/__pycache__/operator_representation.cpython-312.pyc`
- `src/bqp/__pycache__/real_amplitude_ansatz.cpython-312.pyc`
- `src/bqp/__pycache__/real_amplitude_ansatz.cpython-314.pyc`
- `src/bqp/__pycache__/state_preparation.cpython-312.pyc`
- `tests/__pycache__/test_numerics.cpython-312-pytest-8.4.2.pyc`
- `tests/__pycache__/test_numerics.cpython-312.pyc`
- `tests/__pycache__/test_real_amplitude_ansatz.cpython-312-pytest-8.4.2.pyc`
- `tests/__pycache__/test_real_amplitude_ansatz.cpython-312.pyc`
- `tests/__pycache__/test_reconstruction_t0.cpython-312-pytest-8.4.2.pyc`
- `tests/__pycache__/test_reconstruction_t0.cpython-312.pyc`

No cache inside `.venv/` was touched. `.gitignore` already excluded `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, and `.matplotlib-cache/`; it now additionally excludes conventional local coverage/build artifacts. Source, experiment scripts, docs, and results are not ignored.

The empty tool-integration directories `.agents/`, `.aws/`, and `.codex/` were left untouched because their purpose is externally managed and they are not cleanup artifacts.

## Source and architecture audit

- The numerical modules are already logically separated: mesh geometry and cotangent mass/stiffness construction (`shell_mesh.py`, `shell_operator.py`), classical reference (`shell_reference.py`), PennyLane ansatzes (`src/bqp/ansatz.py`, `src/bqp/real_amplitude_ansatz.py`), McLachlan solver (`src/bqp/mclachlan.py`), integration (`src/bqp/integrator.py`), observables/state prep (`src/bqp/observables.py`, `src/bqp/state_preparation.py`), and operator representation (`src/bqp/operator_representation.py`).
- Result-writing helpers and some tangent/plot calculations are repeated across experiment drivers. They were not merged because these research drivers have distinct schemas and output contracts; broad consolidation would add path churn without a scientific benefit.
- The supplied classical files and existing VQITE import paths were not relocated. There were no mass/operator/evolution formulas changed.
- `experiments/validate_gaussian_metric_cutoffs.py` previously executed and wrote its CSV when imported. It now has a `main()` guard; direct execution retains the same calculation and output behavior, while imports are side-effect-free.
- That import behavior was encountered during the module-import audit before the guard was added: it regenerated the untracked `results/data/ansatz1_gaussian_cutoff_sensitivity.csv` with its deterministic 24-row calculation. The CSV is now present and consistent with the script; no pre-audit checksum was captured, so byte-for-byte comparison with its pre-audit version is unavailable.
- Existing reports and the generated PDF were preserved. The Hamiltonian-Inspired Ansatz 2 source and dedicated files had already been removed in the prior approved cleanup; the exact historical list remains in `docs/ansatz2_cleanup_log.md`. Its rejection is recorded in `docs/experiment_log.md`; the different all-to-all IsingZZ experiment is not mislabeled as that ansatz.

## Results and manifests

The manifest contains 35 rows and every indexed file/path resolves. Baseline VQITE and legacy Gaussian/expressibility records remain under `results/data/`; Fourier outputs remain under `results/data/fourier/` and `results/figures/fourier/`; Real-Amplitude outputs remain in the established data/figure paths; Δs=0.025 results are grouped at `results/real_amplitude_dt_0.025/`. No large NPZ file is duplicated. `docs/experiment_log.md` summarizes successful, rejected, selected, and timestep-refinement studies.

## Validation

- `.venv/bin/python -m pytest -q`: **29 passed**.
- `.venv/bin/python check_package.py`: **ALL CHECKS PASSED** (symmetry, nullspace, area tolerance, and all 8 shipped reference values; maximum absolute table difference `3.33e-16`).
- `.venv/bin/python scripts/validate_classical.py`: all 8 rows match shipped heat fraction/norm-retention values to floating-point precision; confirms the β=0.2 source remains fixed at `(4,0,0)` and vertex `(0,0)` is at `(4.2,0,0)` with Gaussian value `0.800737402917`.
- Python compilation check: 26 source/experiment/script/test Python files compiled.
- Import check: 22 modules imported after making the cutoff diagnostic import-safe. The cutoff CSV mtime did not change on the guarded import check.
- The timestep-refinement results contain 4 configurations × 41 time points (40 steps each); each initial circuit state exactly matches its saved Δs=0.05 baseline state. Its original raw result files remain accessible.
- No Fourier experiment was run during this cleanup. No commit or push was made.

## Reproducibility and remaining issues

The active environment reports Python 3.12.16, NumPy 2.3.3, SciPy 1.16.2, PennyLane 0.45.1, Matplotlib 3.10.7, and pytest 8.4.2; the complete package lock is `requirements-lock.txt`. `default.qubit` runs analytically (`shots=None`). Commands are in `docs/reproducibility.md`.

The result files still occupy their established legacy data/figure directories rather than being physically migrated into per-experiment subdirectories. The manifest is the canonical index; this avoids breaking historical reports and keeps NPZ files single-copy. The dedicated historical Ansatz 2 numerical outputs are not present after the earlier approved removal, so its exact tangent table cannot be reconstructed from the current A1-only mixed diagnostics. These are documented limitations, not silently filled gaps.
