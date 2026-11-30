# Repository cleanup report

## Scope and architecture

The original assignment PDF was present and visually inspected. Existing source layout was retained to avoid changing the shipped classical interface or experiment output paths: classical geometry/reference modules at repository root; PennyLane/VQITE modules in `src/bqp/`; drivers in `experiments/`; checks in `scripts/`; tests in `tests/`; records under `results/`. No numerical algorithm or supplied reference file was changed.

## Gaussian preservation and removals

Before deleting experiment-specific mixed data, the Gaussian columns from the mixed depth-study comparison table (48 rows) and the mixed oracle comparison table (16 rows) were extracted to `results/data/gaussian_historical_depth1_4.csv` and `results/data/gaussian_historical_oracle_comparison.csv`. Gaussian-only rows from both reconstruction diagnostics were saved as `results/data/gaussian_reconstruction_t0_diagnostics.csv` and `results/data/gaussian_reconstruction_first_step_diagnostics.csv`. Those mixed tables and the alternate-study directory were then removed. The reconstruction audit test and script now cover Gaussian cases only.

Removed experiment-specific items: the alternate-condition initializer and run driver; its two reports, data directory, plots, and condition-specific test cases. Gaussian numerical rows were preserved as above. No timestep result or supplied reference artifact was deleted.

No files were moved. There are no large duplicated state-history files. The final manifest lists retained configurations, ansatz, β, mesh, timestep, and result location.

## Assignment report and reproducibility

`reports/final_report.md` is the concise assignment report and explicitly compares Δs=0.05 with Δs=0.025 across all four geometry/mesh combinations, with the mixed metrics and significant heat-fraction regressions. The README and reproducibility guide identify the fixed source convention, selected PennyLane simulator, environment versions, and commands.

## Validation

- `.venv/bin/python -m pytest -q`: **21 passed**. The removed tests were condition-specific; all Gaussian reconstruction and circuit tests remain.
- `.venv/bin/python check_package.py`: **ALL CHECKS PASSED**; all eight shipped reference rows reproduced, maximum absolute difference `3.33e-16`.
- `.venv/bin/python scripts/validate_classical.py`: all eight reference rows agree to floating-point precision; symmetry, nullspace, PSD, source convention, initial state, heat fraction, and norm retention checks passed. For β=0.2, source remains `(4,0,0)`, vertex `(4.2,0,0)`, Gaussian value `0.800737402917`.
- Python compilation and import checks passed for root modules, all remaining experiment drivers, and scripts. All retained result CSV/NPZ files loaded; all 30 manifest rows resolve to existing artifacts.
- A repository-wide case-insensitive search outside Git metadata and the virtual environment returned no experiment-specific references. Supplied reference files have no diff.
- The timestep result directory still contains four configurations and 41 samples per trajectory (40 steps). Both step sizes are represented in the manifest and report.

No commit or push was made.
