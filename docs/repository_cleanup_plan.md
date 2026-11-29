# Repository cleanup plan

## Audit findings

- The working tree contains existing user research changes: one tracked integrator modification and numerous untracked experiment sources, reports, CSVs, NPZs, and figures. Treat all as user work and preserve them.
- The repository already has meaningful module boundaries: supplied reference geometry/operator/classical code at the root; PennyLane VQITE components in `src/bqp/`; drivers in `experiments/`; validation/reproduction tools in `scripts/`; tests in `tests/`.
- The supplied reference CSV/package, prior reports/PDF, Gaussian and Fourier artifacts, and the Δs=0.025 artifacts are present. These remain at their current paths because moving them would break existing reports, scripts, or the reference workflow.
- No byte-identical files were found in the repository scan (excluding `.git`, `.venv`, and caches).
- Seven repository-local cache directories and 39 `.pyc` files were found outside `.venv`; these are generated and disposable. Third-party environment caches under `.venv/` are outside cleanup scope.
- The previously removed Hamiltonian-Inspired Ansatz 2 source is absent, as recorded in `docs/ansatz2_cleanup_log.md`. Its retained historical diagnostics/reports are not to be mistaken for a successful solver or recreated during this organization pass.

## Planned actions

1. Keep all scientific/source paths stable; make no numerical or ansatz changes.
2. Establish a central experiment manifest that indexes existing result paths and configurations without copying large data.
3. Update the root README and reproducibility guide with the actual project architecture, equations, environment versions, and per-experiment commands.
4. Add a concise experiment log and cleanup report, preserving existing experimental reports unchanged.
5. Extend `.gitignore` only for local build/test artifacts; remove only repository-local Python/test/plot caches.
6. Run the test suite, read-only supplied package checker, Python compilation/import checks, and result/reference integrity checks. Do not launch experiments or run Fourier workflows.

## Non-actions

No scientific result, reference package, experiment source, report, test, PDF, or Git history will be deleted or relocated. No result file was intentionally consolidated or rewritten. During module-import validation, an import-time side effect regenerated the Gaussian cutoff-sensitivity CSV; this deviation and its verification limitation are recorded in `docs/repository_cleanup_report.md`. No commit or push was made.
