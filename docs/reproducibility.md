# Reproducibility

From the repository root on Linux:

```bash
/home/aerocode476/.local/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/reproduce_all.py
```

`requirements.txt` pins direct dependencies; `requirements-lock.txt` records the full resolved environment. `.vscode/settings.json` selects `.venv/bin/python` for this workspace. The reproduction script validates the supplied baseline, recomputes experiments and timestep checks, saves data, plots, and updates `docs/technical_report.md`. It does not call `shell_reference.py` as a script because that entry point rewrites the supplied reference CSV; instead it calls the read-only `reference_table()` function and the supplied checker.

The reference files are expected to remain byte-for-byte unchanged. In the current experiment, state-preparation circuit costs, measurement shots, hardware noise, and wall-clock quantum hardware costs are not modeled.
