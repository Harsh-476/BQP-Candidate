# Reproducibility

From the repository root on Linux:

```bash
/home/aerocode476/.local/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/reproduce_all.py
```

For the exact fully resolved package versions rather than just direct dependencies, install the committed lock snapshot with `.venv/bin/python -m pip install -r requirements-lock.txt`.

`requirements.txt` pins direct dependencies, including PennyLane 0.45.1; `requirements-lock.txt` records the full resolved environment. `.vscode/settings.json` selects `.venv/bin/python` for this workspace. The reproduction script validates the supplied baseline, recomputes experiments and timestep checks, saves data, plots, and updates both reports. It does not call `shell_reference.py` as a script because that entry point rewrites the supplied reference CSV; instead it calls the read-only `reference_table()` function and the supplied checker. Circuit gates, `qml.StatePrep`, state QNodes, Hamiltonian expectation QNodes, and derivatives use PennyLane `default.qubit`.

The reference files are expected to remain byte-for-byte unchanged. State-preparation synthesis costs, finite-shot measurements, hardware noise, and hardware wall-clock costs are not modeled.
