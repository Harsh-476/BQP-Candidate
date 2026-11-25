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

The oracle expressibility study is also available independently:

```bash
.venv/bin/python experiments/oracle_expressibility.py
.venv/bin/python experiments/oracle_expressibility.py --alternative-only
.venv/bin/python experiments/oracle_expressibility.py --polish-only --polish-iterations 300
```

The first command runs three seeded starts per exact target, for depths 1–4 and target times 0.1, 0.5, and 1.0. The alternative-only command compares all-to-all IsingZZ connectivity on beta=0.2, mesh 16x32 at s=0.5 and 1.0. The polishing command continues the best random-start parameters and saves those runs separately; it does not overwrite the random restart samples or their mean and standard deviation. CSV summaries, restart records, tangent projections, convergence data, and PennyLane device execution counts are saved in `results/data/`.
