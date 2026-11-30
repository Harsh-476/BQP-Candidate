# Reproducibility

## Recorded environment

The project environment is `.venv/bin/python`, Python 3.12.16. Recorded package versions are NumPy 2.3.3, SciPy 1.16.2, PennyLane 0.45.1, Matplotlib 3.10.7, pytest 8.4.2, and ReportLab 4.4.4. `requirements-lock.txt` records the resolved package set. PennyLane uses `default.qubit`, analytic mode (`shots=None`); state QNodes use Autograd backpropagation and sparse-Hamiltonian energy derivatives use parameter-shift. PennyLane-Lightning is installed but unused.

## Configuration

Geometries: β=0 and 0.2. Meshes: 8×16 (128 vertices, 7 qubits) and 16×32 (512 vertices, 9 qubits). The source is fixed at Cartesian `(4,0,0)` and Gaussian chordal width is 0.3. The original norm is retained outside the normalized `qml.StatePrep` vector. Classical reference uses sparse `scipy.sparse.linalg.expm_multiply`. The Real-Amplitude ansatz has 21/27 parameters and 33/43 trainable/fixed gates excluding idealized state preparation for the two registers. Baseline and refinement use Δs=0.05 and 0.025, respectively, over `s∈[0,1]`.

## Environment and validation commands

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python check_package.py
.venv/bin/python scripts/validate_classical.py
```

## Reproduction commands

```bash
.venv/bin/python scripts/reproduce_all.py
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_gaussian.py
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_dt_refinement.py
MPLCONFIGDIR=.matplotlib-cache .venv/bin/python experiments/run_real_amplitude_dt_refinement.py --reanalyze-saved
```

The full-run drivers regenerate files at their documented paths and may overwrite them. The reanalysis option reads the saved refined NPZ trajectories and rewrites only analysis outputs within `results/real_amplitude_dt_0.025/`. Oracle study settings are documented in `docs/expressibility_report.md`. The manifest indexes retained configurations and result paths.

State-preparation synthesis, finite-shot sampling, noise, hardware runtime, and hardware execution are not modeled.
