# VQITE heat diffusion on a curved shell

This project evaluates PennyLane variational quantum imaginary-time evolution (VQITE) for heat diffusion on a deformed toroidal shell. The SciPy semi-discrete matrix-exponential solution is the classical reference. All quantum results use analytic `default.qubit` statevector simulation; there is no hardware execution or quantum-advantage claim.

## Model

The embedded surface uses major radius `R=3` and minor radius `r(θ,φ)=1+β cos(3φ)cos(2θ)`, with β=0 and 0.2. The heat source is a chordal Gaussian of width 0.3 centered at the fixed Cartesian point `(4,0,0)` for both geometries. On the deformed surface the `(θ,φ)=(0,0)` vertex is `(4.2,0,0)` and has value about 0.800737. The lumped mass matrix `M` and cotangent stiffness `W` give `M u̇=-W u`, `S=M⁻¹/² W M⁻¹/²`, and `ψ̇=-Sψ`.

VQITE amplitude-encodes `ψ₀/||ψ₀||` through PennyLane `qml.StatePrep`, retaining `||ψ₀||` separately. The selected Real-Amplitude Hardware-Efficient Ansatz uses native RY rotations and nearest-neighbor CNOT brickwork with identity compensation at zero angles. McLachlan updates use a regularized/truncated-SVD solve. State-preparation synthesis costs are idealized.

## Experiments and results

The repository preserves the original RY/RZ/IsingZZ depth-1/2 study, oracle expressibility and tangent diagnostics, rejected Pauli-rotation investigation record, selected real-amplitude study, and timestep refinement at Δs=0.05 and 0.025 across both β values and 8×16/16×32 meshes. Refinement is mixed: the β=0, 16×32 heat-fraction error at s=0.5 grows from 0.02046 to 0.09873, and at s=1 from 0.03514 to 0.08304. The complete comparison is in [the final report](reports/final_report.md); all data locations are indexed by [the experiment manifest](results/manifests/experiment_manifest.csv).

## Repository map

- Supplied classical reference: `shell_mesh.py`, `shell_operator.py`, `shell_reference.py`, `check_package.py`, `reference_values.csv`.
- PennyLane and solver modules: `src/bqp/`.
- Experiment drivers and audits: `experiments/`; reproducibility checks: `scripts/`.
- Tests: `tests/`.
- Raw results and plots: `results/data/`, `results/figures/`, `results/real_amplitude_dt_0.025/`.
- Final assignment report: `reports/final_report.md`; methodology and environment: `docs/`.

## Setup and validation

Use Python 3.12 in an isolated environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python check_package.py
```

For complete commands and pinned versions see [docs/reproducibility.md](docs/reproducibility.md). No experiment is rerun by the validation commands above.
