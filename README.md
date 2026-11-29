# VQITE heat diffusion on a curved shell

This project studies variational quantum imaginary-time evolution (VQITE) for a semi-discrete heat equation on a toroidal shell. PennyLane `default.qubit` simulates the circuits; NumPy and SciPy provide mesh geometry, sparse operators, classical reference evolution, and analysis. Results are simulator studies, not hardware executions or quantum-advantage claims.

## Mathematical model

The cotangent finite-element discretization uses lumped vertex mass matrix (M) and stiffness matrix (W):

\[
M\dot u=-Wu,\qquad S=M^{-1/2}WM^{-1/2},\qquad \psi=M^{1/2}u,
\]

so the classical reference is \(\psi(s)=\exp(-sS)\psi_0\), computed with `scipy.sparse.linalg.expm_multiply`. The supplied Gaussian is defined by a fixed Cartesian source `(4, 0, 0)` and chordal width `0.3` for both deformation values β=0 and β=0.2. The source does not move with the surface.

The VQITE circuit amplitude-encodes the normalized initial vector using PennyLane `qml.StatePrep`; its original norm is retained separately. Native PennyLane QNodes implement the hardware-efficient and real-amplitude ansatzes. McLachlan updates solve \(A\dot\theta=-C\) with truncated SVD; physical norm retention is reconstructed from the energy trajectory. State-preparation synthesis and hardware costs are idealized.

## Experiments

- Baseline hardware-efficient ansatz, depths 1 and 2, Gaussian initial data, β∈{0,0.2}, meshes 8×16 and 16×32.
- PennyLane oracle expressibility and tangent-space studies, including a separate all-to-all connectivity alternative.
- Real-amplitude hardware-efficient ansatz and its matched classical comparisons.
- Controlled real-amplitude timestep refinement from Δs=0.05 to Δs=0.025.
- A separate completed Fourier initial-condition study; its sources and data remain preserved.

The Hamiltonian-Inspired Ansatz 2 investigation was rejected and its implementation was removed in a prior cleanup. See [the cleanup record](docs/ansatz2_cleanup_log.md); it is not a successful solver or part of the selected implementation.

## Repository map

```text
shell_mesh.py, shell_operator.py, shell_reference.py  supplied classical reference
src/bqp/                                               VQITE, PennyLane ansatz, metrics
experiments/                                           experiment drivers and audits
scripts/                                               validation, reproduction, report tools
tests/                                                 numerical and circuit regression tests
results/data/                                          baseline, oracle, Gaussian, Fourier raw data
results/real_amplitude_dt_0.025/                       timestep-refinement data and plot
results/figures/                                       experiment figures
results/manifests/                                     configuration-to-result index
docs/                                                  methodology, reproducibility, reports, logs
output/pdf/                                            preserved generated research report
```

The existing source layout intentionally keeps the supplied classical reference at its original paths, preserving its standalone interface. `results/manifests/experiment_manifest.csv` indexes configurations and result locations; large NPZ datasets are not duplicated.

## Setup and validation

Use Python 3.12 in an isolated environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python check_package.py
```

See [reproducibility instructions](docs/reproducibility.md) before regenerating data. Full experiment commands can overwrite their corresponding output files; the timestep-refinement experiment has its own output directory. Existing research reports and outputs are preserved in place.

## Key documents

- [Numerical methodology](docs/methodology.md)
- [Primary study report](docs/technical_report.md)
- [Oracle expressibility report](docs/expressibility_report.md)
- [Real-amplitude report](docs/real_amplitude_ansatz_report.md)
- [Timestep-refinement report](docs/real_amplitude_timestep_refinement_report.md)
- [Experiment log](docs/experiment_log.md)
