# Real-Amplitude Hardware-Efficient Ansatz: Gaussian VQITE Evaluation

## Scientific scope

All four configurations used the existing Gaussian initial state, fixed source `(4, 0, 0)`, mesh masses/order, sparse operator, and SciPy matrix-exponential reference. The evolution variable is `s`, with `ds=0.05` through `s=1`. The real-valued heat-fraction observable is unchanged. No Fourier initial condition or result was used.

## Circuit

The circuit uses PennyLane `qml.StatePrep`, three RY rotation sublayers per block, and CNOT nearest-neighbour even/odd brickwork entanglers. Registers with 7 or 9 qubits use an open chain: adding a wrap edge to an odd cycle is not compatible with disjoint alternating bond parities. The even bonds are `(0,1),(2,3),...`; odd bonds are `(1,2),(3,4),...`. The requested core is queued as `RY1, E_even, RY2, E_odd, RY3`. Because fixed CNOT gates cannot be turned off by zeroing RY angles, the user-approved inverse compensation queues `E_odd, E_even` after the core. This makes the complete block identity at zero angles while retaining all fixed CNOT entanglers and `3n` trainable parameters. Compensation adds `2(n-1)` CNOTs per block. The state and all derivatives remain real to numerical precision. StatePrep compilation/hardware cost is idealized and excluded.

| Mesh | Qubits | Parameters | RY gates | CNOTs including compensation | Logical block depth | PennyLane depth including StatePrep |
|:---:|---:|---:|---:|---:|---:|---:|
| 8x16 | 7 | 21 | 21 | 12 | 7 | 8 |
| 16x32 | 9 | 27 | 27 | 16 | 7 | 8 |

## Initial-state validation and matched-budget tangent projection

The normalized state, zero-parameter identity, real amplitudes, parameter count, CNOT topology, and PennyLane resource accounting were checked in all four cases. Central finite differences at three representative parameters and step sizes `1e-4`, `1e-5`, `1e-6` are reported in the derivative CSV. Production metric and force were independently compared with gauge-horizontal PennyLane state derivatives and sparse `S`; the symmetrized real metric is PSD within roundoff. Cutoff sensitivity for `rcond=1e-8,1e-10,1e-12` is included.

| beta | mesh | parameters (matched A1 d1) | exact direction norm | projected direction norm | Ansatz 1 tangent error | Real-amplitude tangent error | metric rank | effective condition |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 21 | 2.519 | 1.789 | 0.708055 | 0.703781 | 16 | 1091 |
| 0.0 | 16x32 | 27 | 5.931 | 4.695 | 0.804348 | 0.611117 | 22 | 1634 |
| 0.2 | 8x16 | 21 | 2.07 | 1.475 | 0.708895 | 0.701364 | 16 | 762.9 |
| 0.2 | 16x32 | 27 | 4.485 | 3.515 | 0.795630 | 0.621152 | 23 | 2.008e+09 |

Zero-angle identity error is at most `0`, all initial states have norm 1 to floating-point precision, and initial imaginary amplitude is at most `0`. Central finite differences had maximum absolute/relative derivative errors `2.08e-10` / `4.17e-10` across all four geometries and selected parameters. Gauge-overlap residual was at most `3.89e-18`. Production metric and independent PennyLane tangent Gram matrix differed by at most `1.08e-19`; production force and sparse-operator force differed by at most `7.86e-15`. Minimum metric eigenvalues were roundoff-scale (greater than `-1.1e-16`).

The initial gate passed in all four cases: each new tangent error is lower than matched-budget Ansatz 1. The largest gain is on 16x32; the coarse-mesh gains are smaller. Effective metric condition numbers range from roughly 763 to `2.0e9`. Cutoff variation from `1e-8` to `1e-12` changes initial projection errors by less than `3e-9`; retained ranks are recorded in the cutoff CSV.

## Full trajectory and physical diagnostics

The existing `evolve_vqite` integrator was used with its truncated-SVD solver (`rcond=1e-10`) and trapezoidal norm reconstruction. An optional parameter-history output was added solely to evaluate the tangent direction over time; the update equations and timestep were unchanged. Exact states use `scipy.sparse.linalg.expm_multiply`.

| beta | mesh | final normalized-state error | final mass-weighted temperature error | final retention error | final energy error | heat-fraction errors s=.1/.5/1 | runtime (s) | PennyLane evaluations |
|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|
| 0.0 | 8x16 | 0.4151 | 0.5113 | 0.1059 | 0.4138 | 0.03654 / 0.07299 / 0.08121 | 24.0 | 987 |
| 0.0 | 16x32 | 0.7057 | 0.7568 | 0.1274 | 0.6641 | 0.0482 / 0.02046 / 0.03514 | 119.5 | 1239 |
| 0.2 | 8x16 | 0.4127 | 0.4918 | 0.1068 | 0.4471 | 0.03132 / 0.08933 / 0.1024 | 26.0 | 987 |
| 0.2 | 16x32 | 0.6435 | 0.7046 | 0.1273 | 0.6918 | 0.04911 / 0.1047 / 0.08648 | 119.4 | 1239 |

The time-series CSV keeps normalized state, raw physical transformed state, mass-weighted temperature, retention, energy expectation, heat-fraction real/imaginary components, and imaginary temperature residual separate. Maximum imaginary temperature amplitude is exactly zero in the recorded states. Energy expectation is an expectation of `S`, not physical thermal energy. The matched-budget depth-1 side-by-side results are:

| beta | mesh | normalized state error A1 → new | mass-temperature error A1 → new | retention error A1 → new | heat-fraction error at s=1 A1 → new |
|---:|:---:|:---:|:---:|:---:|:---:|
| 0.0 | 8x16 | 0.6122 → 0.4151 | 0.6904 → 0.5113 | 0.1488 → 0.1059 | 0.07899 → 0.08121 |
| 0.0 | 16x32 | 0.885 → 0.7057 | 0.9513 → 0.7568 | 0.1887 → 0.1274 | 0.07457 → 0.03514 |
| 0.2 | 8x16 | 0.5944 → 0.4127 | 0.7711 → 0.4918 | 0.143 → 0.1068 | 0.1295 → 0.1024 |
| 0.2 | 16x32 | 0.8492 → 0.6435 | 0.9289 → 0.7046 | 0.2001 → 0.1273 | 0.1682 → 0.08648 |

Local tangent error and classical-direction error differ once the variational state moves away from the exact state. Their trajectory summary is:

| beta | mesh | maximum local tangent error | local tangent error at s=1 | maximum error versus exact direction | maximum relative McLachlan solve residual | effective condition range over trajectory |
|---:|:---:|---:|---:|---:|---:|:---:|
| 0.0 | 8x16 | 0.8676 | 0.8676 | 0.7471 | 4.7e-10 | 1.09e+03–9.78e+09 |
| 0.0 | 16x32 | 0.9371 | 0.9371 | 2.231 | 5.09e-09 | 1.63e+03–1.15e+09 |
| 0.2 | 8x16 | 0.8784 | 0.8784 | 0.7291 | 7.75e-10 | 763–4.51e+09 |
| 0.2 | 16x32 | 0.9024 | 0.9024 | 0.9244 | 7.14e-09 | 1.28e+04–2.68e+09 |

| beta | mesh | Ansatz 1 heat-fraction absolute error at s=.1/.5/1 | Real-amplitude heat-fraction absolute error at s=.1/.5/1 |
|---:|:---:|:---:|:---:|
| 0.0 | 8x16 | 0.05477 / 0.128 / 0.07899 | 0.03654 / 0.07299 / 0.08121 |
| 0.0 | 16x32 | 0.09183 / 0.1608 / 0.07457 | 0.0482 / 0.02046 / 0.03514 |
| 0.2 | 8x16 | 0.04796 / 0.1469 / 0.1295 | 0.03132 / 0.08933 / 0.1024 |
| 0.2 | 16x32 | 0.07939 / 0.2074 / 0.1682 | 0.04911 / 0.1047 / 0.08648 |

Interpret heat-fraction accuracy alongside the full-state and physical-field errors; it does not establish state accuracy by itself. The tangent-space and classical-direction error curves, metric rank/conditioning, runtime, and device counts are recorded separately. No timestep refinement was performed, so the remaining errors cannot be uniquely apportioned between explicit Euler integration and variational projection.

## Reproduction

```bash
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_gaussian.py
.venv/bin/python -m pytest -q
```
