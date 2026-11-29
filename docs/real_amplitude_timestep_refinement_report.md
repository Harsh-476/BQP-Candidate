# Real-Amplitude VQITE Timestep Refinement (Δs = 0.025)

## Configuration and method

Gaussian-only; β=0 and 0.2; meshes 8×16 and 16×32; s∈[0,1]; Δs=0.025 (40 explicit-Euler steps). The existing one-block Real-Amplitude Hardware-Efficient Ansatz, PennyLane `default.qubit` with analytic shots (`shots=None`), `qml.StatePrep`, fixed source `(4,0,0)`, McLachlan equations, truncated-SVD `rcond=1e-10`, and regularization `1e-8` were unchanged. The same sparse classical operator and `scipy.sparse.linalg.expm_multiply(-s*S, psi0)` reference were used at all 41 common times. Existing Δs=0.05 CSV/NPZ results were read for comparison and not rerun or overwritten.

Zero-angle reconstruction remains exact to floating-point precision; the normalized initial state and circuit design are the same as baseline. The 7-qubit circuit has 21 parameters and 33 gates (RY+CNOT, excluding idealized StatePrep); the 9-qubit circuit has 27 parameters and 43 gates. No Fourier experiment ran.

Norm retention uses the existing trapezoidal energy reconstruction. Heat fraction is reported as the real part with its imaginary residual retained in the time-series CSV. Temperature error is the relative mass-weighted physical-field L2 norm. Circuit evaluations in the per-configuration table include integrator and tangent-derivative QNode executions; runtime is the integrator runtime and excludes post-run tangent analysis.

## Δs comparison

Errors use `(error_0.05 - error_0.025)/error_0.05 × 100%`; positive values indicate improvement.

| β | Mesh | Metric | Δs=0.05 | Δs=0.025 | Relative improvement |
|---:|:---:|:---|---:|---:|---:|
| 0.0 | 8×16 | normalized_state_error_s1 | 0.415121 | 0.415156 | -0.01% |
| 0.0 | 8×16 | mass_weighted_temperature_error_s1 | 0.511265 | 0.510248 | 0.20% |
| 0.0 | 8×16 | norm_retention_error_s1 | 0.105905 | 0.105449 | 0.43% |
| 0.0 | 8×16 | energy_error_s1 | 0.413772 | 0.413465 | 0.07% |
| 0.0 | 8×16 | heat_fraction_error_s0.1 | 0.0365371 | 0.0314575 | 13.90% |
| 0.0 | 8×16 | heat_fraction_error_s0.5 | 0.0729913 | 0.069691 | 4.52% |
| 0.0 | 8×16 | heat_fraction_error_s1 | 0.0812072 | 0.0803305 | 1.08% |
| 0.0 | 8×16 | max_tangent_projection_error | 0.867585 | 0.866701 | — |
| 0.0 | 16×32 | normalized_state_error_s1 | 0.705679 | 0.670523 | 4.98% |
| 0.0 | 16×32 | mass_weighted_temperature_error_s1 | 0.756785 | 0.7199 | 4.87% |
| 0.0 | 16×32 | norm_retention_error_s1 | 0.127423 | 0.117388 | 7.88% |
| 0.0 | 16×32 | energy_error_s1 | 0.664127 | 0.741123 | -11.59% |
| 0.0 | 16×32 | heat_fraction_error_s0.1 | 0.0482046 | 0.0316218 | 34.40% |
| 0.0 | 16×32 | heat_fraction_error_s0.5 | 0.0204617 | 0.0987329 | -382.53% |
| 0.0 | 16×32 | heat_fraction_error_s1 | 0.035144 | 0.083045 | -136.30% |
| 0.0 | 16×32 | max_tangent_projection_error | 0.937101 | 0.910884 | — |
| 0.2 | 8×16 | normalized_state_error_s1 | 0.412664 | 0.412695 | -0.01% |
| 0.2 | 8×16 | mass_weighted_temperature_error_s1 | 0.491757 | 0.49209 | -0.07% |
| 0.2 | 8×16 | norm_retention_error_s1 | 0.106809 | 0.10697 | -0.15% |
| 0.2 | 8×16 | energy_error_s1 | 0.447091 | 0.448348 | -0.28% |
| 0.2 | 8×16 | heat_fraction_error_s0.1 | 0.0313229 | 0.0282243 | 9.89% |
| 0.2 | 8×16 | heat_fraction_error_s0.5 | 0.0893327 | 0.0876437 | 1.89% |
| 0.2 | 8×16 | heat_fraction_error_s1 | 0.102392 | 0.102216 | 0.17% |
| 0.2 | 8×16 | max_tangent_projection_error | 0.878397 | 0.877388 | — |
| 0.2 | 16×32 | normalized_state_error_s1 | 0.643457 | 0.644855 | -0.22% |
| 0.2 | 16×32 | mass_weighted_temperature_error_s1 | 0.704632 | 0.698454 | 0.88% |
| 0.2 | 16×32 | norm_retention_error_s1 | 0.127328 | 0.124228 | 2.43% |
| 0.2 | 16×32 | energy_error_s1 | 0.691825 | 0.681612 | 1.48% |
| 0.2 | 16×32 | heat_fraction_error_s0.1 | 0.049108 | 0.0441724 | 10.05% |
| 0.2 | 16×32 | heat_fraction_error_s0.5 | 0.104702 | 0.091666 | 12.45% |
| 0.2 | 16×32 | heat_fraction_error_s1 | 0.0864817 | 0.0813741 | 5.91% |
| 0.2 | 16×32 | max_tangent_projection_error | 0.902353 | 0.904593 | — |

Runtime and PennyLane evaluations are in `results/real_amplitude_dt_0.025/per_configuration.csv`. The time series, tangent diagnostics, NPZ state histories, and comparison table are the raw result files.

## Interpretation and limitations

## Findings

Halving Δs does not improve the solution consistently across observables and configurations. Final normalized-state error improves by 4.98% on β=0, 16×32, but worsens slightly on both 8×16 cases (-0.01% each) and β=0.2, 16×32 (-0.22%). The mass-weighted temperature error improves on three of four cases, with a small -0.07% regression on β=0.2, 8×16. Norm-retention error improves on three cases and worsens by 0.15% on β=0.2, 8×16. Energy error improves on β=0, 8×16 and β=0.2, 16×32, while it worsens on the other two. Heat-fraction error improves at s=0.1 in all four, and at s=0.5 and 1.0 in three cases, but substantially worsens for β=0, 16×32 at both later times.

The large maximum local tangent residuals (0.867–0.911) remain essentially unchanged by refinement. This is evidence that variational tangent-space projection remains a major limitation; the mixed response and the near-zero state-error changes on coarse meshes do not support timestep discretization as the sole or dominant explanation for all remaining error. The improvement is not uniform, and the energy and heat-fraction regressions demonstrate that halving Δs alone is not a reliable accuracy fix. Integrator runtime increases about 1.81–2.00× and integrator device executions from 987 to 1,927 on 7 qubits and 1,239 to 2,419 on 9 qubits, approximately the expected doubling. The finer-step solve still does not establish hardware performance or quantum advantage.

All reported heat fractions and energies use their real components; maximum imaginary heat-fraction and physical-temperature residuals were zero in these real-gate simulations. Full real/imaginary time series are preserved for inspection. Runtime is the integrator wall time; the extra tangent-derivative QNode calls are separately included in `all_device_executions_including_tangent`.

## Reproduction

```bash
.venv/bin/python experiments/run_real_amplitude_dt_refinement.py
.venv/bin/python -m pytest -q
```
