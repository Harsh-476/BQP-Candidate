# VQITE reconstruction audit at the initial time

## Scope and result

This audit checks the physical reconstruction at `s=0` for the Gaussian and Fourier initial fields on both supplied meshes and both beta values. It also inspects the saved first VQITE step at `s=0.05` separately. It does not rerun VQITE, change the ansatz, modify the McLachlan equations, or change any classical reference data.

**The reconstruction identity passes at `s=0` in all eight configurations.** The largest relative errors are `7.00e-17` for `psi`, `1.11e-16` for `u`, and `1.11e-16` in the mass-weighted field norm. The maximum absolute component errors are `2.22e-16` for `psi` and `4.44e-16` for `u`. No source-code correction to reconstruction was needed.

The first discrepancy appears after the first VQITE parameter update. At `s=0.05`, the Gaussian normalized-state relative error versus the classical solution is `0.0712–0.2045`, and its norm-retention error is `0.00442–0.03031`. The Fourier normalized-state relative error is `0.04596–0.05218`, and its norm-retention error is `0.00223–0.00291`. The saved norm-retention update itself matches the trapezoidal energy formula to roundoff. Relative to the exact classical retention, the exact-energy trapezoid already has error `0.000194–0.00548` for Gaussian and `0.000149–0.000207` for Fourier; replacing those exact endpoint energies with the VQITE energies adds a further `0.00423–0.02483` and `0.00208–0.00270`, respectively. Thus first-step errors come from both trapezoidal quadrature and the VQITE-updated state/energy path, not from omitting the initial norm during reconstruction.

## Implementation path inspected

- `shell_operator.py::initial_state` constructs the Gaussian vertex field and `psi0 = sqrt(m) * u0`.
- `src/bqp/fourier_initial.py::fourier_initial_condition` constructs the Fourier field. `experiments/run_fourier_experiment.py::compute_case` forms its transformed vector as `sqrt(masses) * u0`.
- `src/bqp/state_preparation.py::normalize_initial_amplitudes` returns `psi0 / ||psi0||`, the original physical norm, and the qubit count.
- `src/bqp/ansatz.py::HardwareEfficientAnsatz.__init__` creates the PennyLane `default.qubit` device and the state QNode. `state_qnode` invokes `qml.StatePrep(..., pad_with=0.0, normalize=False)`, then enqueues the ansatz gates. `HardwareEfficientAnsatz.state` executes that QNode and extracts its complex statevector.
- `src/bqp/integrator.py::evolve_vqite` evaluates and stores the state and energy at `t=0` before applying the first parameter update. The state stored at index 1 is therefore the state after the first update.
- `src/bqp/observables.py::norm_retention_from_energies` initializes retention with `R(0)=1` and integrates subsequent intervals with trapezoidal quadrature.
- `experiments/run_experiments.py::main` stores normalized circuit states and norm retention in the Gaussian trajectory files; the initial norm is retained in the experiment summary. The unnormalized reconstruction is `||psi0|| * R * phi`.
- `experiments/run_fourier_experiment.py::compute_case` explicitly forms `v_physical_states = initial_scale * v_norm[:, None] * result["states"]`; when converting to a temperature field it divides by `sqrt(masses)`.
- `shell_mesh.py::build_mesh` uses flattened vertex index `k = a*n_phi + b`. The mesh masses, Gaussian field, and Fourier `meshgrid(indexing="ij").ravel()` use that same order.
- `shell_reference.py::evolve` and `shell_operator.py::build_operators` provide the unchanged classical matrix-exponential reference and `S=M^{-1/2}WM^{-1/2}` operator.

The reconstruction used in this audit is

```text
phi(s) = psi(s) / ||psi(s)||
R(s)   = ||psi(s)|| / ||psi0||
psi_rec(s) = ||psi0|| * R(s) * phi(s)
u_rec(s)   = psi_rec(s) / sqrt(m)
```

Thus `||psi0||` is the physical scale, while `R` is dimensionless norm retention. They are stored and applied separately. The inverse mass square root is applied componentwise; the implementation does not divide by `m`.

The physical-field comparison uses the raw PennyLane amplitudes. Global phase is recorded as a diagnostic but is not removed from the reconstructed field. At `s=0`, raw statevector error and phase are zero in the saved precision, so phase alignment cannot be hiding a magnitude or sign discrepancy.

## `s=0` results

All actual mesh sizes have a power-of-two number of vertices (128 or 512), so they require no padded amplitudes. The separate automated padding test uses a five-entry vector and verifies that `StatePrep` preserves its first five amplitudes in order and pads the final three with zeros.

| Initial field | beta | mesh | `||psi0||` | relative `psi` error | relative `u` error | mass-weighted relative error | max `|Δpsi_i|` | max `|Δu_i|` | padded amplitudes |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 0.0 | 8×16 | 1.07950252 | 6.43e-18 | 1.11e-16 | 1.11e-16 | 6.94e-18 | 1.11e-16 | 0 |
| Gaussian | 0.0 | 16×32 | 0.644641865 | 2.38e-19 | 4.74e-17 | 4.70e-17 | 1.08e-19 | 5.55e-17 | 0 |
| Gaussian | 0.2 | 8×16 | 0.915713111 | 2.31e-22 | 2.64e-22 | 2.56e-22 | 2.12e-22 | 2.12e-22 | 0 |
| Gaussian | 0.2 | 16×32 | 0.565873180 | 4.90e-17 | 5.97e-17 | 5.85e-17 | 2.78e-17 | 5.55e-17 | 0 |
| Fourier | 0.0 | 8×16 | 10.9851649 | 5.30e-17 | 1.02e-16 | 9.90e-17 | 2.22e-16 | 2.22e-16 | 0 |
| Fourier | 0.0 | 16×32 | 11.1592708 | 4.38e-17 | 8.99e-17 | 8.77e-17 | 1.11e-16 | 2.22e-16 | 0 |
| Fourier | 0.2 | 8×16 | 11.1865542 | 4.58e-17 | 8.02e-17 | 7.62e-17 | 2.22e-16 | 2.22e-16 | 0 |
| Fourier | 0.2 | 16×32 | 11.4920284 | 7.00e-17 | 1.05e-16 | 1.04e-16 | 1.11e-16 | 4.44e-16 | 0 |

For all eight rows, `R(0)=1` exactly, the PennyLane state norm is 1 within `2.3e-16`, and the statevector phase is zero. The maximum absolute `psi` and `u` L2 errors are `8.05e-16` and `2.46e-15`; the maximum energy identity error is `2.85e-14` absolute (`4.01e-16` relative). Initial imaginary residuals are zero. Componentwise `psi_rec = sqrt(m)*u0` holds to at most `4.45e-16`.

## First-step diagnostic (`s=0.05`)

The first-step data come from the existing saved VQITE trajectories: Gaussian depths 1–2 (8 rows total) and Fourier depths 1–4 (16 rows total). Classical first-step states were independently recomputed using `expm_multiply(-0.05*S, psi0)`. The reconstruction uses the raw saved PennyLane state and `||psi0||*R`; no global-phase correction is applied.

| Initial field | rows | `R0` error max | saved-vs-trapezoid `R1` error max | `R1` error vs exact classical max | exact-energy trapezoid error range | VQITE-vs-classical trapezoid error range | normalized fidelity range | relative reconstructed `psi` error | relative reconstructed `u` error | max imaginary `u` residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 8 | 0 | 0 | 0.03031 | 0.000194–0.00548 | 0.00423–0.02483 | 0.95860–0.99493 | 0.07124–0.20447 | 0.07717–0.20961 | 6.38e-9 |
| Fourier | 16 | 0 | 1.11e-16 | 0.002906 | 0.000149–0.000207 | 0.00208–0.00270 | 0.99728–0.99789 | 0.04596–0.05218 | 0.04794–0.05357 | 1.77e-17 |

For the Gaussian trajectories, the stored PennyLane energy expectations agree with independent sparse `phi†S phi` evaluations within `5.33e-15`; at `s=0.05`, the VQITE energy differs from the exact classical endpoint energy by `0.195–1.384`. For Fourier, sparse expectations from the saved PennyLane state differ from the exact classical endpoint energy by `0.0843–0.1094`; the first-interval trapezoid reproduces stored `R1` within `1.11e-16`. The Fourier file's `_vqite_energy` array stores reconstructed physical squared norm, not the energy expectation, so it was not used as an energy input. The saved Fourier physical state at `t=0` agrees with recomputation exactly in the stored precision.

The energy quadrature is indexed correctly: it uses `E(0)` and `E(0.05)` over `dt=0.05`, while the state at `0.05` is the post-update QNode state. The retention formula is internally consistent, but its value differs from the exact classical norm retention because the trapezoid is approximate and the VQITE state and energy at the first updated point already differ from the classical trajectory. For the Gaussian case, the first visible discrepancy is therefore in the variational update (normalized-state relative error up to 20.4%) and the coarse first-interval energy quadrature, not the scale reconstruction. Fourier has a smaller but nonzero first-step state mismatch (about 4.6–5.2%).

## Tests and artifacts

The dedicated regression tests construct the PennyLane state independently of VQITE evolution for every required initial condition, beta, and mesh. They assert raw state preparation, `R(0)=1`, physical-scale retention, componentwise reconstruction, weighted energy identity, imaginary residual, and the non-power-of-two padding order. A separate test checks the first trapezoidal interval.

Run the audit and tests with:

```bash
.venv/bin/python experiments/audit_reconstruction.py
.venv/bin/python -m pytest -q tests/test_reconstruction_t0.py
```

The audit writes `results/data/reconstruction_t0_diagnostics.csv` and `results/data/reconstruction_first_step_diagnostics.csv`. It does not modify the supplied reference implementation or data, nor overwrite prior experiment trajectories.

## Conclusion and next investigation

The physical reconstruction identity is satisfied at `s=0`; fidelity is not being used as a substitute for magnitude checks. There is no initial normalization, padding, vertex-order, mass-inverse, global-phase, or first-index retention bug in the tested pipeline. The next investigation should isolate the first McLachlan update: compare its metric/force solve and truncated-SVD velocity against the exact normalized heat direction at `s=0`, then separate projection error from explicit-Euler error. The saved norm retention is already integrated consistently from the VQITE energies; its first-step difference from classical is downstream of the approximate updated state and energy.
