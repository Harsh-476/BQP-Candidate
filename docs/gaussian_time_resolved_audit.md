# Gaussian-only time-resolved VQITE audit

## Scope and method

This audit reruns the eight Gaussian configurations only: beta 0 and 0.2, meshes 8x16 and 16x32, depths 1 and 2, with the existing PennyLane hardware-efficient ansatz, `dt=0.05`, and `s=0..1`. It uses the supplied mesh/operator/initial-state implementation, `expm_multiply` for the independent classical reference, and the production `metric_and_force` and truncated-SVD `solve_metric` (`rcond=1e-10`). The ansatz, equations, integrator, source, and reference were not changed. The fixed Cartesian source convention remains that of the existing code.

Prior saved trajectories did not include the per-step PennyLane parameter derivatives, metric, force, or singular values needed for the direction audit. Therefore these eight Gaussian cases were recomputed to collect those diagnostics; prior results and supplied reference files were not overwritten. No Fourier case was run.

The script is [gaussian_time_resolved_audit.py](../experiments/gaussian_time_resolved_audit.py). It produces the requested three time-series CSVs and six figures under `results/`. Metadata, including runtimes, parameter/qubit counts, seed, solver, and cutoff, is in `results/data/gaussian_time_resolved_metadata.csv`.

## Definitions and significance thresholds

To make “significant” reproducible, this report uses absolute retention error `epsilon_R > 0.01`, energy error `epsilon_E > 0.1`, tangent and classical-direction relative error `>0.1`, and normalized-state error `>0.05`. These are diagnostic thresholds, not claimed accuracy standards. All first-crossing times below are sampled grid times, not interpolated crossing estimates.

The state error is global-phase aligned. The physical transformed-state and temperature errors use the raw reconstructed complex amplitudes, with no phase removal. The temperature mass-weighted error is computed with the mesh mass diagonal. The VQITE retention is computed by the existing trapezoidal integration of the PennyLane energy samples. Separate exact-energy trapezoidal retention and directly measured exact retention distinguish quadrature from VQITE energy/state error.

## Summary across all eight cases

Errors in this table are relative or absolute as named, and reported as `final / maximum over s`. “Direction” compares the McLachlan direction at the current VQITE state with the exact classical direction. Tangent error compares it with the exact normalized heat direction at that same VQITE state.

| beta | Mesh | Depth | Retention error | Energy error | Normalized-state error | Physical transformed-state error | Tangent error | Classical-direction error |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 1 | 0.149 / 0.149 | 0.798 / 0.940 | 0.612 / 0.612 | 0.690 / 0.690 | 0.876 / 0.879 | 0.920 / 0.920 |
| 0.0 | 8x16 | 2 | 0.257 / 0.289 | 3.876 / 5.917 | 1.356 / 1.411 | 0.999 / 1.676 | 0.659 / 0.738 | 4.390 / 4.575 |
| 0.0 | 16x32 | 1 | 0.189 / 0.198 | 2.536 / 2.730 | 0.885 / 0.885 | 0.951 / 0.951 | 0.989 / 0.989 | 1.120 / 1.120 |
| 0.0 | 16x32 | 2 | 0.206 / 0.326 | 11.982 / 19.395 | 1.294 / 1.392 | 1.000 / 1.106 | 0.616 / 0.864 | 15.188 / 15.188 |
| 0.2 | 8x16 | 1 | 0.143 / 0.143 | 0.779 / 0.791 | 0.594 / 0.594 | 0.771 / 0.771 | 0.894 / 0.894 | 0.960 / 0.960 |
| 0.2 | 8x16 | 2 | 0.284 / 0.336 | 2.659 / 7.059 | 1.231 / 1.411 | 1.006 / 1.245 | 0.683 / 0.754 | 3.292 / 4.438 |
| 0.2 | 16x32 | 1 | 0.200 / 0.203 | 2.412 / 2.412 | 0.849 / 0.849 | 0.929 / 0.929 | 0.993 / 0.993 | 0.937 / 0.937 |
| 0.2 | 16x32 | 2 | 0.227 / 0.320 | 14.130 / 23.796 | 1.402 / 1.402 | 1.000 / 1.486 | 0.623 / 0.861 | 13.070 / 16.851 |

The best result depends on the metric. Depth 1 on 8x16 has the lowest final normalized-state and retention errors for both beta values; beta 0.2, 8x16, depth 1 is the lowest overall on those two metrics (0.594 and 0.143). The smallest final tangent error is depth 2 on 16x32, beta 0 (0.616), but this case has poor state and classical-direction errors. No single configuration is uniformly best. Depth 2 often lowers local tangent projection error, but it does not improve end-to-end evolution and can become severely unstable.

## Norm reconstruction and energy over time

At `s=0`, initial norms, retentions, and reconstructed states agree with the classical initialization to floating-point precision. By `s=0.05`, the worst retention error across configurations is 0.0303. The 0.01 threshold is first crossed at `s=0.05` for both 16x32 cases and at `s=0.10` for the 8x16 cases. By `s=1`, final retention error ranges from 0.143 to 0.284; the largest trajectory maximum is 0.336 at beta 0.2, 8x16, depth 2 (at `s=0.45`). Thus error accumulates and is not an initialization mismatch.

Energy error precedes the chosen norm-error threshold: all eight cases exceed 0.1 energy error by `s=0.05`, while retention crosses 0.01 at `s=0.05` or `0.10`. The maximum energy error over the audit is 23.80 (beta 0.2, 16x32, depth 2, `s=0.4`).

The trapezoidal update is internally consistent: the maximum per-step log-retention consistency discrepancy is `1.33e-15`, and VQITE-energy trapezoid retention reproduces the stored VQITE retention by construction. The exact-energy trapezoidal curve is close to directly evaluated exact retention: its maximum absolute discrepancy is 0.00609 across all cases and times (the largest final discrepancies are 0.00294 on 16x32 and 0.00067 on 8x16). Therefore quadrature error is present but much smaller than the VQITE-vs-exact retention error. The dominant norm discrepancy comes from inaccurate VQITE energy samples due to the evolving variational state, not a broken reconstruction formula or the trapezoid rule.

Physical norm and dimensionless retention remain distinct. At `s=1`, exact physical norms are the initial norm times the direct exact retention; reconstructed physical norms are the initial norm times VQITE retention. The relative physical-norm error equals the relative retention discrepancy for a given run.

## Direction, state, and physical-field errors

The local tangent-space limitation is present immediately. At `s=0`, tangent projection error ranges from about 0.70 to 0.80 across configurations; its mean over the eight cases is 0.754. Every case exceeds the 0.1 threshold at the initial sample. This proves the initialized ansatz tangent space cannot reproduce most of the exact local normalized heat direction under the stated real McLachlan projection, independent of later state mismatch.

Tangent error does not monotonically grow in every case. It can decrease initially for depth 2, then rise; at `s=1` it ranges from 0.616 to 0.993. Across all configurations the mean is 0.777 at `s=0.05`, 0.636 at `s=0.25`, 0.687 at `s=0.5`, 0.738 at `s=0.75`, and 0.792 at `s=1`. The finest-mesh depth-1 cases end near 0.99. The full data and per-time curves are in `gaussian_tangent_error_vs_time.png`.

At `s=0`, the classical-direction error equals the tangent projection error to numerical precision because the VQITE and exact states are identical. At later times the classical-direction error includes both the current-state mismatch and tangent projection error. It becomes much larger than the tangent error in several depth-2 cases (up to 16.85), demonstrating that trajectory divergence amplifies the local limitation. Direction angle is also recorded; where the direction norms are nonzero, it uses the real inner product for the complex vectors.

The normalized-state error exceeds 0.05 by `s=0.05` in every configuration. At `s=1`, it ranges from 0.594 to 1.402 (phase-aligned vector relative error; values above 1 are possible). Physical transformed-state errors finish between 0.690 and 1.006 for the coarser mesh and near 0.93–1.00 for the finer mesh at depth 1; several depth-2 runs reach maxima above 1. The mass-weighted temperature error is provided in the CSV alongside the ordinary temperature error. Consequently the dominant physical reconstruction limitation is not just norm reconstruction: the normalized state is already substantially wrong after the first step, and both state and norm errors contribute to the reconstructed field.

PennyLane outputs can be complex because the ansatz includes phase rotations. The imaginary part is retained rather than discarded. The largest measured absolute imaginary temperature component is 0.1981 across the audited runs. This is a property of the variational circuit state relative to the real classical heat solution, not an imaginary contribution to the real-valued heat fraction; the field error calculations preserve it.

## Metric diagnostics and attribution

At the initial state the linear-system residual is as small as `~1e-15` in a representative case, while the tangent projection error is about 0.71. Across all recorded samples the maximum finite relative residual is `2.37e-6`. This confirms that a small solve residual does not mean the ansatz tangent space spans the target direction. The metric is highly ill-conditioned: initial raw condition numbers are around `1e33` in the shown 8x16 depth-1 case, and the solver retains 11 of 21 parameters there; fine-mesh depth-1 has 19 retained of 45. Raw condition numbers, singular values, numerical rank, effective condition, update norms, and residuals are recorded at every timestep in the direction CSV.

Evidence supports the following attribution:

1. **Tangent-space expressibility is a primary initial limitation:** relative projection errors are already 0.70–0.80 at `s=0`.
2. **Metric conditioning is a material concern:** the metric is severely ill-conditioned and truncated SVD drops directions. The small residual only establishes that the retained linear system was solved, not that the discarded components are unimportant.
3. **Norm integration is internally implemented consistently, and its quadrature contribution is modest:** exact-energy quadrature differs from direct exact retention by at most 0.0061, versus VQITE retention errors up to 0.336.
4. **Explicit Euler may add trajectory error, but this audit does not isolate it:** no alternate `dt` was tested, by design. It is not scientifically justified to label Euler as the dominant cause from these data alone.

The evidence points first to local tangent mismatch and metric conditioning, with subsequent trajectory divergence. A timestep refinement experiment is still needed to quantify the share attributable to explicit Euler versus repeatedly projected McLachlan updates.

## Answers to the ten questions

1. **Is retention accurate at every timestep?** No. It is exact at initialization, then errors accumulate, reaching 0.143–0.284 at the final time and peaking as high as 0.336.
2. **When does norm error first become significant?** At threshold `epsilon_R>0.01`, 16x32 cases cross by `s=0.05`; 8x16 cases by `s=0.10`.
3. **Does energy error precede norm error?** Yes under the stated thresholds: energy error exceeds 0.1 at `s=0.05` in every case, at or before the retention threshold crossing.
4. **Is tangent error large at `s=0`?** Yes, 0.70–0.80 in all cases.
5. **Does it increase?** Not monotonically; it often dips before increasing again. It remains large and ends at 0.62–0.99.
6. **Why does classical direction error grow?** It begins as the tangent limitation, then additionally reflects the state having diverged from the classical solution. Depth-2 classical direction errors grow particularly large even when their tangent error is lower.
7. **Norm or normalized state?** Both. The normalized-state discrepancy appears at the first step and is large; retention error also accumulates. The state trajectory is the more direct source of the bad energy samples, which then drive norm error.
8. **Does beta matter?** The beta 0 and 0.2 trends are broadly similar and both are poor. Differences are configuration-specific rather than a consistent beta effect; the best coarse depth-1 values are modestly lower for beta 0.2.
9. **Does depth 2 improve direction accuracy?** It generally improves the local tangent projection relative to depth 1, especially on 16x32, but often worsens classical-direction accuracy and the full trajectory. It is not a consistent end-to-end improvement.
10. **Which mesh/depth is best?** For final normalized-state and retention error, 8x16 depth 1 is best for both beta values; beta 0.2 is slightly better on those metrics. For local final tangent error, depth 2 at 16x32 is best, but has very poor classical-direction, state, and energy errors. “Best” therefore depends on the diagnostic metric.

## Reproducibility and artifacts

Run from the repository root with the configured environment:

```bash
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/gaussian_time_resolved_audit.py
```

The script writes only the new `gaussian_time_resolved_*` files and requested Gaussian figure names. It does not modify production code, original experiment outputs, reference files, or Git history. No tests were added or run for this diagnostic experiment.

Figures: `gaussian_norm_retention_vs_time.png`, `gaussian_physical_norm_vs_time.png`, `gaussian_energy_vs_time.png`, `gaussian_tangent_error_vs_time.png`, `gaussian_direction_error_vs_time.png`, and `gaussian_state_error_vs_time.png` in `results/figures/`.
