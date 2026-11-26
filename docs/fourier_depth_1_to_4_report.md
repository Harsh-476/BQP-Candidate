# Fourier VQITE depth 1–4 study

## Configuration and preservation

Fourier initial field: `u0 = 1 + 0.5 cos(2 theta) cos(3 phi)`, with `psi0=sqrt(m)*u0`; PennyLane StatePrep uses the normalized state and the physical norm is tracked separately. Betas `(0.0, 0.2)`, meshes `((8, 16), (16, 32))`, VQITE depths `(1, 2, 3, 4)`, oracle depths `(1, 2, 3, 4)`, target times `(0.1, 0.5, 1.0)`, and `dt=0.05`. The simulator is PennyLane `default.qubit`, analytic `shots=None`; oracle optimization uses three starts and up to 200 PennyLane Adam steps per target, followed by up to 300 continuation steps.

The full classical Fourier trajectory was reused from the prior Fourier run for 4 of 4 meshes, after checking its initial state and independently verifying the requested target snapshots against `expm_multiply`. The Cartesian source stays fixed at `X_SRC=[4.0, 0.0, 0.0]` for both beta values; it is not moved with the deformed geometry. No Gaussian experiment was run. Gaussian columns below are read-only historical depth-1/2 data; Gaussian depths 3–4 are explicitly Not run.

Heat fraction is computed from the required linear amplitude sums, `h=(sum_near sqrt(m_i) psi_i)/(sum_all sqrt(m_i) psi_i)`. The CSV stores `Re(h)` as heat fraction and retains `Im(h)` separately for complex PennyLane circuit states; no probability or absolute-amplitude substitution is made. The maximum absolute imaginary component over completed VQITE target rows was 0.54229; this shows the amplitude quotient can be substantially complex, so its real part is the requested real-valued convention rather than a probability expectation.

## Figures

![Oracle fidelity versus depth](../results/figures/fourier/depth_1_to_4/oracle_fidelity_vs_depth.png)

![VQITE fidelity versus depth](../results/figures/fourier/depth_1_to_4/vqite_fidelity_vs_depth.png)

![State error versus depth](../results/figures/fourier/depth_1_to_4/state_error_vs_depth.png)

![Norm error versus depth](../results/figures/fourier/depth_1_to_4/norm_retention_error_vs_depth.png)

![Metric conditioning versus depth](../results/figures/fourier/depth_1_to_4/metric_condition_vs_depth.png)

![Tangent residual versus depth](../results/figures/fourier/depth_1_to_4/tangent_residual_vs_depth.png)

![Runtime and parameter count](../results/figures/fourier/depth_1_to_4/runtime_parameters_vs_depth.png)

![Historical Gaussian versus Fourier](../results/figures/fourier/depth_1_to_4/historical_gaussian_vs_fourier.png)

## VQITE results at s=1

| beta | mesh | depth | params | VQITE fidelity | aligned error | norm error | energy error | metric condition max | minimum rank | runtime (s) | device calls |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 1 | 21 | 0.942994 | 0.24051 | 0.20056 | 42.106 | 1.71 | 21 | 16.31 | 987 |
| 0.0 | 8x16 | 2 | 42 | 0.255727 | 0.99429 | 0.72718 | 106.46 | 7.44e+16 | 21 | 35.03 | 1869 |
| 0.0 | 8x16 | 3 | 63 | 0.000819 | 1.39383 | 0.86781 | 112.32 | 8.89e+16 | 21 | 57.87 | 2751 |
| 0.0 | 8x16 | 4 | 84 | 0.012046 | 1.33435 | 0.82250 | 110.95 | 1.02e+17 | 21 | 83.19 | 3633 |
| 0.0 | 16x32 | 1 | 27 | 0.942595 | 0.24136 | 0.22081 | 47.283 | 1.62 | 27 | 84.88 | 1239 |
| 0.0 | 16x32 | 2 | 54 | 0.006812 | 1.35460 | 0.96450 | 117.21 | 6.42e+16 | 27 | 175.89 | 2373 |
| 0.0 | 16x32 | 3 | 81 | 0.000371 | 1.40053 | 0.96997 | 117.21 | 9.76e+16 | 27 | 268.16 | 3507 |
| 0.0 | 16x32 | 4 | 108 | 0.000575 | 1.39715 | 0.97013 | 117.21 | 1.81e+17 | 27 | 341.83 | 4641 |
| 0.2 | 8x16 | 1 | 21 | 0.943925 | 0.23850 | 0.18857 | 41.362 | 1.8 | 21 | 16.81 | 987 |
| 0.2 | 8x16 | 2 | 42 | 0.001566 | 1.38595 | 0.68287 | 107.54 | 1.28e+17 | 21 | 34.79 | 1869 |
| 0.2 | 8x16 | 3 | 63 | 0.001289 | 1.38859 | 0.83855 | 115.72 | 8.74e+16 | 21 | 56.33 | 2751 |
| 0.2 | 8x16 | 4 | 84 | 0.106011 | 1.16138 | 0.89781 | 117.24 | 8.95e+16 | 21 | 77.19 | 3633 |
| 0.2 | 16x32 | 1 | 27 | 0.945335 | 0.23544 | 0.20256 | 46.56 | 1.68 | 27 | 80.92 | 1239 |
| 0.2 | 16x32 | 2 | 54 | 0.044693 | 1.25586 | 0.96745 | 124.64 | 3.05e+16 | 27 | 164.06 | 2373 |
| 0.2 | 16x32 | 3 | 81 | 0.001297 | 1.38851 | 0.96987 | 124.65 | 8.67e+16 | 27 | 244.38 | 3507 |
| 0.2 | 16x32 | 4 | 108 | 0.007632 | 1.35103 | 0.97149 | 124.65 | 7.57e+16 | 27 | 332.43 | 4641 |

## Oracle fit and optimizer convergence

56 of 144 random starts converged under the stated PennyLane gradient/plateau criterion; 0 starts failed. The 300-step continuation improved 29 of 48 best-random fits and converged on 32. Random mean/SD are never replaced by continuation results. Every best fidelity is a finite-optimization lower bound, not a global optimum.

| beta | mesh | s | depth | params | random mean ± SD | random best | continued best | continuation converged | tangent residual | condition retained |
|---:|:---:|---:|---:|---:|:---:|---:|---:|:---:|---:|---:|
| 0.0 | 8x16 | 0.1 | 1 | 21 | 0.992520 ± 1.71e-09 | 0.992520 | 0.992520 | True | 0.9999 | 1.68 |
| 0.0 | 8x16 | 0.1 | 2 | 42 | 0.992021 ± 0.000876 | 0.992533 | 0.992574 | False | 0.9908 | 2.88e+07 |
| 0.0 | 8x16 | 0.1 | 3 | 63 | 0.991970 ± 0.000965 | 0.992534 | 0.992624 | False | 0.9893 | 4.81e+09 |
| 0.0 | 8x16 | 0.1 | 4 | 84 | 0.992279 ± 0.000442 | 0.992548 | 0.992637 | False | 0.9794 | 6.98e+09 |
| 0.0 | 8x16 | 0.5 | 1 | 21 | 0.953845 ± 1.04e-07 | 0.953846 | 0.953846 | True | 0.9996 | 1.68 |
| 0.0 | 8x16 | 0.5 | 2 | 42 | 0.953856 ± 4.13e-05 | 0.953900 | 0.954542 | False | 0.9898 | 2.94e+07 |
| 0.0 | 8x16 | 0.5 | 3 | 63 | 0.954025 ± 0.00018 | 0.954197 | 0.955379 | False | 0.4426 | 1.1e+09 |
| 0.0 | 8x16 | 0.5 | 4 | 84 | 0.954170 ± 0.000482 | 0.954473 | 0.954576 | False | 0.9804 | 8.11e+09 |
| 0.0 | 8x16 | 1.0 | 1 | 21 | 0.943130 ± 3.42e-09 | 0.943130 | 0.943130 | True | 0.9964 | 1.68 |
| 0.0 | 8x16 | 1.0 | 2 | 42 | 0.942804 ± 0.000548 | 0.943134 | 0.943989 | True | 0.9857 | 3.25e+09 |
| 0.0 | 8x16 | 1.0 | 3 | 63 | 0.943507 ± 0.000534 | 0.943897 | 0.944016 | True | 0.8895 | 2.65e+09 |
| 0.0 | 8x16 | 1.0 | 4 | 84 | 0.944265 ± 0.000492 | 0.944832 | 0.982346 | False | 0.8342 | 1.05e+08 |
| 0.0 | 16x32 | 0.1 | 1 | 27 | 0.991290 ± 4.01e-08 | 0.991290 | 0.991290 | True | 1.0000 | 1.62 |
| 0.0 | 16x32 | 0.1 | 2 | 54 | 0.987899 ± 0.00581 | 0.991289 | 0.991289 | True | 0.9998 | 7.14e+06 |
| 0.0 | 16x32 | 0.1 | 3 | 81 | 0.991257 ± 4.48e-05 | 0.991289 | 0.991289 | True | 0.9989 | 6.56e+09 |
| 0.0 | 16x32 | 0.1 | 4 | 108 | 0.990024 ± 0.00208 | 0.991289 | 0.991289 | True | 0.9987 | 4.81e+09 |
| 0.0 | 16x32 | 0.5 | 1 | 27 | 0.951582 ± 2.21e-09 | 0.951582 | 0.951582 | True | 0.9999 | 1.62 |
| 0.0 | 16x32 | 0.5 | 2 | 54 | 0.951324 ± 0.000425 | 0.951582 | 0.951582 | True | 0.9997 | 7.08e+07 |
| 0.0 | 16x32 | 0.5 | 3 | 81 | 0.950428 ± 0.00194 | 0.951582 | 0.951582 | True | 0.9956 | 5.05e+09 |
| 0.0 | 16x32 | 0.5 | 4 | 108 | 0.949698 ± 0.00316 | 0.951582 | 0.951582 | True | 0.9955 | 9.07e+09 |
| 0.0 | 16x32 | 1.0 | 1 | 27 | 0.926258 ± 0.0283 | 0.942605 | 0.942605 | True | 0.9989 | 1.62 |
| 0.0 | 16x32 | 1.0 | 2 | 54 | 0.942487 ± 0.000183 | 0.942605 | 0.942605 | True | 0.9971 | 9.72e+07 |
| 0.0 | 16x32 | 1.0 | 3 | 81 | 0.942337 ± 0.000435 | 0.942605 | 0.942605 | True | 0.9409 | 8.39e+09 |
| 0.0 | 16x32 | 1.0 | 4 | 108 | 0.941829 ± 0.00132 | 0.942605 | 0.942605 | True | 0.9286 | 6.54e+09 |
| 0.2 | 8x16 | 0.1 | 1 | 21 | 0.993099 ± 6.79e-09 | 0.993099 | 0.993099 | True | 0.9992 | 1.74 |
| 0.2 | 8x16 | 0.1 | 2 | 42 | 0.993074 ± 3.62e-05 | 0.993098 | 0.993098 | True | 0.9955 | 2.49e+07 |
| 0.2 | 8x16 | 0.1 | 3 | 63 | 0.993083 ± 1.42e-05 | 0.993099 | 0.993099 | False | 0.9880 | 6.47e+09 |
| 0.2 | 8x16 | 0.1 | 4 | 84 | 0.992928 ± 0.000311 | 0.993116 | 0.993116 | False | 0.9834 | 9.97e+09 |
| 0.2 | 8x16 | 0.5 | 1 | 21 | 0.955937 ± 1.27e-10 | 0.955937 | 0.955937 | True | 0.9907 | 1.73 |
| 0.2 | 8x16 | 0.5 | 2 | 42 | 0.955410 ± 0.000886 | 0.955937 | 0.956493 | False | 0.9800 | 2.67e+07 |
| 0.2 | 8x16 | 0.5 | 3 | 63 | 0.956216 ± 0.000264 | 0.956453 | 0.956656 | False | 0.9808 | 2.13e+09 |
| 0.2 | 8x16 | 0.5 | 4 | 84 | 0.955915 ± 0.000667 | 0.956584 | 0.956627 | False | 0.9765 | 5.91e+09 |
| 0.2 | 8x16 | 1.0 | 1 | 21 | 0.944495 ± 1.19e-09 | 0.944495 | 0.944495 | True | 0.9829 | 1.72 |
| 0.2 | 8x16 | 1.0 | 2 | 42 | 0.944590 ± 0.000557 | 0.945193 | 0.945339 | False | 0.9679 | 1.4e+07 |
| 0.2 | 8x16 | 1.0 | 3 | 63 | 0.944945 ± 0.000409 | 0.945294 | 0.945354 | False | 0.9298 | 5.88e+09 |
| 0.2 | 8x16 | 1.0 | 4 | 84 | 0.943567 ± 0.00201 | 0.944778 | 0.944778 | False | 0.9264 | 6.74e+09 |
| 0.2 | 16x32 | 0.1 | 1 | 27 | 0.992255 ± 7e-07 | 0.992256 | 0.992256 | True | 0.9999 | 1.67 |
| 0.2 | 16x32 | 0.1 | 2 | 54 | 0.992184 ± 0.000106 | 0.992256 | 0.992256 | True | 0.9995 | 2.58e+08 |
| 0.2 | 16x32 | 0.1 | 3 | 81 | 0.992185 ± 6.09e-05 | 0.992255 | 0.992255 | True | 0.9968 | 9.68e+09 |
| 0.2 | 16x32 | 0.1 | 4 | 108 | 0.991740 ± 0.000819 | 0.992254 | 0.992254 | False | 0.9959 | 5.9e+09 |
| 0.2 | 16x32 | 0.5 | 1 | 27 | 0.955049 ± 9.08e-08 | 0.955050 | 0.955050 | True | 0.9971 | 1.66 |
| 0.2 | 16x32 | 0.5 | 2 | 54 | 0.955027 ± 2.34e-05 | 0.955050 | 0.955050 | True | 0.9945 | 6.78e+08 |
| 0.2 | 16x32 | 0.5 | 3 | 81 | 0.949701 ± 0.0092 | 0.955049 | 0.955050 | True | 0.9935 | 7.19e+09 |
| 0.2 | 16x32 | 0.5 | 4 | 108 | 0.952501 ± 0.0043 | 0.955047 | 0.955050 | True | 0.9919 | 6.62e+09 |
| 0.2 | 16x32 | 1.0 | 1 | 27 | 0.945488 ± 2.15e-09 | 0.945488 | 0.945488 | True | 0.9958 | 1.66 |
| 0.2 | 16x32 | 1.0 | 2 | 54 | 0.944912 ± 0.00098 | 0.945488 | 0.945489 | True | 0.9852 | 1.98e+07 |
| 0.2 | 16x32 | 1.0 | 3 | 81 | 0.944311 ± 0.00199 | 0.945489 | 0.945496 | True | 0.9418 | 4.83e+09 |
| 0.2 | 16x32 | 1.0 | 4 | 108 | 0.944976 ± 0.000804 | 0.945489 | 0.945501 | True | 0.9381 | 9.18e+09 |

## Historical Gaussian comparison

Only the saved Gaussian depth-1/2 results are included. Gaussian depth-3 and depth-4 are **Not run**; the comparison CSV records `Not run` for these rows, and the plot labels the missing depths. Compare only equal beta, mesh, depth, and target time. Endpoint fidelity, aligned error, norm/energy errors, metric conditioning, tangent residual, parameter count, runtime, and device calls are available in `gaussian_comparison.csv`.

## Depth sensitivity and limitations

- Depth 1: mean VQITE fidelity across completed beta/mesh/time cases is 0.96333; mean absolute norm error is 0.10234; median maximum metric condition is 1.68.
- Depth 2: mean VQITE fidelity across completed beta/mesh/time cases is 0.35906; mean absolute norm error is 0.44993; median maximum metric condition is 6.93e+16.
- Depth 3: mean VQITE fidelity across completed beta/mesh/time cases is 0.33203; mean absolute norm error is 0.52454; median maximum metric condition is 8.7e+16.
- Depth 4: mean VQITE fidelity across completed beta/mesh/time cases is 0.34259; mean absolute norm error is 0.51777; median maximum metric condition is 8.95e+16.

Completed 48 of 48 requested VQITE target rows; 0 target rows were marked failed. 0 captured runtime failures are recorded in `failures.csv`. Deeper circuits add parameters and simulation cost; measured fidelity, metric conditioning, norm error, and tangent residual are non-monotone, so depth alone does not establish improvement. State-preparation synthesis costs are excluded; all circuit execution is analytic statevector simulation with no hardware claim.

Dependency versions recorded for this run: Python 3.12.16, NumPy 2.3.3, SciPy 1.16.2, PennyLane 0.45.1, Matplotlib 3.10.7.

## Reproducibility

Run `.venv/bin/python experiments/run_fourier_experiment.py --depth-1-to-4` to rerun this Fourier-only study. Default optimizer settings are three restarts × up to 200 iterations, then up to 300 continuation iterations. Run metadata, per-step singular values/rank/residual, individual restart records, and all output files are under `results/data/fourier/depth_1_to_4/`; figures are under `results/figures/fourier/depth_1_to_4/.
