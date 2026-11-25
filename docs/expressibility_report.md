# PennyLane ansatz expressibility and VQITE diagnosis

## Benchmark design

For every beta/mesh pair, the exact target was computed as `expm_multiply(-s*S, psi0)` with SciPy and normalized. Each PennyLane circuit used the same normalized initial `qml.StatePrep` and native hardware-efficient ansatz as VQITE. A differentiable PennyLane state QNode supplied `F=|<phi_exact|phi(theta)>|^2`; the optimizer was PennyLane `AdamOptimizer` (step size 0.04), with three deterministic random starts at parameter spreads 0.05, 0.3, and 0.8. Targets were fit independently at s=0.1, 0.5, and 1.0, for depths 1–4. Each random restart used up to 200 iterations, then its best case was continued for up to 300 more iterations. The stopping rules were gradient norm below 1e-4, or a stable loss plateau with gradient norm below 1e-3; runs reaching an iteration limit are marked non-converged.

A restart is counted as successful only if it returns a finite fidelity and a normalized PennyLane state. Means and standard deviations below are across successful restarts. All per-restart failures, convergence flags, iteration counts, runtimes, seeds, and device executions are saved separately.

## Oracle fidelity versus depth and time

![Oracle fidelity versus depth](../results/figures/oracle_fidelity_vs_depth.png)

![Oracle fidelity versus time](../results/figures/oracle_fidelity_vs_time.png)

| beta | mesh | s | depth | params | best found F | random best F | random mean F | SD | aligned error | random conv. | continuation conv. | iterations | runtime s |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|
| 0.0 | 8x16 | 0.1 | 1 | 21 | 0.9723564 | 0.9722354 | 0.9720140 | 0.000192 | 0.1668 | 1/3 | True | 110 | 10.42 |
| 0.0 | 8x16 | 0.1 | 2 | 42 | 0.9724101 | 0.9723881 | 0.9722112 | 0.000263 | 0.1667 | 1/3 | True | 130 | 21.69 |
| 0.0 | 8x16 | 0.1 | 3 | 63 | 0.9986463 | 0.9984381 | 0.9809636 | 0.0151 | 0.0368 | 0/3 | True | 170 | 35.83 |
| 0.0 | 8x16 | 0.1 | 4 | 84 | 0.9986650 | 0.9986408 | 0.9901464 | 0.013 | 0.03654 | 0/3 | True | 160 | 47.61 |
| 0.0 | 8x16 | 0.5 | 1 | 21 | 0.7573335 | 0.7573335 | 0.7573289 | 7.3e-06 | 0.5094 | 2/3 | True | 130 | 15.09 |
| 0.0 | 8x16 | 0.5 | 2 | 42 | 0.9607586 | 0.9607575 | 0.8968318 | 0.111 | 0.1991 | 0/3 | True | 140 | 23.86 |
| 0.0 | 8x16 | 0.5 | 3 | 63 | 0.9630850 | 0.9630747 | 0.9628665 | 0.000192 | 0.193 | 0/3 | True | 160 | 35.28 |
| 0.0 | 8x16 | 0.5 | 4 | 84 | 0.9664489 | 0.9631264 | 0.9629030 | 0.000275 | 0.1839 | 0/3 | False | 300 | 55.78 |
| 0.0 | 8x16 | 1.0 | 1 | 21 | 0.6971120 | 0.6971120 | 0.6970833 | 4.88e-05 | 0.5746 | 2/3 | True | 120 | 15.08 |
| 0.0 | 8x16 | 1.0 | 2 | 42 | 0.9122885 | 0.9114759 | 0.8304299 | 0.104 | 0.2995 | 0/3 | False | 300 | 27.04 |
| 0.0 | 8x16 | 1.0 | 3 | 63 | 0.9981794 | 0.9961038 | 0.9267758 | 0.0644 | 0.04268 | 0/3 | False | 300 | 40.35 |
| 0.0 | 8x16 | 1.0 | 4 | 84 | 0.9981733 | 0.9976117 | 0.9971007 | 0.000452 | 0.04275 | 0/3 | False | 300 | 55.94 |
| 0.0 | 16x32 | 0.1 | 1 | 27 | 0.9082338 | 0.9068588 | 0.9041997 | 0.0023 | 0.3066 | 0/3 | True | 120 | 19.69 |
| 0.0 | 16x32 | 0.1 | 2 | 54 | 0.9449747 | 0.9435986 | 0.9429357 | 0.000701 | 0.2362 | 0/3 | False | 300 | 35.82 |
| 0.0 | 16x32 | 0.1 | 3 | 81 | 0.9762773 | 0.9543006 | 0.9480738 | 0.0054 | 0.1545 | 0/3 | True | 200 | 49.14 |
| 0.0 | 16x32 | 0.1 | 4 | 108 | 0.9762237 | 0.9453404 | 0.9451460 | 0.000198 | 0.1547 | 0/3 | False | 300 | 73.81 |
| 0.0 | 16x32 | 0.5 | 1 | 27 | 0.5959595 | 0.5958371 | 0.5952225 | 0.000945 | 0.6753 | 0/3 | True | 120 | 17.45 |
| 0.0 | 16x32 | 0.5 | 2 | 54 | 0.7603509 | 0.7429990 | 0.7088538 | 0.0312 | 0.506 | 0/3 | False | 300 | 39.84 |
| 0.0 | 16x32 | 0.5 | 3 | 81 | 0.7730734 | 0.7725089 | 0.7685101 | 0.00675 | 0.4914 | 0/3 | False | 300 | 54.07 |
| 0.0 | 16x32 | 0.5 | 4 | 108 | 0.7736997 | 0.7732607 | 0.7725295 | 0.000633 | 0.4907 | 0/3 | False | 300 | 72.91 |
| 0.0 | 16x32 | 1.0 | 1 | 27 | 0.4698512 | 0.4698463 | 0.4570966 | 0.0111 | 0.7931 | 2/3 | True | 120 | 16.85 |
| 0.0 | 16x32 | 1.0 | 2 | 54 | 0.6790570 | 0.6789781 | 0.6492604 | 0.0476 | 0.5932 | 0/3 | False | 300 | 39.68 |
| 0.0 | 16x32 | 1.0 | 3 | 81 | 0.9963328 | 0.9925701 | 0.8793075 | 0.173 | 0.06059 | 0/3 | False | 300 | 54.20 |
| 0.0 | 16x32 | 1.0 | 4 | 108 | 0.9801747 | 0.8194225 | 0.7289989 | 0.0783 | 0.1412 | 0/3 | False | 300 | 74.20 |
| 0.2 | 8x16 | 0.1 | 1 | 21 | 0.9817739 | 0.9817658 | 0.9815266 | 0.000214 | 0.1353 | 1/3 | True | 120 | 14.31 |
| 0.2 | 8x16 | 0.1 | 2 | 42 | 0.9818046 | 0.9817982 | 0.9815086 | 0.000251 | 0.1352 | 2/3 | True | 130 | 23.92 |
| 0.2 | 8x16 | 0.1 | 3 | 63 | 0.9989427 | 0.9899296 | 0.9844495 | 0.00475 | 0.03252 | 0/3 | False | 300 | 41.23 |
| 0.2 | 8x16 | 0.1 | 4 | 84 | 0.9989482 | 0.9983556 | 0.9890072 | 0.00833 | 0.03244 | 0/3 | True | 230 | 52.27 |
| 0.2 | 8x16 | 0.5 | 1 | 21 | 0.8047860 | 0.8047860 | 0.8018830 | 0.00503 | 0.4537 | 2/3 | True | 120 | 12.37 |
| 0.2 | 8x16 | 0.5 | 2 | 42 | 0.9687239 | 0.9687179 | 0.9683721 | 0.000571 | 0.1776 | 0/3 | True | 200 | 26.03 |
| 0.2 | 8x16 | 0.5 | 3 | 63 | 0.9989583 | 0.9696832 | 0.9695814 | 0.000108 | 0.03228 | 0/3 | False | 300 | 39.92 |
| 0.2 | 8x16 | 0.5 | 4 | 84 | 0.9991227 | 0.9991500 | 0.9795480 | 0.017 | 0.02916 | 0/3 | False | 300 | 56.65 |
| 0.2 | 8x16 | 1.0 | 1 | 21 | 0.7149800 | 0.7149798 | 0.7067877 | 0.0142 | 0.5558 | 1/3 | True | 130 | 14.10 |
| 0.2 | 8x16 | 1.0 | 2 | 42 | 0.8835786 | 0.8832320 | 0.8829476 | 0.000441 | 0.3464 | 0/3 | False | 300 | 30.41 |
| 0.2 | 8x16 | 1.0 | 3 | 63 | 0.9973831 | 0.9948838 | 0.9566258 | 0.0628 | 0.05117 | 0/3 | False | 300 | 41.36 |
| 0.2 | 8x16 | 1.0 | 4 | 84 | 0.9978688 | 0.9968875 | 0.9594130 | 0.0648 | 0.04618 | 0/3 | False | 300 | 57.78 |
| 0.2 | 16x32 | 0.1 | 1 | 27 | 0.9321964 | 0.9319727 | 0.9315948 | 0.000359 | 0.2627 | 0/3 | True | 190 | 21.01 |
| 0.2 | 16x32 | 0.1 | 2 | 54 | 0.9576914 | 0.9562125 | 0.9548254 | 0.00132 | 0.2068 | 0/3 | False | 300 | 36.65 |
| 0.2 | 16x32 | 0.1 | 3 | 81 | 0.9794541 | 0.9592997 | 0.9579408 | 0.00118 | 0.1437 | 0/3 | False | 300 | 54.37 |
| 0.2 | 16x32 | 0.1 | 4 | 108 | 0.9795296 | 0.9597528 | 0.9584267 | 0.00119 | 0.1434 | 0/3 | False | 300 | 75.33 |
| 0.2 | 16x32 | 0.5 | 1 | 27 | 0.6315395 | 0.6315336 | 0.6302617 | 0.00196 | 0.6408 | 0/3 | True | 140 | 22.34 |
| 0.2 | 16x32 | 0.5 | 2 | 54 | 0.7687500 | 0.7663814 | 0.7286543 | 0.0327 | 0.4964 | 0/3 | False | 300 | 30.22 |
| 0.2 | 16x32 | 0.5 | 3 | 81 | 0.7846284 | 0.7842213 | 0.7839988 | 0.000242 | 0.4779 | 0/3 | False | 300 | 43.45 |
| 0.2 | 16x32 | 0.5 | 4 | 108 | 0.9981257 | 0.9285544 | 0.8321637 | 0.0835 | 0.0433 | 0/3 | False | 300 | 60.53 |
| 0.2 | 16x32 | 1.0 | 1 | 27 | 0.4941872 | 0.4941535 | 0.4758735 | 0.0158 | 0.7707 | 0/3 | True | 120 | 13.15 |
| 0.2 | 16x32 | 1.0 | 2 | 54 | 0.6859497 | 0.6839340 | 0.6817992 | 0.00207 | 0.5861 | 0/3 | False | 300 | 32.41 |
| 0.2 | 16x32 | 1.0 | 3 | 81 | 0.9929119 | 0.9858448 | 0.8309770 | 0.15 | 0.08427 | 0/3 | False | 300 | 43.31 |
| 0.2 | 16x32 | 1.0 | 4 | 108 | 0.9757668 | 0.9689383 | 0.8746337 | 0.16 | 0.1561 | 0/3 | False | 300 | 61.20 |

## VQITE, oracle, and exact states

![VQITE versus oracle versus exact state](../results/figures/vqite_oracle_exact_fidelity.png)

The plot compares exact-to-oracle fidelity (representation plus finite optimization), exact-to-VQITE fidelity, and VQITE-to-best-oracle fidelity at matching beta, mesh, time, and depth. The oracle is an independently optimized state at each time, not a dynamically propagated circuit trajectory.

## McLachlan tangent-space projection

At each exact target, the ansatz tangent is evaluated at the best oracle parameters found for that depth and target. PennyLane supplies the state Jacobian. Its phase-parallel component is removed to form gauge-horizontal derivatives. With `A_ij=Re<d_i^perp|d_j^perp>`, `C_i=Re<d_i^perp|(S-E)|phi_exact>`, the update solves `A theta_dot=-C` by SVD pseudoinverse with relative cutoff 1e-10. The measured residual is `||v-D_perp theta_dot||/||v||`, where `v=-(S-E)|phi_exact>`. Rank and condition diagnostics and the raw, ungauged residual are included in the tangent CSV.

![Tangent-space residual versus time](../results/figures/tangent_residual_vs_time.png)

Across 48 projections, mean relative residual is 0.3956 and the maximum is 0.7643. These are local projection errors at the best oracle parameters found; they do not certify a global optimum when optimization fails or remains unconverged.

| beta | mesh | s | depth | oracle F | tangent residual | rank / parameters | condition retained | raw residual |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 0.1 | 1 | 0.9723564 | 0.6961 | 18/21 | 9.12e+08 | 0.6961 |
| 0.0 | 8x16 | 0.1 | 2 | 0.9724101 | 0.4187 | 37/42 | 2.7e+09 | 0.4078 |
| 0.0 | 8x16 | 0.1 | 3 | 0.9986463 | 0.173 | 46/63 | 5.87e+09 | 0.173 |
| 0.0 | 8x16 | 0.1 | 4 | 0.9986650 | 0.173 | 51/84 | 5.88e+09 | 0.1729 |
| 0.0 | 8x16 | 0.5 | 1 | 0.7573335 | 0.6206 | 19/21 | 4.37e+09 | 0.6206 |
| 0.0 | 8x16 | 0.5 | 2 | 0.9607586 | 0.4766 | 33/42 | 1.69e+09 | 0.4765 |
| 0.0 | 8x16 | 0.5 | 3 | 0.9630850 | 0.4739 | 54/63 | 5.26e+09 | 0.4721 |
| 0.0 | 8x16 | 0.5 | 4 | 0.9664489 | 0.2126 | 84/84 | 4.31e+09 | 0.217 |
| 0.0 | 8x16 | 1.0 | 1 | 0.6971120 | 0.7028 | 20/21 | 2.67e+08 | 0.7028 |
| 0.0 | 8x16 | 1.0 | 2 | 0.9122885 | 0.2304 | 42/42 | 2.7e+07 | 0.2298 |
| 0.0 | 8x16 | 1.0 | 3 | 0.9981794 | 0.07888 | 62/63 | 3.48e+09 | 0.0789 |
| 0.0 | 8x16 | 1.0 | 4 | 0.9981733 | 0.06251 | 83/84 | 5.91e+09 | 0.06399 |
| 0.0 | 16x32 | 0.1 | 1 | 0.9082338 | 0.7011 | 25/27 | 1.17e+09 | 0.693 |
| 0.0 | 16x32 | 0.1 | 2 | 0.9449747 | 0.3127 | 46/54 | 3.7e+09 | 0.2905 |
| 0.0 | 16x32 | 0.1 | 3 | 0.9762773 | 0.2818 | 76/81 | 7.57e+09 | 0.2755 |
| 0.0 | 16x32 | 0.1 | 4 | 0.9762237 | 0.4582 | 95/108 | 7.84e+09 | 0.4582 |
| 0.0 | 16x32 | 0.5 | 1 | 0.5959595 | 0.7464 | 27/27 | 7.56e+08 | 0.7185 |
| 0.0 | 16x32 | 0.5 | 2 | 0.7603509 | 0.4295 | 53/54 | 5.26e+08 | 0.4081 |
| 0.0 | 16x32 | 0.5 | 3 | 0.7730734 | 0.3553 | 70/81 | 1.93e+09 | 0.3148 |
| 0.0 | 16x32 | 0.5 | 4 | 0.7736997 | 0.4572 | 104/108 | 8.66e+09 | 0.4567 |
| 0.0 | 16x32 | 1.0 | 1 | 0.4698512 | 0.7568 | 27/27 | 3.32e+08 | 0.7415 |
| 0.0 | 16x32 | 1.0 | 2 | 0.6790570 | 0.5077 | 52/54 | 1.17e+09 | 0.4925 |
| 0.0 | 16x32 | 1.0 | 3 | 0.9963328 | 0.1256 | 81/81 | 1.04e+08 | 0.1258 |
| 0.0 | 16x32 | 1.0 | 4 | 0.9801747 | 0.1474 | 105/108 | 3.41e+09 | 0.147 |
| 0.2 | 8x16 | 0.1 | 1 | 0.9817739 | 0.6956 | 18/21 | 6.32e+08 | 0.6955 |
| 0.2 | 8x16 | 0.1 | 2 | 0.9818046 | 0.5629 | 30/42 | 8.98e+09 | 0.5603 |
| 0.2 | 8x16 | 0.1 | 3 | 0.9989427 | 0.1866 | 49/63 | 8.42e+09 | 0.187 |
| 0.2 | 8x16 | 0.1 | 4 | 0.9989482 | 0.1862 | 47/84 | 7.81e+09 | 0.1869 |
| 0.2 | 8x16 | 0.5 | 1 | 0.8047860 | 0.6404 | 19/21 | 5.38e+09 | 0.6404 |
| 0.2 | 8x16 | 0.5 | 2 | 0.9687239 | 0.4603 | 35/42 | 4.06e+09 | 0.4575 |
| 0.2 | 8x16 | 0.5 | 3 | 0.9989583 | 0.07879 | 60/63 | 1.73e+09 | 0.07881 |
| 0.2 | 8x16 | 0.5 | 4 | 0.9991500 | 0.06684 | 84/84 | 6.27e+08 | 0.06686 |
| 0.2 | 8x16 | 1.0 | 1 | 0.7149800 | 0.6286 | 20/21 | 1.24e+09 | 0.6235 |
| 0.2 | 8x16 | 1.0 | 2 | 0.8835786 | 0.5882 | 37/42 | 2.83e+09 | 0.5845 |
| 0.2 | 8x16 | 1.0 | 3 | 0.9973831 | 0.09654 | 62/63 | 2.3e+09 | 0.09649 |
| 0.2 | 8x16 | 1.0 | 4 | 0.9978688 | 0.0606 | 80/84 | 7.55e+09 | 0.06055 |
| 0.2 | 16x32 | 0.1 | 1 | 0.9321964 | 0.6884 | 24/27 | 1.46e+09 | 0.6849 |
| 0.2 | 16x32 | 0.1 | 2 | 0.9576914 | 0.569 | 46/54 | 9.25e+08 | 0.5682 |
| 0.2 | 16x32 | 0.1 | 3 | 0.9794541 | 0.1488 | 74/81 | 9.27e+09 | 0.1323 |
| 0.2 | 16x32 | 0.1 | 4 | 0.9795296 | 0.48 | 99/108 | 4.87e+09 | 0.48 |
| 0.2 | 16x32 | 0.5 | 1 | 0.6315395 | 0.7175 | 26/27 | 4.62e+09 | 0.6744 |
| 0.2 | 16x32 | 0.5 | 2 | 0.7687500 | 0.4784 | 49/54 | 2.24e+08 | 0.4683 |
| 0.2 | 16x32 | 0.5 | 3 | 0.7846284 | 0.4038 | 74/81 | 2.2e+09 | 0.3734 |
| 0.2 | 16x32 | 0.5 | 4 | 0.9981257 | 0.084 | 108/108 | 2.37e+09 | 0.08425 |
| 0.2 | 16x32 | 1.0 | 1 | 0.4941872 | 0.7643 | 27/27 | 2.83e+08 | 0.7555 |
| 0.2 | 16x32 | 1.0 | 2 | 0.6859497 | 0.5174 | 52/54 | 2e+09 | 0.5006 |
| 0.2 | 16x32 | 1.0 | 3 | 0.9929119 | 0.1424 | 81/81 | 7.84e+08 | 0.1425 |
| 0.2 | 16x32 | 1.0 | 4 | 0.9757668 | 0.1466 | 108/108 | 8.13e+08 | 0.1435 |

## Error-source interpretation

The exact classical heat fraction is real up to a maximum imaginary residual of 0. The oracle state's maximum imaginary heat-fraction residual is 0.0123; the VQITE maximum is 1.28. Since the observable is a complex linear ratio of amplitudes, this diagnostic reflects relative phases in the state, not probabilities. The exact real state and oracle/VQITE comparisons help determine whether those phases arise from ansatz fit or from the evolving VQITE state.

14 of 144 initial random restarts met a convergence criterion; 0 restarts failed numerically. The continuation improved 55 of 56 cases and converged in 22. A high oracle fidelity with materially lower same-depth VQITE fidelity indicates a trajectory-following issue (McLachlan projection, metric solve, or integration), whereas low oracle fidelity and high tangent residual indicate a representational limitation at that depth. The state-level timestep refinement data in `results/data/timestep_diagnostics.csv` separate integration sensitivity. Inspect per-case CSV rows; optimizer non-convergence means best-found fidelity is a lower bound on expressibility.

State-level timestep refinement (same depth-1 ansatz, coarse mesh):

| method | beta | dt | fidelity to exact state | aligned state error | heat abs. error | norm abs. error |
|:---|---:|---:|---:|---:|---:|---:|
| implicit_euler | 0.0 | 0.1 | 0.99721286 | 0.052812 | 0.021187 | 0.0077774 |
| implicit_euler | 0.0 | 0.0125 | 0.99995484 | 0.0067205 | 0.002721 | 0.00095713 |
| vqite_depth1 | 0.0 | 0.05 | 0.66034231 | 0.61219 | 0.078988 | 0.14882 |
| vqite_depth1 | 0.0 | 0.025 | 0.66122955 | 0.61129 | 0.076401 | 0.14868 |
| vqite_depth1 | 0.0 | 0.01 | 0.66173399 | 0.61079 | 0.074924 | 0.14865 |
| vqite_depth2 | 0.0 | 0.05 | 0.00655527 | 1.3558 | 0.2645 | 0.25731 |
| vqite_depth2 | 0.0 | 0.025 | 0.01285406 | 1.3316 | 0.3674 | 0.25328 |
| implicit_euler | 0.2 | 0.1 | 0.99723629 | 0.052589 | 0.020825 | 0.0087807 |
| implicit_euler | 0.2 | 0.0125 | 0.99995504 | 0.0067056 | 0.0026956 | 0.0010826 |
| vqite_depth1 | 0.2 | 0.05 | 0.67793087 | 0.59436 | 0.12947 | 0.143 |
| vqite_depth1 | 0.2 | 0.025 | 0.67839173 | 0.59389 | 0.12888 | 0.1433 |
| vqite_depth1 | 0.2 | 0.01 | 0.67865887 | 0.59362 | 0.12852 | 0.14352 |
| vqite_depth2 | 0.2 | 0.05 | 0.05899920 | 1.2305 | 0.28238 | 0.28392 |
| vqite_depth2 | 0.2 | 0.025 | 0.00138452 | 1.3877 | 0.74615 | 0.24745 |

## Alternative connectivity benchmark

The fine beta=0.2, 16×32 cases retained lower original-ring best fidelities (below 0.93 at s=0.5 even at depth 4) and substantial tangent residuals. This motivated a second structure with the same RY/RZ layers but all-to-all IsingZZ edges. It uses the same targets, three random starts, PennyLane Adam settings, iteration limit, and convergence tests; its parameter count differs because of connectivity.

![Ring versus all-to-all connectivity](../results/figures/alternative_connectivity_oracle.png)

| s | depth | ring parameters | ring best F | all-to-all parameters | all-to-all best F | all-to-all converged |
|---:|---:|---:|---:|---:|---:|:---:|
| 0.5 | 1 | 27 | 0.631539 | 54 | 0.696211 | True |
| 0.5 | 2 | 54 | 0.768750 | 108 | 0.724603 | False |
| 0.5 | 3 | 81 | 0.784628 | 162 | 0.785300 | False |
| 0.5 | 4 | 108 | 0.998126 | 216 | 0.785126 | False |
| 1.0 | 1 | 27 | 0.494187 | 54 | 0.562167 | False |
| 1.0 | 2 | 54 | 0.685950 | 108 | 0.689901 | False |
| 1.0 | 3 | 81 | 0.992912 | 162 | 0.690145 | False |
| 1.0 | 4 | 108 | 0.975767 | 216 | 0.690023 | False |

## Reproducibility and scope

Run `.venv/bin/python experiments/oracle_expressibility.py` for the original ansatz, `.venv/bin/python experiments/oracle_expressibility.py --include-alternative` for the alternative study, or `.venv/bin/python scripts/reproduce_all.py` for all experiments. Settings and seeds are in the metadata JSON files; case summaries, individual restarts, tangent projections, and saved best states/parameters are in `results/data/`. The optimizer and circuit evaluations use PennyLane `default.qubit` with analytic shots (`shots=None`). No hardware execution or quantum advantage is claimed.
