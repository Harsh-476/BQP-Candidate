# Gaussian and Fourier initial-condition comparison

The mesh, symmetric operator, PennyLane state preparation, hardware-efficient RY/RZ/IsingZZ ansatz, McLachlan solver, explicit Euler step (dt=0.05), and SciPy matrix-exponential reference are shared. Gaussian rows are read from the existing saved baseline; no Gaussian result files are rewritten by this experiment.

The Fourier field is `u0 = 1 + 0.5 cos(2 theta) cos(3 phi)`. Its symmetric state is `psi0=sqrt(m)*u0`; the unnormalized physical norm is stored separately, while `qml.StatePrep` receives `psi0/||psi0||`.

Modal diagnostic: at each time, the surface field is projected by least squares onto the mass-weighted span of the constant function and the original Fourier mode. Coefficients solve `(Phi^T M Phi)c=Phi^T M u`; leakage is `||u-Phi c||_M^2/||u||_M^2`. Surface-weighted energy is `sum_i m_i |u_i|^2=||psi||_2^2`, including complex circuit amplitudes. Norm retention is the physical norm relative to the original unnormalized state.

All oracle targets are independently optimized at each time using PennyLane Adam (step size 0.04, 3 starts per target, up to 200 iterations) and the same `default.qubit` QNodes. 40 of 96 successful starts met the gradient/plateau convergence test; failures and iteration limits are retained in the restart CSV. Best-found fidelity is an optimization lower bound, not a proof of global optimum. The tangent projection uses the shared gauge-fixed real McLachlan metric and SVD pseudoinverse.

Simulator resource counts, parameter count, qubits, logical/resource depth, device executions, and runtime are retained in the CSVs. The runs use analytic `shots=None`; ideal state-preparation synthesis costs are excluded, and no hardware execution is claimed.

Figures: [norm retention](../results/figures/fourier/norm_retention.png), [surface-weighted energy](../results/figures/fourier/surface_weighted_energy.png), [modal leakage](../results/figures/fourier/modal_leakage.png), and [oracle fidelity versus depth](../results/figures/fourier/oracle_fidelity_vs_depth.png).

## Matched VQITE and oracle fidelity

| beta | mesh | depth | s | Gaussian initial / VQITE / oracle F | Fourier initial / VQITE / oracle F | Fourier VQITE to initial F | Fourier modal leakage (exact / VQITE) | tangent residual |
|---:|:---:|---:|---:|:---:|:---:|---:|---:|---:|
| 0.0 | 8x16 | 1 | 0.1 | 0.94439 / 0.97183 / 0.97236 | 0.99252 / 0.99252 / 0.99252 | 0.99999 | 0.0001 / 0.0000 | 0.9999 |
| 0.0 | 8x16 | 1 | 1.0 | 0.29998 / 0.66034 / 0.69711 | 0.94313 / 0.94299 / 0.94313 | 0.99984 | 0.0001 / 0.0002 | 0.9964 |
| 0.0 | 8x16 | 2 | 0.1 | 0.94439 / 0.97183 / 0.97241 | 0.99252 / 0.99252 / 0.99253 | 0.99999 | 0.0001 / 0.0000 | 0.9923 |
| 0.0 | 8x16 | 2 | 1.0 | 0.29998 / 0.00656 / 0.91229 | 0.94313 / 0.25573 / 0.94313 | 0.24281 | 0.0001 / 0.7402 | 0.9888 |
| 0.0 | 16x32 | 1 | 0.1 | 0.83593 / 0.88305 / 0.90823 | 0.99129 / 0.99129 / 0.99129 | 1.00000 | 0.0001 / 0.0000 | 1.0000 |
| 0.0 | 16x32 | 1 | 1.0 | 0.15092 / 0.37018 / 0.46985 | 0.94260 / 0.94260 / 0.94261 | 0.99999 | 0.0000 / 0.0000 | 0.9989 |
| 0.0 | 16x32 | 2 | 0.1 | 0.83593 / 0.88305 / 0.94497 | 0.99129 / 0.99129 / 0.99129 | 1.00000 | 0.0001 / 0.0000 | 0.9997 |
| 0.0 | 16x32 | 2 | 1.0 | 0.15092 / 0.02648 / 0.67906 | 0.94260 / 0.00681 / 0.94261 | 0.00381 | 0.0000 / 0.9834 | 0.9971 |
| 0.2 | 8x16 | 1 | 0.1 | 0.96322 / 0.98129 / 0.98177 | 0.99306 / 0.99309 / 0.99310 | 0.99990 | 0.0002 / 0.0001 | 0.9992 |
| 0.2 | 8x16 | 1 | 1.0 | 0.37065 / 0.67793 / 0.71498 | 0.94448 / 0.94393 / 0.94450 | 0.99951 | 0.0001 / 0.0005 | 0.9829 |
| 0.2 | 8x16 | 2 | 0.1 | 0.96322 / 0.98129 / 0.98180 | 0.99306 / 0.99309 / 0.99310 | 0.99990 | 0.0002 / 0.0001 | 0.9962 |
| 0.2 | 8x16 | 2 | 1.0 | 0.37065 / 0.05900 / 0.88358 | 0.94448 / 0.00157 / 0.94519 | 0.00218 | 0.0001 / 0.9966 | 0.9716 |
| 0.2 | 16x32 | 1 | 0.1 | 0.88316 / 0.92178 / 0.93220 | 0.99224 / 0.99224 / 0.99226 | 0.99995 | 0.0002 / 0.0000 | 0.9999 |
| 0.2 | 16x32 | 1 | 1.0 | 0.18390 / 0.40890 / 0.49419 | 0.94547 / 0.94533 / 0.94549 | 0.99992 | 0.0001 / 0.0001 | 0.9958 |
| 0.2 | 16x32 | 2 | 0.1 | 0.88316 / 0.92178 / 0.95769 | 0.99224 / 0.99224 / 0.99226 | 0.99995 | 0.0002 / 0.0000 | 0.9995 |
| 0.2 | 16x32 | 2 | 1.0 | 0.18390 / 0.00027 / 0.68595 | 0.94547 / 0.04469 / 0.94549 | 0.04210 | 0.0001 / 0.9547 | 0.9906 |

## Fourier state and physical diagnostics

| beta | mesh | depth | s | Gaussian VQITE F / error | Fourier VQITE F / error | Gaussian exact / VQITE norm | Fourier exact / VQITE / oracle norm | Gaussian exact / VQITE energy | Fourier exact / VQITE / oracle energy | exact / VQITE / oracle mode coefficient (real) | exact / VQITE / oracle modal leakage | tangent residual | metric condition max |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 1 | 0.1 | 0.9718 / 0.1685 | 0.9925 / 0.0866 | 0.7224 / 0.7017 | 0.9826 / 0.9741 / 0.9826 | 0.6081 / 0.5739 | 116.5 / 114.5 / 116.5 | 0.321 / 0.4871 / 0.4913 | 0.0001314 / 6.288e-06 / 3.125e-06 | 0.9999 | 1.68 |
| 0.0 | 8x16 | 1 | 1.0 | 0.6603 / 0.6122 | 0.9430 / 0.2405 | 0.2669 / 0.1181 | 0.9702 / 0.7696 / 0.9702 | 0.08301 / 0.01625 | 113.6 / 71.48 / 113.6 | 0.008614 / 0.3848 / 0.4851 | 6.116e-05 / 0.0001642 / 1.111e-06 | 0.9964 | 1.71 |
| 0.0 | 8x16 | 2 | 0.1 | 0.9718 / 0.1685 | 0.9925 / 0.0866 | 0.7224 / 0.7017 | 0.9826 / 0.9741 / 0.9826 | 0.6081 / 0.5739 | 116.5 / 114.5 / 116.5 | 0.321 / 0.4871 / 0.4901 | 0.0001314 / 6.288e-06 / 8.331e-05 | 0.9923 | 7.44e+16 |
| 0.0 | 8x16 | 2 | 1.0 | 0.0066 / 1.3558 | 0.2557 / 0.9943 | 0.2669 / 0.0096 | 0.9702 / 0.2430 / 0.9702 | 0.08301 / 0.0001072 | 113.6 / 7.126 / 113.6 | 0.008614 / 0.009808 / 0.4851 | 6.116e-05 / 0.7402 / 1.495e-06 | 0.9888 | 7.44e+16 |
| 0.0 | 16x32 | 1 | 0.1 | 0.8831 / 0.3473 | 0.9913 / 0.0934 | 0.5917 / 0.5200 | 0.9816 / 0.9716 / 0.9816 | 0.1455 / 0.1124 | 120 / 117.5 / 120 | 0.307 / 0.4858 / 0.4908 | 0.0001479 / 1.398e-06 / 7.378e-07 | 1 | 1.62 |
| 0.0 | 16x32 | 1 | 1.0 | 0.3702 / 0.8850 | 0.9426 / 0.2414 | 0.2059 / 0.0173 | 0.9702 / 0.7494 / 0.9702 | 0.01762 / 0.0001238 | 117.2 / 69.93 / 117.2 | 0.006304 / 0.3747 / 0.4851 | 4.891e-05 / 1.261e-05 / 1.893e-07 | 0.9989 | 1.62 |
| 0.0 | 16x32 | 2 | 0.1 | 0.8831 / 0.3473 | 0.9913 / 0.0934 | 0.5917 / 0.5200 | 0.9816 / 0.9716 / 0.9816 | 0.1455 / 0.1124 | 120 / 117.5 / 120 | 0.307 / 0.4858 / 0.4908 | 0.0001479 / 1.398e-06 / 1.277e-06 | 0.9997 | 2.61e+16 |
| 0.0 | 16x32 | 2 | 1.0 | 0.0265 / 1.2941 | 0.0068 / 1.3546 | 0.2059 / 0.0000 | 0.9702 / 0.0057 / 0.9702 | 0.01762 / 5.293e-10 | 117.2 / 0.004007 / 117.2 | 0.006304 / 0.0001785 / 0.4851 | 4.891e-05 / 0.9834 / 1.783e-06 | 0.9971 | 6.42e+16 |
| 0.2 | 8x16 | 1 | 0.1 | 0.9813 / 0.1371 | 0.9931 / 0.0832 | 0.7665 / 0.7520 | 0.9834 / 0.9756 / 0.9834 | 0.4927 / 0.4741 | 121 / 119.1 / 121 | 0.3271 / 0.4881 / 0.4919 | 0.0002003 / 9.86e-05 / 4.264e-05 | 0.9992 | 1.74 |
| 0.2 | 8x16 | 1 | 1.0 | 0.6779 / 0.5944 | 0.9439 / 0.2385 | 0.2920 / 0.1490 | 0.9707 / 0.7821 / 0.9707 | 0.07148 / 0.01861 | 117.9 / 76.54 / 117.9 | 0.01061 / 0.3915 / 0.4852 | 7.029e-05 / 0.0004851 / 1.688e-05 | 0.9829 | 1.8 |
| 0.2 | 8x16 | 2 | 0.1 | 0.9813 / 0.1371 | 0.9931 / 0.0832 | 0.7665 / 0.7520 | 0.9834 / 0.9756 / 0.9834 | 0.4927 / 0.4741 | 121 / 119.1 / 121 | 0.3271 / 0.4881 / 0.4919 | 0.0002003 / 9.86e-05 / 4.395e-05 | 0.9962 | 1.28e+17 |
| 0.2 | 8x16 | 2 | 1.0 | 0.0590 / 1.2305 | 0.0016 / 1.3859 | 0.2920 / 0.0080 | 0.9707 / 0.2878 / 0.9707 | 0.07148 / 5.43e-05 | 117.9 / 10.37 / 117.9 | 0.01061 / 0.02213 / 0.4726 | 7.029e-05 / 0.9966 / 0.002237 | 0.9716 | 1.28e+17 |
| 0.2 | 16x32 | 1 | 0.1 | 0.9218 / 0.2825 | 0.9922 / 0.0882 | 0.6359 / 0.5840 | 0.9830 / 0.9740 / 0.9830 | 0.1295 / 0.1092 | 127.6 / 125.3 / 127.6 | 0.3147 / 0.4873 / 0.4916 | 0.0002084 / 4.55e-05 / 1.191e-05 | 0.9999 | 1.67 |
| 0.2 | 16x32 | 1 | 1.0 | 0.4089 / 0.8492 | 0.9453 / 0.2354 | 0.2270 / 0.0268 | 0.9715 / 0.7689 / 0.9715 | 0.01649 / 0.0002304 | 124.6 / 78.09 / 124.6 | 0.007957 / 0.3847 / 0.4856 | 5.88e-05 / 7.552e-05 / 2.257e-05 | 0.9958 | 1.68 |
| 0.2 | 16x32 | 2 | 0.1 | 0.9218 / 0.2825 | 0.9922 / 0.0882 | 0.6359 / 0.5840 | 0.9830 / 0.9740 / 0.9830 | 0.1295 / 0.1092 | 127.6 / 125.3 / 127.6 | 0.3147 / 0.4873 / 0.4916 | 0.0002084 / 4.55e-05 / 1.192e-05 | 0.9995 | 3.05e+16 |
| 0.2 | 16x32 | 2 | 1.0 | 0.0003 / 1.4025 | 0.0447 / 1.2559 | 0.2270 / 0.0000 | 0.9715 / 0.0041 / 0.9715 | 0.01649 / 2.592e-13 | 124.6 / 0.00217 / 124.6 | 0.007957 / -4.141e-05 / 0.4855 | 5.88e-05 / 0.9547 / 2.714e-05 | 0.9906 | 3.05e+16 |

The Fourier normalized exact targets already have high overlap with the initial state: at s=1, this no-evolution fidelity ranges from 0.9426 to 0.9455 across the meshes and beta values. The depth-1 VQITE and oracle fidelities are almost the same as that baseline. Therefore high Fourier endpoint fidelity alone is not evidence that VQITE followed the heat trajectory; the high tangent residual and norm/energy gaps show that the full physical evolution is not accurately reproduced. In contrast, Gaussian depth-1 VQITE endpoint fidelity is lower (about 0.37–0.68 in the matching cases), but Fourier depth 2 remains ill-conditioned and inaccurate on several cases. The Fourier initial condition makes the normalized target easier to overlap with because its exact normalized state stays close to the prepared initial state, while the local tangent limitation remains.

The tables separate endpoint representability (oracle fidelity), propagated-state accuracy (VQITE fidelity), and the local tangent mismatch. The complex Fourier coefficient has separate real/imaginary components in the data CSV; modal energy uses absolute squares, so imaginary circuit amplitudes are retained correctly. Optimization failures and non-convergence remain recorded in the restart data; no global optimum is presumed.

Outputs are in `results/data/fourier/` and `results/figures/fourier/`. Run `.venv/bin/python experiments/run_fourier_experiment.py` to reproduce the Fourier experiment and this comparison.
