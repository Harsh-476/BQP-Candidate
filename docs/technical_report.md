# Heat on a curved shell: VQITE results

## Main report

### Method and baseline
The supplied cotangent finite-element package was preserved. `check_package.py` passes all checks, and its eight matrix-exponential reference rows reproduce the shipped CSV within 3.33e-16 maximum absolute difference. The source remains fixed at (4,0,0) for both beta values. At beta=0.2, vertex (theta,phi)=(0,0) is (4.2,0,0), giving initial Gaussian value 0.8007374.

The variational model uses amplitude encoding of the unnormalized classical psi0 after normalization, retaining ||psi0|| separately. A NumPy statevector simulates depth-1/2 Ry/Rz/RZZ layers, initialized at zero parameters so the ansatz exactly reproduces the initial state. McLachlan A and C use parameter-shift state derivatives; explicit Euler integrates A theta_dot=-C, and truncated SVD solves the metric system. Norm retention is reconstructed from the energy integral. The alternative is sparse implicit Euler on the unnormalized state.

### Results and limits
The experiment grid covers beta=0,0.2; meshes 8x16 and 16x32 (128 and 512 vertices); depths 1 and 2; dt=0.05; and s=0.1,1. At s=1 the largest observed absolute heat-fraction error is 0.315, and the largest norm-retention error is 0.279. The best combined endpoint case was beta=0.0, mesh=16x32, depth=2; its heat and norm absolute errors were 0.0069 and 0.206. The maximum absolute imaginary component of the heat-fraction ratio over the recorded trajectories is 0.398, so the reported real part can hide a substantial complex-state discrepancy. This grid does not demonstrate reliable accuracy or a computational advantage. The maximum raw metric condition number reaches 2.79e+34; truncated-SVD solver diagnostics and residuals are retained in the data.

| beta | mesh | depth | s | heat abs. error | norm abs. error | parameters |
|---:|:---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 1 | 1.0 | 0.07899 | 0.1488 | 21 |
| 0.0 | 8x16 | 2 | 1.0 | 0.3147 | 0.2505 | 42 |
| 0.0 | 16x32 | 1 | 1.0 | 0.07457 | 0.1887 | 27 |
| 0.0 | 16x32 | 2 | 1.0 | 0.006897 | 0.2059 | 54 |
| 0.2 | 8x16 | 1 | 1.0 | 0.1295 | 0.143 | 21 |
| 0.2 | 8x16 | 2 | 1.0 | 0.04219 | 0.2789 | 42 |
| 0.2 | 16x32 | 1 | 1.0 | 0.1682 | 0.2001 | 27 |
| 0.2 | 16x32 | 2 | 1.0 | 0.2827 | 0.2269 | 54 |

![Heat fraction trajectories](../results/figures/trajectory_heat.png)

![Norm retention trajectories](../results/figures/trajectory_norm.png)

![Errors versus ansatz depth](../results/figures/error_vs_depth.png)

Implicit Euler at dt=0.05 has smaller endpoint errors than VQITE in these small-mesh comparison cases, but it is a classical alternative and does not establish a quantum speedup. Runtime excludes physical state-preparation and measurement costs; the experiment uses exact statevector simulation, whose memory and work scale exponentially in qubit count. These results therefore do not support a quantum-advantage claim.

![Alternative comparison](../results/figures/alternative_comparison.png)

![Mesh scaling](../results/figures/error_vs_mesh.png)

![Effect of beta](../results/figures/beta_comparison.png)

### Reproduction and artifacts
Run `.venv/bin/python scripts/reproduce_all.py` to rerun the experiments, numerical refinements, figures, and this report. The measured summary is `results/data/experiment_summary.csv`; focused time-step checks are in `results/data/timestep_diagnostics.csv`; figures are in `results/figures/`.

Focused timestep data show that for beta=0 on 8x16 at s=1, VQITE depth 1 heat absolute error changes from 0.07899 at dt=0.05 to 0.07506 at dt=0.01, while its norm error remains about 0.14865. Implicit Euler heat error falls from 0.02119 at dt=0.1 to 0.00272 at dt=0.0125. Thus the large VQITE discrepancy is mostly ansatz/variational error, not time-step error.

## Appendix: numerical safeguards and scope
- S symmetry, S sqrt(m)=0, and the smallest four algebraic eigenvalues were checked on each required beta/mesh combination. Smallest eigenvalues are zero to numerical precision and no materially negative eigenvalue was observed.
- Classical area errors against 4 pi^2 R are -4.103% (8x16), -1.040% (16x32), and -0.261% (32x64); the supplied self-check applies its stated 2% and 0.5% tolerances to the latter two meshes.
- Statevector global-phase-aligned errors, parameter counts, circuit-evaluation counts, runtime, metric rank/condition, and linear residuals are included in the CSV. State preparation is treated as exact input and its physical gate cost is excluded.
- Depth 1 and 2 do not necessarily produce monotonic accuracy; more depth adds redundant tangent directions and can worsen conditioning. The PDF does not specify error thresholds, exact depths, step sizes, or cost accounting, so these are documented experimental choices.
- Results are simulator studies, not hardware measurements. No finite-shot sampling, hardware noise, or VQLS was used.

![Parameter count](../results/figures/parameters_vs_qubits.png)

![Runtime](../results/figures/runtime_vs_mesh.png)

![Metric conditioning and residual](../results/figures/metric_diagnostics.png)
