# Heat on a curved shell: VQITE results

## Main report

### Method and baseline
The supplied cotangent finite-element package was preserved. `check_package.py` passes all checks, and its eight matrix-exponential reference rows reproduce the shipped CSV within 3.33e-16 maximum absolute difference. The source remains fixed at (4,0,0) for both beta values. At beta=0.2, vertex (theta,phi)=(0,0) is (4.2,0,0), giving initial Gaussian value 0.8007374.

PennyLane 0.45.1 on `default.qubit` handles the circuit. A normalized unpadded psi0 is prepared by `qml.StatePrep`; native `qml.RY`, `qml.RZ`, and `qml.IsingZZ` gates form the depth-1/2 ansatz. PennyLane Autograd differentiates the real and imaginary state-QNode outputs; PennyLane parameter-shift differentiates the production `SparseHamiltonian` expectation QNode. The sparse mesh operator was also decomposed with `qml.pauli_decompose`, and its expectation was independently compared with the sparse QNode. A pilot Pauli-sum expectation route was abandoned after a 108-term depth-2 case remained incomplete for about 38 minutes; this was an interrupted pilot, not a reported trajectory runtime. The classical initial vector remains unnormalized; the circuit uses psi0/||psi0|| and the original norm is stored in the experiment CSV. The McLachlan update uses A theta_dot=-C with truncated SVD and explicit Euler. Norm retention is reconstructed from the energy integral. State-preparation synthesis and physical gate cost are idealized and excluded. The alternative is sparse implicit Euler on the unnormalized state.

### Results and limits
The experiment grid covers beta=0,0.2; meshes 8x16 and 16x32 (128 and 512 vertices); depths 1 and 2; dt=0.05; and s=0.1,1. At s=1 the largest observed absolute heat-fraction error is 0.584, and the largest norm-retention error is 0.284. The best combined endpoint case was beta=0.0, mesh=8x16, depth=1; its heat and norm absolute errors were 0.079 and 0.149. The maximum absolute imaginary component of the heat-fraction ratio over the recorded trajectories is 0.639. The maximum raw metric condition number is 2.26e+33, and a run required up to 2373 PennyLane device executions. `qml.pauli_decompose` produced at most 7844 terms, with maximum measured decomposition time 0.980s. This grid does not demonstrate reliable accuracy or a computational advantage.

| beta | mesh | depth | s | heat abs. error | norm abs. error | params | QML depth* | Pauli terms | runtime (s) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 8x16 | 1 | 1.0 | 0.07899 | 0.1488 | 21 | 10 | 108 | 13.8 |
| 0.0 | 8x16 | 2 | 1.0 | 0.2645 | 0.2573 | 42 | 19 | 108 | 33.4 |
| 0.0 | 16x32 | 1 | 1.0 | 0.07457 | 0.1887 | 27 | 12 | 416 | 82.4 |
| 0.0 | 16x32 | 2 | 1.0 | 0.5843 | 0.2059 | 54 | 23 | 416 | 177 |
| 0.2 | 8x16 | 1 | 1.0 | 0.1295 | 0.143 | 21 | 10 | 1341 | 15.5 |
| 0.2 | 8x16 | 2 | 1.0 | 0.2824 | 0.2839 | 42 | 19 | 1341 | 35.1 |
| 0.2 | 16x32 | 1 | 1.0 | 0.1682 | 0.2001 | 27 | 12 | 7844 | 77.8 |
| 0.2 | 16x32 | 2 | 1.0 | 0.4662 | 0.227 | 54 | 23 | 7844 | 158 |

*PennyLane resource depth includes its ideal StatePrep operation. Ansatz logical depth is also stored separately in the CSV. Runtime is simulator wall time for the recorded VQITE trajectory; it is not circuit depth.

![Heat fraction trajectories](../results/figures/trajectory_heat.png)

![Norm retention trajectories](../results/figures/trajectory_norm.png)

![Errors versus ansatz depth](../results/figures/error_vs_depth.png)

Implicit Euler at dt=0.05 has smaller endpoint errors than VQITE in these small-mesh comparison cases, but it is a classical alternative and does not establish a quantum speedup. Runtime excludes physical state-preparation and measurement costs; the experiment uses exact statevector simulation, whose memory and work scale exponentially in qubit count. These results therefore do not support a quantum-advantage claim.

![Alternative comparison](../results/figures/alternative_comparison.png)

![Mesh scaling](../results/figures/error_vs_mesh.png)

![Effect of beta](../results/figures/beta_comparison.png)

### Reproduction and artifacts
Run `.venv/bin/python scripts/reproduce_all.py` to rerun the experiments, numerical refinements, figures, and this report. The measured summary is `results/data/experiment_summary.csv`; focused time-step checks are in `results/data/timestep_diagnostics.csv`; figures are in `results/figures/`.

Focused timestep data show that for beta=0 on 8x16 at s=1, VQITE depth 1 heat absolute error changes from 0.07899 at dt=0.05 to 0.07492 at dt=0.01, while its norm error remains about 0.14865. Implicit Euler heat error falls from 0.02119 at dt=0.1 to 0.00272 at dt=0.0125. This separates timestep refinement from the remaining variational error.

## Appendix: numerical safeguards and scope
- S symmetry, S sqrt(m)=0, and the smallest four algebraic eigenvalues were checked on each required beta/mesh combination. Smallest eigenvalues are zero to numerical precision and no materially negative eigenvalue was observed.
- Classical area errors against 4 pi^2 R are -4.103% (8x16), -1.040% (16x32), and -0.261% (32x64); the supplied self-check applies its stated 2% and 0.5% tolerances to the latter two meshes.
- Global-phase-aligned state errors, parameter counts, PennyLane resource depth, device execution counts, simulator runtime, metric rank/condition, and linear residuals are included in the CSV. State preparation is treated as exact input; synthesis and physical gate cost are excluded.
- The Pauli decompositions contain up to 7844 terms (upper bound 16,384 for 7 qubits and 262,144 for 9). Maximum coefficient magnitude is 20.14, maximum Pauli-versus-sparse expectation discrepancy is 4.11e-09, and maximum decomposition time is 0.980s. Process RSS fields are process-wide high-water counters, not isolated allocation measurements.
- Depth 1 and 2 do not necessarily produce monotonic accuracy; more depth adds redundant tangent directions and can worsen conditioning. The PDF does not specify error thresholds, exact depths, step sizes, or cost accounting, so these are documented experimental choices.
- Results are simulator studies, not hardware measurements. No finite-shot sampling, hardware noise, or VQLS was used.

![Parameter count](../results/figures/parameters_vs_qubits.png)

![Runtime](../results/figures/runtime_vs_mesh.png)

![Metric conditioning and residual](../results/figures/metric_diagnostics.png)

![Hamiltonian decomposition](../results/figures/hamiltonian_decomposition.png)
