# Numerical methodology

## Model and source convention

The supplied mesh implements the torus-shaped shell with R=3, r0=1 and beta in {0,0.2}. The hot spot is fixed in Cartesian space at x_src=(4,0,0) in both geometries. The beta=0.2 vertex at angular coordinate (0,0) is (4.2,0,0), so its Gaussian value is exp(-0.2^2/(2*0.3^2))=0.8007374. The shipped `shell_operator.py` and other supplied reference files are preserved unchanged.

## State preparation and ansatz

For N vertices, amplitude encoding uses n=ceil(log2(N)) qubits. The unnormalized classical vector psi0 is divided by ||psi0|| and zero-padded to length 2^n; the original scale is retained. Basis index i corresponds to vertex i for i<N. The added simulator starts from this exact vector and applies depth d layers of Ry and Rz rotations on each qubit, followed by trainable nearest-neighbor RZZ gates. Every trainable gate is identity at zero parameters, so the ansatz equals the input state initially. Parameter count is d(2n+|E|), where E is a linear nearest-neighbor chain for n<3 and a ring for n>=3.

This is exact NumPy statevector simulation. It assumes ideal amplitude loading and omits the physical gate count/cost to prepare an arbitrary mesh-dependent vector, data loading, shots, and noise. It is not evidence of a hardware resource advantage.

## McLachlan update

For the normalized target, dphi/ds=-(S-<S>)phi. Tangent derivatives are computed with the state-vector parameter shift for exp(-i theta P/2): [phi(theta+pi/2)-phi(theta-pi/2)]/(2 sqrt(2)). The projected metric and force use the assignment definitions; at each step, A theta_dot=-C is solved with truncated SVD at relative cutoff 1e-10. The run records singular values, numerical rank, raw condition number, residual, and update norm. Explicit Euler updates parameters; trapezoidal quadrature of <S> reconstructs physical norm retention.

The heat fraction uses complex linear sums sum_near sqrt(m_i)phi_i / sum_all sqrt(m_i)phi_i. The real part is reported; the imaginary part is preserved as a diagnostic. Probabilities and absolute amplitudes are not substituted. Statevector comparisons remove global phase.

## Reference and alternative

The unchanged classical baseline uses `expm_multiply(-s*S, psi0)`. The alternative is implicit Euler on unnormalized psi: (I+dt S)psi_(k+1)=psi_k, solved with sparse direct solves. This is a classical numerical alternative, not VQLS. Both methods are compared to the matrix exponential at common times.

## Experiment choices

The assignment leaves exact meshes, depths, dt, error thresholds, and cost units unspecified. Experiments use the supplied 8x16 and 16x32 meshes, both beta values, depths 1 and 2, dt=0.05, and endpoints s=0.1 and 1. Focused refinement uses dt=.1,.05,.025,.0125 for implicit Euler and dt=.05,.025,.01 for depth-1 VQITE on 8x16. All choices and outputs are recorded in `results/data`.
