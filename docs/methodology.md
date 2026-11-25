# Numerical methodology

## Model and source convention

The supplied mesh implements the torus-shaped shell with R=3, r0=1 and beta in {0,0.2}. The hot spot is fixed in Cartesian space at x_src=(4,0,0) in both geometries. The beta=0.2 vertex at angular coordinate (0,0) is (4.2,0,0), so its Gaussian value is exp(-0.2^2/(2*0.3^2))=0.8007374. The shipped `shell_operator.py` and other supplied reference files are preserved unchanged.

## PennyLane state preparation and ansatz

For N vertices, amplitude encoding uses n=ceil(log2(N)) qubits. The unnormalized classical vector psi0 is normalized and passed unpadded to native `qml.StatePrep`, which zero-pads unused computational basis states. The original scale ||psi0|| is retained and recorded as `classical_initial_state_norm` in the experiment CSV. Basis index i corresponds to vertex i for i<N. A QNode on `qml.device("default.qubit", wires=n, shots=None)` applies depth d layers of native `qml.RY`, `qml.RZ`, and trainable `qml.IsingZZ` gates. Every trainable gate is identity at zero parameters, so the ansatz matches the encoded initial state. Parameter count is d(2n+|E|), where E is a nearest-neighbor chain for n<3 and a ring for n>=3.

The PennyLane state QNode's real and imaginary outputs are differentiated with PennyLane Autograd backpropagation. Production energy uses a QNode expectation of PennyLane `qml.SparseHamiltonian`, differentiated with the framework's parameter-shift transform. Pauli Hamiltonian expectations are independently compared and their backpropagation is tested on a small system. `qml.specs` and `qml.Tracker` record circuit resources, device executions, and simulator runtime.

Ideal `qml.StatePrep` synthesis and hardware execution costs are excluded. This is a statevector simulation, not hardware execution, and does not support a quantum-advantage claim.

## Hamiltonian representation

The cotangent operator remains SciPy sparse for classical evolution. PennyLane `qml.pauli_decompose(S, wire_order=range(n), pauli=True)` accepts the sparse input and returns a PauliSentence. Its Pauli QNode expectation is independently compared with a PennyLane `qml.SparseHamiltonian` QNode. The decomposition is tractable for the tested matrices, but a pilot Pauli-sum expectation route was abandoned after a 108-term depth-2 case remained incomplete for about 38 minutes. That interrupted pilot is not a reported trajectory runtime. Production VQITE therefore evaluates PennyLane `qml.SparseHamiltonian` expectations with PennyLane parameter-shift on all meshes. Pauli term counts, coefficient statistics, decomposition runtime, and process peak-memory counters remain recorded in `results/data/hamiltonian_decomposition.csv`.

The decomposition space has an upper bound of 4^n Pauli words. The supplied 7- and 9-qubit meshes produce 108–7,844 nonzero terms. SparseHamiltonian avoids repeated Pauli-term traversal and finite-shot measurement grouping while preserving a sparse matrix representation; Pauli sums expose their measurement-term count. The exact simulator uses analytic expectations, so finite-shot grouping overhead is not included. The recorded memory counters are process-wide high-water marks, not isolated per-call allocation measurements.

## McLachlan update

For the normalized target, dphi/ds=-(S-<S>)phi. PennyLane Autograd backprop differentiates the real and imaginary outputs of the state QNode. The production energy expectation is a PennyLane SparseHamiltonian QNode differentiated by PennyLane parameter-shift. A separate small-system test verifies PennyLane backpropagation of a Pauli-Hamiltonian QNode against finite differences. From dE/dtheta_i=2 Re<d_i|S|phi>, the force is C_i=0.5*dE/dtheta_i - E*Re<d_i|phi>, retaining the projected gauge correction. At each step, A theta_dot=-C is solved with truncated SVD at relative cutoff 1e-10. The run records singular values, numerical rank, raw condition number, residual, and update norm. Explicit Euler updates parameters; trapezoidal quadrature of <S> reconstructs physical norm retention.

The heat fraction uses complex linear sums sum_near sqrt(m_i)phi_i / sum_all sqrt(m_i)phi_i. The real part is reported; the imaginary part is preserved as a diagnostic. Probabilities and absolute amplitudes are not substituted. PennyLane state outputs are compared after removing global phase.

## Reference and alternative

The unchanged classical baseline uses `expm_multiply(-s*S, psi0)`. The alternative is implicit Euler on unnormalized psi: (I+dt S)psi_(k+1)=psi_k, solved with sparse direct solves. This is a classical numerical alternative, not VQLS. Both methods are compared to the matrix exponential at common times.

## Experiment choices

The assignment leaves exact meshes, depths, dt, error thresholds, and cost units unspecified. Experiments use the supplied 8x16 and 16x32 meshes, both beta values, depths 1 and 2, dt=0.05, and endpoints s=0.1 and 1. Focused refinement uses dt=.1,.05,.025,.0125 for implicit Euler and dt=.05,.025,.01 for depth-1 VQITE on 8x16. All choices and outputs are recorded in `results/data`.
