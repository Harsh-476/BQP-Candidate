"""PennyLane real-amplitude hardware-efficient VQITE ansatz."""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy import sparse as sp


class RealAmplitudeHardwareEfficientAnsatz:
    """StatePrep + RY/brickwork-CNOT blocks with identity compensation.

    A block's requested variational core is Ry3 Eodd Ry2 Eeven Ry1. The
    appended inverse CNOT network Eeven^-1 Eodd^-1 (queued in the required
    application order) makes the complete block identity when all RY angles
    are zero. All gates are real, so real input amplitudes remain real.

    Odd-sized registers use an open nearest-neighbour chain. A periodic edge
    cannot be assigned to two non-overlapping alternating bond parities for an
    odd ring; omitting it preserves a genuine even/odd brickwork schedule.
    """

    def __init__(self, initial_state: np.ndarray, depth: int, operator,
                 seed: int = 7):
        if depth < 1:
            raise ValueError("depth must be at least one")
        state = np.asarray(initial_state, dtype=np.complex128)
        if state.ndim != 1 or state.size == 0:
            raise ValueError("initial_state must be a non-empty vector")
        if not np.isclose(np.linalg.norm(state), 1.0, atol=1e-12):
            raise ValueError("initial_state must be normalized")
        if not sp.issparse(operator):
            operator = sp.csr_matrix(operator)
        if operator.shape != (state.size, state.size):
            raise ValueError("operator and initial state dimensions must agree")

        self.initial_state = state.copy()
        self.n_qubits = max(1, int(np.ceil(np.log2(state.size))))
        self.state_dimension = 1 << self.n_qubits
        self.depth = int(depth)
        self.seed = int(seed)
        self.n_parameters = 3 * self.n_qubits * self.depth
        self.even_bonds = [(q, q + 1) for q in range(0, self.n_qubits - 1, 2)]
        self.odd_bonds = [(q, q + 1) for q in range(1, self.n_qubits - 1, 2)]
        self.device_name = "default.qubit"
        self.device = qml.device(self.device_name, wires=self.n_qubits, shots=None, seed=self.seed)
        self._initial_state_pl = pnp.array(state, requires_grad=False)
        pad = self.state_dimension - state.size
        padded = (sp.block_diag((operator.tocsr(), sp.csr_matrix((pad, pad))), format="csr")
                  if pad else operator.tocsr())
        self.hamiltonian = qml.SparseHamiltonian(padded, wires=range(self.n_qubits))
        self.energy_diff_method = "parameter-shift"
        self.gate_count = self.depth * (3*self.n_qubits + 2*(self.n_qubits-1))
        self.logical_ansatz_depth = 7*self.depth
        self.connectivity = "open-chain even/odd nearest-neighbour CNOT brickwork plus inverse compensation"

        @qml.qnode(self.device, interface="autograd", diff_method="backprop")
        def state_qnode(theta):
            qml.StatePrep(self._initial_state_pl, wires=range(self.n_qubits),
                          pad_with=0.0, normalize=False)
            self._enqueue(theta)
            return qml.state()

        @qml.qnode(self.device, interface="autograd", diff_method="parameter-shift")
        def energy_qnode(theta):
            qml.StatePrep(self._initial_state_pl, wires=range(self.n_qubits),
                          pad_with=0.0, normalize=False)
            self._enqueue(theta)
            return qml.expval(self.hamiltonian)

        self.state_qnode = state_qnode
        self.energy_qnode = energy_qnode
        self._real_jac = qml.jacobian(lambda theta: qml.math.real(state_qnode(theta)))
        self._imag_jac = qml.jacobian(lambda theta: qml.math.imag(state_qnode(theta)))
        self._energy_grad = qml.grad(energy_qnode)

    def _enqueue_ry_layer(self, theta, start):
        for wire in range(self.n_qubits):
            qml.RY(theta[start + wire], wires=wire)

    def _enqueue_bonds(self, bonds):
        for control, target in bonds:
            qml.CNOT(wires=[control, target])

    def _enqueue(self, theta):
        for block in range(self.depth):
            start = 3 * self.n_qubits * block
            # Ucore = Ry3 Eodd Ry2 Eeven Ry1; queue order acts right-to-left.
            self._enqueue_ry_layer(theta, start)
            self._enqueue_bonds(self.even_bonds)
            self._enqueue_ry_layer(theta, start + self.n_qubits)
            self._enqueue_bonds(self.odd_bonds)
            self._enqueue_ry_layer(theta, start + 2*self.n_qubits)
            # Fixed compensation: Eeven^-1 Eodd^-1 after the core. CNOTs are
            # self-inverse; queue Eodd then Eeven to apply Eeven^-1 Eodd^-1.
            self._enqueue_bonds(self.odd_bonds)
            self._enqueue_bonds(self.even_bonds)

    def _parameters(self, theta):
        values = np.asarray(theta, dtype=float)
        if values.shape != (self.n_parameters,):
            raise ValueError(f"expected {self.n_parameters} parameters, got {values.shape}")
        return pnp.array(values, requires_grad=True)

    def state(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self.state_qnode(self._parameters(theta)), dtype=np.complex128)

    def derivatives(self, theta: np.ndarray) -> np.ndarray:
        params = self._parameters(theta)
        real = np.asarray(self._real_jac(params), dtype=float)
        imag = np.asarray(self._imag_jac(params), dtype=float)
        return (real + 1j*imag).T

    def energy(self, theta: np.ndarray) -> float:
        return float(np.real(np.asarray(self.energy_qnode(self._parameters(theta)))))

    def energy_gradient(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self._energy_grad(self._parameters(theta)), dtype=float)

    def circuit_resources(self, theta: np.ndarray | None = None) -> dict:
        params = np.zeros(self.n_parameters) if theta is None else np.asarray(theta, dtype=float)
        resources = qml.specs(self.state_qnode)(self._parameters(params)).resources
        return {
            "device": self.device_name,
            "ansatz_depth": self.depth,
            "logical_gate_depth": self.logical_ansatz_depth,
            "trainable_parameters": self.n_parameters,
            "gate_count_excluding_stateprep": self.gate_count,
            "pennylane_resource_depth_including_stateprep": int(resources.depth),
            "pennylane_total_gates_including_stateprep": int(resources.num_gates),
            "pennylane_gate_counts": dict(resources.gate_types),
            "even_bonds": list(self.even_bonds),
            "odd_bonds": list(self.odd_bonds),
            "wraparound_bond_used": False,
            "identity_compensation_cnot_count": 2*(self.n_qubits-1),
        }
