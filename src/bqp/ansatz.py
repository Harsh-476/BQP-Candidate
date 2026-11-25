"""PennyLane implementation of a layered hardware-efficient ansatz."""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy import sparse as sp


class HardwareEfficientAnsatz:
    """StatePrep + trainable Ry/Rz rotations and nearest-neighbor IsingZZ.

    ``default.qubit`` simulates all circuit operations. The input amplitudes are
    normalized classically, while PennyLane's ``qml.StatePrep`` performs the
    actual circuit initialization and zero padding.
    """

    def __init__(self, initial_state: np.ndarray, depth: int, operator,
                 hamiltonian=None, energy_diff_method: str | None = None,
                 seed: int = 7, connectivity: str = "ring"):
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
        if connectivity not in {"ring", "all_to_all"}:
            raise ValueError("connectivity must be 'ring' or 'all_to_all'")
        self.connectivity = connectivity
        if connectivity == "all_to_all":
            self.edges = [(q, r) for q in range(self.n_qubits) for r in range(q + 1, self.n_qubits)]
        else:
            self.edges = ([(q, q + 1) for q in range(self.n_qubits - 1)]
                          if self.n_qubits < 3 else
                          [(q, (q + 1) % self.n_qubits) for q in range(self.n_qubits)])
        self.n_parameters = self.depth * (2 * self.n_qubits + len(self.edges))
        self.gate_count = self.depth * (2 * self.n_qubits + len(self.edges))
        edge_layers = 1 if len(self.edges) <= 1 else (2 if self.n_qubits % 2 == 0 else 3)
        self.logical_ansatz_depth = self.depth * (2 + edge_layers)
        self.device_name = "default.qubit"
        self.device = qml.device(self.device_name, wires=self.n_qubits, shots=None, seed=self.seed)
        self._initial_state_pl = pnp.array(state, requires_grad=False)

        padded_operator = self._pad_operator(operator.tocsr())
        self.sparse_hamiltonian = qml.SparseHamiltonian(padded_operator, wires=range(self.n_qubits))
        self.hamiltonian = hamiltonian if hamiltonian is not None else self.sparse_hamiltonian
        self.hamiltonian_representation = "PennyLane Pauli Hamiltonian" if hamiltonian is not None else "PennyLane SparseHamiltonian"
        self.energy_diff_method = energy_diff_method or (
            "backprop" if hamiltonian is not None else "parameter-shift")

        @qml.qnode(self.device, interface="autograd", diff_method="backprop")
        def state_qnode(theta):
            qml.StatePrep(self._initial_state_pl, wires=range(self.n_qubits),
                          pad_with=0.0, normalize=False)
            self._enqueue_ansatz(theta)
            return qml.state()

        @qml.qnode(self.device, interface="autograd", diff_method=self.energy_diff_method)
        def energy_qnode(theta):
            qml.StatePrep(self._initial_state_pl, wires=range(self.n_qubits),
                          pad_with=0.0, normalize=False)
            self._enqueue_ansatz(theta)
            return qml.expval(self.hamiltonian)

        self.state_qnode = state_qnode
        self.energy_qnode = energy_qnode
        self._real_state_qnode = lambda theta: qml.math.real(self.state_qnode(theta))
        self._imag_state_qnode = lambda theta: qml.math.imag(self.state_qnode(theta))
        self._state_real_jacobian = qml.jacobian(self._real_state_qnode)
        self._state_imag_jacobian = qml.jacobian(self._imag_state_qnode)
        self._energy_gradient_qnode = qml.grad(self.energy_qnode)

    def _pad_operator(self, operator: sp.csr_matrix) -> sp.csr_matrix:
        if operator.shape[0] == self.state_dimension:
            return operator.astype(np.complex128).tocsr()
        pad = self.state_dimension - operator.shape[0]
        if pad < 0:
            raise ValueError("operator exceeds the allocated qubit Hilbert space")
        return sp.block_diag((operator.astype(np.complex128), sp.csr_matrix((pad, pad))),
                             format="csr")

    def _enqueue_ansatz(self, theta) -> None:
        p = 0
        for _ in range(self.depth):
            for wire in range(self.n_qubits):
                qml.RY(theta[p], wires=wire)
                qml.RZ(theta[p + 1], wires=wire)
                p += 2
            for wire1, wire2 in self.edges:
                qml.IsingZZ(theta[p], wires=[wire1, wire2])
                p += 1

    def _parameters(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.n_parameters,):
            raise ValueError(f"expected {self.n_parameters} parameters, got {theta.shape}")
        return pnp.array(theta, requires_grad=True)

    def state(self, theta: np.ndarray) -> np.ndarray:
        """Execute the PennyLane state QNode and return its measured state output."""
        return np.asarray(self.state_qnode(self._parameters(theta)), dtype=np.complex128)

    def derivatives(self, theta: np.ndarray) -> np.ndarray:
        """Differentiate state-QNode real and imaginary outputs with Autograd."""
        params = self._parameters(theta)
        real_jac = np.asarray(self._state_real_jacobian(params), dtype=float)
        imag_jac = np.asarray(self._state_imag_jacobian(params), dtype=float)
        # PennyLane/autograd's Jacobian axes are (state index, parameter).
        return (real_jac + 1j * imag_jac).T

    def energy(self, theta: np.ndarray) -> float:
        return float(np.real(np.asarray(self.energy_qnode(self._parameters(theta)))))

    def energy_gradient(self, theta: np.ndarray) -> np.ndarray:
        """PennyLane-native derivative of the Hamiltonian expectation QNode."""
        return np.asarray(self._energy_gradient_qnode(self._parameters(theta)), dtype=float)

    def circuit_resources(self, theta: np.ndarray | None = None) -> dict:
        params = np.zeros(self.n_parameters) if theta is None else np.asarray(theta, dtype=float)
        specs = qml.specs(self.state_qnode)(self._parameters(params))
        resources = specs.resources
        return {
            "device": self.device_name,
            "connectivity": self.connectivity,
            "ansatz_depth": self.depth,
            "logical_gate_depth": self.logical_ansatz_depth,
            "trainable_parameters": self.n_parameters,
            "gate_count_excluding_stateprep": self.gate_count,
            "pennylane_resource_depth_including_stateprep": int(resources.depth),
            "pennylane_total_gates_including_stateprep": int(resources.num_gates),
            "pennylane_gate_counts": dict(resources.gate_types),
        }
