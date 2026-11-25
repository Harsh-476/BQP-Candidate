"""PennyLane Pauli decomposition and sparse-Hamiltonian diagnostics."""
from __future__ import annotations

import resource
import time

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy import sparse as sp


def decompose_mesh_operator(operator, initial_state: np.ndarray, n_qubits: int) -> tuple[object, dict]:
    """Build a PennyLane Pauli Hamiltonian and compare it with sparse S.

    PennyLane's sparse-matrix input is used directly; no dense 2^n by 2^n
    matrix is constructed. The returned Pauli operator can be supplied to the
    ansatz energy-expectation QNode.
    """
    operator = operator.tocsr() if sp.issparse(operator) else sp.csr_matrix(operator)
    wires = range(n_qubits)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    sentence = qml.pauli_decompose(operator, wire_order=wires, pauli=True)
    pauli_hamiltonian = sentence.operation(wire_order=wires)
    elapsed = time.perf_counter() - start
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    coefficients = np.asarray([complex(c) for c in sentence.values()])

    dev = qml.device("default.qubit", wires=n_qubits, shots=None)
    init = pnp.array(np.asarray(initial_state, dtype=complex), requires_grad=False)
    sparse_h = qml.SparseHamiltonian(operator, wires=wires)

    @qml.qnode(dev)
    def sparse_energy():
        qml.StatePrep(init, wires=wires, pad_with=0.0, normalize=False)
        return qml.expval(sparse_h)

    @qml.qnode(dev)
    def pauli_energy():
        qml.StatePrep(init, wires=wires, pad_with=0.0, normalize=False)
        return qml.expval(pauli_hamiltonian)

    sparse_value = float(np.real(sparse_energy()))
    pauli_value = float(np.real(pauli_energy()))
    stats = {
        "n_qubits": int(n_qubits),
        "dimension": int(operator.shape[0]),
        "sparse_nnz": int(operator.nnz),
        "sparse_density": float(operator.nnz / (operator.shape[0] ** 2)),
        "pauli_terms": int(len(sentence)),
        "pauli_term_upper_bound": int(4 ** n_qubits),
        "decomposition_seconds": float(elapsed),
        "process_peak_rss_before_kib": int(rss_before),
        "process_peak_rss_after_kib": int(rss_after),
        "process_peak_rss_delta_kib": int(max(0, rss_after - rss_before)),
        "coefficient_max_abs": float(np.max(np.abs(coefficients))) if coefficients.size else 0.0,
        "coefficient_min_abs": float(np.min(np.abs(coefficients))) if coefficients.size else 0.0,
        "coefficient_l1": float(np.sum(np.abs(coefficients))),
        "coefficient_l2": float(np.linalg.norm(coefficients)),
        "sparse_qnode_energy": sparse_value,
        "pauli_qnode_energy": pauli_value,
        "pauli_sparse_abs_difference": abs(pauli_value - sparse_value),
        "energy_qnode_device": "PennyLane default.qubit",
    }
    return pauli_hamiltonian, stats
