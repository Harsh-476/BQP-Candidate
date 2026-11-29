import numpy as np
import pennylane as qml
from scipy import sparse as sp

from bqp.real_amplitude_ansatz import RealAmplitudeHardwareEfficientAnsatz


def test_zero_parameter_identity_real_state_and_gate_set():
    initial = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    operator = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr", dtype=complex)
    ansatz = RealAmplitudeHardwareEfficientAnsatz(initial, 1, operator)
    theta = np.zeros(ansatz.n_parameters)
    state = ansatz.state(theta)
    resources = ansatz.circuit_resources(theta)

    assert ansatz.n_parameters == 3 * ansatz.n_qubits
    assert np.allclose(state, initial, atol=1e-12)
    assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-12)
    assert np.max(np.abs(state.imag)) < 1e-12
    assert "RY" in resources["pennylane_gate_counts"]
    assert "CNOT" in resources["pennylane_gate_counts"]
    assert not ({"RZ", "IsingZZ", "PauliRot"} & set(resources["pennylane_gate_counts"]))


def test_real_amplitude_state_derivative_matches_finite_difference():
    initial = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    operator = sp.diags([0.0, 1.0, 2.0, 3.0], format="csr", dtype=complex)
    ansatz = RealAmplitudeHardwareEfficientAnsatz(initial, 1, operator)
    theta = np.zeros(ansatz.n_parameters)
    derivative = ansatz.derivatives(theta)[0]
    step = 1e-6
    plus, minus = theta.copy(), theta.copy()
    plus[0] += step
    minus[0] -= step
    numerical = (ansatz.state(plus) - ansatz.state(minus)) / (2 * step)
    assert np.allclose(derivative, numerical, atol=1e-9, rtol=1e-7)
