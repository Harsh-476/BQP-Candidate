from __future__ import annotations

import numpy as np
import pennylane as qml
from scipy.sparse.linalg import eigsh

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import X_SRC, evolve, quantities
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.alternatives import evolve_implicit_euler
from bqp.mclachlan import metric_and_force, solve_metric
from bqp.integrator import evolve_vqite
from bqp.operator_representation import decompose_mesh_operator
from bqp.expressibility import make_fidelity_objective, tangent_projection
from bqp.observables import heat_fraction, norm_retention_from_energies
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error
from bqp.fourier_initial import fourier_initial_condition


def test_mesh_periodicity_and_source_geometry():
    X0, tri = build_mesh(0.0, 8, 16)
    Xd, _ = build_mesh(0.2, 8, 16)
    assert X0.shape == (128, 3) and tri.shape == (256, 3)
    assert np.all(tri >= 0) and np.all(tri < len(X0))
    assert np.allclose(X0[0], X_SRC)
    assert np.allclose(Xd[0], [4.2, 0, 0])


def test_stiffness_symmetry_psd_and_nullspace():
    X, tri = build_mesh(0.2, 8, 16)
    W, m, S = build_operators(X, tri)
    assert np.max(np.abs((S - S.T).data)) < 1e-12
    assert np.linalg.norm(S @ np.sqrt(m)) / np.linalg.norm(np.sqrt(m)) < 1e-12
    lowest = eigsh(S, k=4, which="SA", return_eigenvectors=False)
    assert lowest.min() > -1e-10
    assert abs(lowest.min()) < 1e-10


def test_initial_state_is_unnormalized_and_fixed_source():
    X, tri = build_mesh(0.2, 8, 16)
    _, m, _ = build_operators(X, tri)
    u0, psi0 = initial_state(X, m)
    expected = np.exp(-0.2**2 / (2 * 0.3**2))
    assert np.isclose(u0[0], expected)
    assert np.isclose(psi0[0], np.sqrt(m[0]) * u0[0])
    assert not np.isclose(np.linalg.norm(psi0), 1.0)


def test_amplitude_encoding_and_global_phase():
    v = np.array([1, 2, 3], dtype=float)
    phi, scale, nq = normalize_initial_amplitudes(v)
    assert nq == 2 and phi.shape == (3,)
    assert np.isclose(scale, np.linalg.norm(v))
    assert np.allclose(phi, v / scale)
    assert np.isclose(np.linalg.norm(phi), 1)
    qstate = HardwareEfficientAnsatz(phi, 1, np.eye(3)).state(np.zeros(5))
    assert np.allclose(qstate, np.r_[phi, 0.0])
    assert phase_aligned_error(qstate, qstate * np.exp(0.42j)) < 1e-12


def test_ansatz_zero_parameters_preserve_state_and_derivatives():
    initial, _, _ = normalize_initial_amplitudes(np.array([1.0, .4, .2, .1]))
    ansatz = HardwareEfficientAnsatz(initial, depth=2, operator=np.eye(4))
    theta = np.zeros(ansatz.n_parameters)
    state = ansatz.state(theta)
    assert np.allclose(state, initial)
    assert np.isclose(np.linalg.norm(state), 1.0)
    resources = ansatz.circuit_resources()
    assert resources["device"] == "default.qubit"
    assert {"RY", "RZ", "IsingZZ", "StatePrep"}.issubset(resources["pennylane_gate_counts"])
    derivatives = ansatz.derivatives(theta)
    eps = 1e-6
    for i in (0, 1, ansatz.n_parameters - 1):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += eps
        minus[i] -= eps
        finite_difference = (ansatz.state(plus) - ansatz.state(minus)) / (2 * eps)
        assert np.allclose(derivatives[i], finite_difference, atol=1e-8)


def test_mclachlan_force_sign_and_solver_diagnostics():
    initial, _, _ = normalize_initial_amplitudes(np.array([1.0, .3, .2, .1]))
    operator = np.diag([0.0, .3, .7, 1.1])
    ansatz = HardwareEfficientAnsatz(initial, 1, operator)
    theta = np.linspace(.02, .13, ansatz.n_parameters)
    state, deriv = ansatz.state(theta), ansatz.derivatives(theta)
    energy = ansatz.energy(theta)
    energy_grad = ansatz.energy_gradient(theta)
    A, C, energy = metric_and_force(state, deriv, energy, energy_grad)
    # Independent construction directly from the defining projected expressions.
    for i in range(len(C)):
        ov = np.vdot(deriv[i], state)
        direct = np.real(np.vdot(deriv[i], operator @ state) - ov * energy)
        assert np.isclose(C[i], direct, atol=1e-12)
    assert np.linalg.eigvalsh(A).min() > -1e-10
    for method in ("direct", "svd", "truncated_svd", "tikhonov"):
        velocity, info = solve_metric(A, C, method=method)
        assert np.all(np.isfinite(velocity))
        assert info["rank"] > 0 and info["residual"] < 1e-5
        assert len(info["singular_values"]) == len(C)
        assert np.linalg.norm(A @ velocity + C) < 1e-5


def test_vqite_sign_against_exact_one_qubit_imaginary_time():
    phi0, _, _ = normalize_initial_amplitudes(np.array([.8, .6]))
    S = np.diag([0., 1.])
    ansatz = HardwareEfficientAnsatz(phi0, 1, S)
    result = evolve_vqite(ansatz, np.zeros(ansatz.n_parameters),
                          np.array([[0., 0., 0.], [2., 0., 0.]]),
                          np.ones(2), np.zeros(3), .2, .001)
    exact = np.exp(-.2 * np.diag(S)) * phi0
    exact /= np.linalg.norm(exact)
    assert phase_aligned_error(exact, result["states"][-1]) < 2e-3
    exact_norm = np.linalg.norm(np.exp(-.2 * np.diag(S)) * phi0)
    assert abs(result["norm_retention"][-1] - exact_norm) < 1e-4
    assert result["device_executions"] > 0


def test_pennylane_pauli_decomposition_matches_sparse_expectation():
    operator = np.diag([0., .5, 1., 1.5])
    phi, _, _ = normalize_initial_amplitudes(np.array([1., .4, .2, .1]))
    _, stats = decompose_mesh_operator(operator, phi, 2)
    assert stats["pauli_terms"] <= stats["pauli_term_upper_bound"]
    assert stats["pauli_sparse_abs_difference"] < 1e-12
    assert stats["decomposition_seconds"] >= 0


def test_pauli_expectation_gradient_uses_pennylane_backprop():
    S = np.diag([0.0, .5, 1.0, 1.5])
    phi, _, _ = normalize_initial_amplitudes(np.array([1., .4, .2, .1]))
    pauli_h, _ = decompose_mesh_operator(S, phi, 2)
    ansatz = HardwareEfficientAnsatz(phi, 1, S, hamiltonian=pauli_h,
                                     energy_diff_method="backprop")
    theta = np.linspace(.03, .2, ansatz.n_parameters)
    grad = ansatz.energy_gradient(theta)
    eps = 1e-6
    for i in (0, len(theta) - 1):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += eps
        minus[i] -= eps
        fd = (ansatz.energy(plus) - ansatz.energy(minus)) / (2 * eps)
        assert np.isclose(grad[i], fd, atol=1e-7)


def test_oracle_fidelity_objective_and_gauge_fixed_tangent_projection():
    phi0, _, _ = normalize_initial_amplitudes(np.array([.8, .6]))
    S = np.diag([0.0, 1.0])
    ansatz = HardwareEfficientAnsatz(phi0, 1, S)
    theta = np.array([.1, -.08])
    target = np.array([.75, np.sqrt(1 - .75**2)], dtype=complex)
    objective = make_fidelity_objective(ansatz, target)
    ptheta = qml.numpy.array(theta, requires_grad=True)
    gradient = qml.grad(objective)(ptheta)
    eps = 1e-6
    plus, minus = theta.copy(), theta.copy()
    plus[0] += eps
    minus[0] -= eps
    finite_difference = (float(objective(plus)) - float(objective(minus))) / (2 * eps)
    assert np.isclose(float(gradient[0]), finite_difference, atol=1e-7)

    state = ansatz.state(theta)
    result = tangent_projection(ansatz, theta, state, S, target_state=target)
    assert 0.0 <= result["relative_tangent_residual"] <= 1.0 + 1e-10
    assert result["effective_rank"] > 0
    assert result["parameter_count"] == ansatz.n_parameters


def test_complex_heat_fraction_uses_linear_amplitudes():
    X = np.array([[0., 0., 0.], [2., 0., 0.]])
    masses = np.array([1., 4.])
    phi = np.array([1 + .1j, 2 - .2j]) / np.sqrt(5.05)
    hf, imag = heat_fraction(X, masses, phi, np.zeros(3), radius=1)
    expected = (phi[0]) / (phi[0] + 2 * phi[1])
    assert np.isclose(hf, expected.real) and np.isclose(imag, expected.imag)
    assert not np.isclose(hf, abs(phi[0])**2)


def test_classical_observables_and_energy_norm_identity():
    X, tri = build_mesh(0, 8, 16)
    _, m, S = build_operators(X, tri)
    _, psi0 = initial_state(X, m)
    psi = evolve(S, psi0, .1)
    hf, nr = quantities(X, m, psi0, psi)
    near = np.linalg.norm(X-X_SRC, axis=1) <= 1
    direct = np.sum(m[near] * (psi / np.sqrt(m))[near]) / np.sum(m * psi / np.sqrt(m))
    assert np.isclose(hf, direct)
    assert 0 < nr < 1
    times = np.array([0., .1])
    e0 = np.vdot(psi0, S @ psi0).real / np.vdot(psi0, psi0).real
    e1 = np.vdot(psi, S @ psi).real / np.vdot(psi, psi).real
    estimate = norm_retention_from_energies(times, np.array([e0, e1]))[-1]
    assert abs(estimate - nr) < 0.01


def test_implicit_euler_refines_toward_exact_solution():
    X, tri = build_mesh(0, 8, 16)
    _, m, S = build_operators(X, tri)
    _, psi0 = initial_state(X, m)
    exact = evolve(S, psi0, .2)
    coarse = evolve_implicit_euler(S, psi0, X, m, X_SRC, .2, .05)
    fine = evolve_implicit_euler(S, psi0, X, m, X_SRC, .2, .01)
    assert np.linalg.norm(fine["states"][-1] - exact) < np.linalg.norm(coarse["states"][-1] - exact)


def test_fourier_initial_condition_values_periodicity_and_positivity():
    theta, phi, u0 = fourier_initial_condition(8, 16)
    expected = 1.0 + .5 * np.cos(2 * theta) * np.cos(3 * phi)
    assert np.allclose(u0, expected)
    assert u0.min() >= .5 - 1e-14
    assert np.allclose(1 + .5*np.cos(2*(theta + 2*np.pi))*np.cos(3*phi), u0)
    assert np.allclose(1 + .5*np.cos(2*theta)*np.cos(3*(phi + 2*np.pi)), u0)
    _, _, custom = fourier_initial_condition(8, 16, B=2., A=.25, m=1, n=4)
    assert np.allclose(custom, 2. + .25*np.cos(theta)*np.cos(4*phi))


def test_fourier_mass_weighted_state_norm_bookkeeping_and_pennylane_prep():
    X, triangles = build_mesh(.2, 8, 16)
    _, masses, S = build_operators(X, triangles)
    _, _, u0 = fourier_initial_condition(8, 16)
    psi0 = np.sqrt(masses) * u0
    phi0, physical_norm, n_qubits = normalize_initial_amplitudes(psi0)
    assert np.allclose(psi0, np.sqrt(masses) * u0)
    assert np.isclose(physical_norm**2, np.dot(masses, u0**2))
    assert np.isclose(np.linalg.norm(phi0), 1.)
    assert n_qubits == 7 and np.isclose(np.linalg.norm(psi0), physical_norm)
    for depth in (1, 2, 3, 4):
        ansatz = HardwareEfficientAnsatz(phi0, depth, S)
        assert ansatz.n_parameters == 21 * depth
        encoded = ansatz.state(np.zeros(ansatz.n_parameters))
        assert np.allclose(encoded, phi0)


def test_fourier_classical_reference_and_surface_energy_identity():
    X, triangles = build_mesh(0., 8, 16)
    _, masses, S = build_operators(X, triangles)
    _, _, u0 = fourier_initial_condition(8, 16)
    psi0 = np.sqrt(masses) * u0
    exact0 = evolve(S, psi0, 0.0)
    exact = evolve(S, psi0, .1)
    assert np.allclose(exact0, psi0)
    assert np.linalg.norm(exact) < np.linalg.norm(psi0)
    u = exact / np.sqrt(masses)
    assert np.isclose(np.dot(masses, u*u), np.vdot(exact, exact).real)


def test_fourier_experiment_preserves_gaussian_reference_implementation():
    X, triangles = build_mesh(.2, 8, 16)
    _, masses, _ = build_operators(X, triangles)
    gaussian_u, gaussian_psi = initial_state(X, masses)
    assert np.isclose(gaussian_u[0], np.exp(-.2**2 / (2*.3**2)))
    assert np.allclose(gaussian_psi, np.sqrt(masses) * gaussian_u)
    reference_csv = __import__("pathlib").Path(__file__).resolve().parents[1] / "reference_values.csv"
    assert len(reference_csv.read_text().splitlines()) == 9
