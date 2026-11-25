from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import eigsh

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import X_SRC, evolve, quantities
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.alternatives import evolve_implicit_euler
from bqp.mclachlan import metric_and_force, solve_metric
from bqp.integrator import evolve_vqite
from bqp.observables import heat_fraction, norm_retention_from_energies
from bqp.state_preparation import amplitude_encode, phase_aligned_error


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
    phi, scale, nq = amplitude_encode(v)
    assert nq == 2 and phi.shape == (4,)
    assert np.isclose(scale, np.linalg.norm(v))
    assert np.allclose(phi[:3], v / scale) and phi[3] == 0
    assert np.isclose(np.linalg.norm(phi), 1)
    assert phase_aligned_error(phi, phi * np.exp(0.42j)) < 1e-12


def test_ansatz_zero_parameters_preserve_state_and_derivatives():
    initial, _, _ = amplitude_encode(np.array([1.0, .4, .2, .1]))
    ansatz = HardwareEfficientAnsatz(initial, depth=2)
    theta = np.zeros(ansatz.n_parameters)
    state = ansatz.state(theta)
    assert np.allclose(state, initial)
    derivatives = ansatz.derivatives(theta)
    eps = 1e-6
    for i in (0, 1, ansatz.n_parameters - 1):
        plus, minus = theta.copy(), theta.copy()
        plus[i] += eps
        minus[i] -= eps
        finite_difference = (ansatz.state(plus) - ansatz.state(minus)) / (2 * eps)
        assert np.allclose(derivatives[i], finite_difference, atol=1e-8)


def test_mclachlan_force_sign_and_solver_diagnostics():
    initial, _, _ = amplitude_encode(np.array([1.0, .3, .2, .1]))
    ansatz = HardwareEfficientAnsatz(initial, 1)
    theta = np.linspace(.02, .13, ansatz.n_parameters)
    state, deriv = ansatz.state(theta), ansatz.derivatives(theta)
    operator = np.diag([0.0, .3, .7, 1.1])
    A, C, energy = metric_and_force(state, deriv, operator)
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
    phi0, _, _ = amplitude_encode(np.array([.8, .6]))
    ansatz = HardwareEfficientAnsatz(phi0, 1)
    S = np.diag([0., 1.])
    result = evolve_vqite(ansatz, S, np.zeros(ansatz.n_parameters),
                          np.array([[0., 0., 0.], [2., 0., 0.]]),
                          np.ones(2), np.zeros(3), .2, .001)
    exact = np.exp(-.2 * np.diag(S)) * phi0
    exact /= np.linalg.norm(exact)
    assert phase_aligned_error(exact, result["states"][-1]) < 2e-3
    exact_norm = np.linalg.norm(np.exp(-.2 * np.diag(S)) * phi0)
    assert abs(result["norm_retention"][-1] - exact_norm) < 1e-4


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
