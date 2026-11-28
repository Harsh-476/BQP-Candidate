from __future__ import annotations

import numpy as np
import pytest

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.fourier_initial import fourier_initial_condition
from bqp.observables import norm_retention_from_energies
from bqp.state_preparation import normalize_initial_amplitudes


@pytest.mark.parametrize("kind", ("gaussian", "fourier"))
@pytest.mark.parametrize("beta", (0.0, 0.2))
@pytest.mark.parametrize("mesh", ((8, 16), (16, 32)))
def test_physical_initial_state_reconstruction_at_t0(kind, beta, mesh):
    nt, nphi = mesh
    xyz, triangles = build_mesh(beta, nt, nphi)
    _, masses, operator = build_operators(xyz, triangles)
    if kind == "gaussian":
        u0, psi0 = initial_state(xyz, masses)
    else:
        _, _, u0 = fourier_initial_condition(nt, nphi)
        psi0 = np.sqrt(masses) * u0

    phi0, r0, n_qubits = normalize_initial_amplitudes(psi0)
    ansatz = HardwareEfficientAnsatz(phi0, depth=1, operator=operator, seed=20261125)
    qstate = ansatz.state(np.zeros(ansatz.n_parameters))
    expected_state = np.pad(phi0, (0, qstate.size - len(phi0)))
    retention = norm_retention_from_energies(
        np.array([0.0, 0.05]),
        np.array([np.vdot(phi0, operator @ phi0).real] * 2),
    )

    psi_rec = r0 * retention[0] * qstate[:len(masses)]
    u_rec = psi_rec / np.sqrt(masses)
    psi_error = psi_rec - psi0
    u_error = u_rec - u0

    assert n_qubits == int(np.ceil(np.log2(len(masses))))
    assert np.linalg.norm(qstate) == pytest.approx(1.0, abs=2e-14)
    assert retention[0] == 1.0
    assert np.allclose(qstate, expected_state, rtol=0, atol=2e-14)
    assert np.linalg.norm(psi_error) / np.linalg.norm(psi0) < 2e-14
    assert np.linalg.norm(u_error) / np.linalg.norm(u0) < 2e-14
    assert np.sqrt(np.sum(masses * np.abs(u_error) ** 2)) / np.linalg.norm(psi0) < 2e-14
    assert np.max(np.abs(psi_error)) < 2e-14
    assert np.max(np.abs(np.imag(u_rec))) < 2e-14
    assert np.sum(masses * np.abs(u_rec) ** 2) == pytest.approx(
        np.vdot(psi0, psi0).real, rel=2e-14, abs=2e-14)


def test_stateprep_zero_padding_preserves_mesh_vertex_order():
    initial = np.array([.7, .2, -.1, .4, .3], dtype=float)
    initial /= np.linalg.norm(initial)
    ansatz = HardwareEfficientAnsatz(initial, depth=1, operator=np.eye(5))
    state = ansatz.state(np.zeros(ansatz.n_parameters))
    assert state.shape == (8,)
    assert np.allclose(state[:5], initial, rtol=0, atol=2e-14)
    assert np.allclose(state[5:], 0.0, rtol=0, atol=2e-14)


def test_norm_retention_starts_at_one_and_uses_first_trapezoid_interval():
    dt = 0.05
    e0, e1 = 0.8, 1.1
    retention = norm_retention_from_energies(
        np.array([0.0, dt]), np.array([e0, e1]))
    expected = np.exp(-0.5 * dt * (e0 + e1))
    assert retention[0] == 1.0
    assert retention[1] == pytest.approx(expected, rel=1e-15)
