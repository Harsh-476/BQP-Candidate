"""Fourier-series initial field for the alternate shell experiment."""
from __future__ import annotations

import numpy as np


def fourier_initial_condition(n_theta: int, n_phi: int, B: float = 1.0,
                              A: float = 0.5, m: int = 2,
                              n: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``B + A cos(m theta) cos(n phi)`` on the project mesh.

    Returns ``(theta, phi, u0)`` as flattened arrays in the existing
    ``k = a*n_phi+b`` vertex order.  The default field is strictly positive.
    """
    if n_theta < 1 or n_phi < 1:
        raise ValueError("mesh dimensions must be positive")
    theta_grid, phi_grid = np.meshgrid(
        2 * np.pi * np.arange(n_theta) / n_theta,
        2 * np.pi * np.arange(n_phi) / n_phi,
        indexing="ij",
    )
    theta = theta_grid.ravel()
    phi = phi_grid.ravel()
    u0 = B + A * np.cos(m * theta) * np.cos(n * phi)
    return theta, phi, u0
