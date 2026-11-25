# =============================================================================
# shell_mesh.py  --  triangle mesh of the torus-shaped shell
#
# What this file does
#   Builds the vertex coordinates and the triangle list of the surface
#
#       X(theta, phi) = ((R + r cos theta) cos phi,
#                        (R + r cos theta) sin phi,
#                        r sin theta),          r = r0 * (1 + beta cos(3 phi) cos(2 theta))
#
#   on a regular grid of angles, with each grid cell (a "quad") cut into two
#   triangles.
#
# Units
#   Lengths are measured in the tube radius r0, so by default r0 = 1 and the
#   major radius is R = 3.  beta = 0 gives an ordinary torus.
#
# Vertex numbering convention (used by every file in this package)
#   Vertices sit at theta_a = 2*pi*a/n_theta and phi_b = 2*pi*b/n_phi with
#   a = 0..n_theta-1 and b = 0..n_phi-1 (both directions are periodic).
#   The vertex at grid position (a, b) has index   k = a * n_phi + b .
#   So X[k] is the 3-D position of the vertex (a, b).
#
# How it fits
#   shell_operator.py takes the (X, triangles) pair produced here.
# =============================================================================
import numpy as np


def build_mesh(beta, n_theta, n_phi, R=3.0, r0=1.0):
    """Return (X, triangles) for the shell.

    Inputs
      beta    : float, amplitude of the surface perturbation (0 or 0.2 in the problem).
      n_theta : int, number of vertices around the tube (theta direction).
      n_phi   : int, number of vertices around the ring (phi direction).
      R, r0   : float, major radius and tube radius, in the same length unit
                (defaults R = 3, r0 = 1, i.e. lengths in units of r0).
    Output
      X         : float array, shape (n_theta*n_phi, 3), vertex positions, row k = a*n_phi + b.
      triangles : int array, shape (2*n_theta*n_phi, 3), vertex indices of each triangle.
    """
    # Integer grid positions: A[a, b] = a and B[a, b] = b.
    A, B = np.meshgrid(np.arange(n_theta), np.arange(n_phi), indexing="ij")
    theta = 2.0 * np.pi * A / n_theta          # angle around the tube
    phi = 2.0 * np.pi * B / n_phi              # angle around the ring

    # Local tube radius, then the distance of the vertex from the z axis.
    r = r0 * (1.0 + beta * np.cos(3.0 * phi) * np.cos(2.0 * theta))
    rho = R + r * np.cos(theta)
    X = np.stack([rho * np.cos(phi), rho * np.sin(phi), r * np.sin(theta)], axis=-1)
    X = X.reshape(-1, 3)                       # flatten (a, b) -> k = a * n_phi + b

    # Index of the vertex at grid position (a, b); "% n" makes both directions periodic.
    def vid(a, b):
        return (a % n_theta) * n_phi + (b % n_phi)

    # The four corners of the quad whose lower-left grid position is (a, b):
    #   v01 --- v11
    #    |       |        (theta increases downwards in this sketch,
    #   v00 --- v10        phi increases to the right)
    v00 = vid(A, B).ravel()
    v10 = vid(A + 1, B).ravel()
    v11 = vid(A + 1, B + 1).ravel()
    v01 = vid(A, B + 1).ravel()

    # Every quad is cut along the diagonal v00 -- v11 into the same two
    # triangles, in every quad.
    first = np.stack([v00, v10, v11], axis=1)
    second = np.stack([v00, v11, v01], axis=1)
    triangles = np.concatenate([first, second])
    return X, triangles
