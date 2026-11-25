# =============================================================================
# shell_operator.py  --  cotangent Laplacian, lumped mass, initial state
#
# What this file does
#   From a triangle mesh (X, triangles) it builds
#     W : sparse matrix of "cotangent weights" (the stiffness matrix),
#     m : vector of lumped vertex areas,
#     S = M^{-1/2} W M^{-1/2}  with M = diag(m)  (sparse, symmetric).
#   It also builds the initial heat distribution u0 and psi0 = M^{1/2} u0.
#
# Definitions
#   For an edge (i, j) shared by two triangles, let alpha_ij and beta_ij be the
#   angles opposite that edge in those two triangles.  Then
#         w_ij = (cot(alpha_ij) + cot(beta_ij)) / 2 .
#   W_ij = -w_ij for i != j (edges only; zero otherwise), and W_ii = sum_j w_ij.
#   m_i = one third of the total area of the triangles that contain vertex i.
#   The semi-discrete heat equation is  du/ds = -M^{-1} W u,  s = alpha*t/r0^2.
#   Substituting psi = M^{1/2} u gives  dpsi/ds = -S psi, so psi(s) = exp(-s S) psi(0).
#   (S is the symmetric form of M^{-1} W: same eigenvalues, symmetric matrix.)
#
# How it fits
#   shell_mesh.py produces the inputs; shell_reference.py evolves psi0 with S.
# =============================================================================
import numpy as np
import scipy.sparse as sp


def build_operators(X, triangles):
    """Return (W, m, S).

    Inputs
      X         : (n, 3) vertex positions (units of r0).
      triangles : (nT, 3) vertex indices per triangle.
    Outputs
      W : (n, n) scipy.sparse.csr_matrix, W_ij = -w_ij (i != j), W_ii = sum_j w_ij.
      m : (n,) numpy array, lumped vertex areas (units of r0^2).
      S : (n, n) scipy.sparse.csr_matrix, S = diag(m^-1/2) W diag(m^-1/2).
    """
    n = len(X)
    P = X[triangles]                                    # (nT, 3, 3): P[t, k] = position of corner k of triangle t
    # |cross product| of two edges = 2 * triangle area (same for every corner).
    cross = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    area = 0.5 * cross                                  # (nT,) triangle areas

    rows, cols, vals = [], [], []
    for k in range(3):                                  # loop over the three corners of every triangle
        i, j = (k + 1) % 3, (k + 2) % 3                 # edge (i, j) is the edge opposite corner k
        e1 = P[:, i] - P[:, k]                          # the two edges leaving corner k
        e2 = P[:, j] - P[:, k]
        # cot(angle) = cos/sin = (e1 . e2) / |e1 x e2|; no angle or square root is needed.
        cot = (e1 * e2).sum(axis=1) / cross
        half = 0.5 * cot                                # this triangle's share of w_ij
        vi, vj = triangles[:, i], triangles[:, j]
        rows += [vi, vj]; cols += [vj, vi]; vals += [half, half]   # fill (i,j) and (j,i)

    # Entries that land on the same (i, j) are added together by the sparse
    # constructor: an edge shared by two triangles receives (cot alpha + cot beta)/2.
    w = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    W = (sp.diags(np.asarray(w.sum(axis=1)).ravel()) - w).tocsr()   # diagonal = row sums of w, off-diagonal = -w

    # Lumped mass: each triangle gives one third of its area to each of its three corners.
    m = np.zeros(n)
    for k in range(3):
        m += np.bincount(triangles[:, k], weights=area / 3.0, minlength=n)

    # Symmetric form S = M^{-1/2} W M^{-1/2}; psi = M^{1/2} u turns the equation
    # du/ds = -M^{-1} W u into dpsi/ds = -S psi with a symmetric S.
    d = sp.diags(1.0 / np.sqrt(m))
    S = (d @ W @ d).tocsr()
    return W, m, S


def initial_state(X, m, R=3.0, sigma=0.3):
    """Return (u0, psi0): the initial heat distribution at the vertices.

    u0_i = exp(-|x_i - x_src|^2 / (2 sigma^2)) with x_src = (R + 1, 0, 0) and
    |.| the ordinary straight-line (Euclidean, chordal) distance in 3-D space
    between the vertex and the source point -- not a distance measured along the surface.

    Inputs : X (n, 3) vertex positions; m (n,) lumped areas; R major radius;
             sigma width of the Gaussian (units of r0).
    Outputs: u0 (n,) values at vertices (peak value 1 at the source);
             psi0 = sqrt(m) * u0, shape (n,).
    """
    x_src = np.array([R + 1.0, 0.0, 0.0])
    d2 = ((X - x_src) ** 2).sum(axis=1)                 # squared straight-line distance to the source
    u0 = np.exp(-d2 / (2.0 * sigma ** 2))
    return u0, np.sqrt(m) * u0
