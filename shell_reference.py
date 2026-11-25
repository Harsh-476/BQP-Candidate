# =============================================================================
# shell_reference.py  --  classical reference solution and quantities of interest
#
# What this file does
#   evolve(S, psi0, s)      : psi(s) = exp(-s S) psi0 with scipy's expm_multiply.
#   quantities(...)         : the two numbers reported for a solution psi(s):
#       (i)  heat fraction within distance 1 of the source,
#       (ii) norm retention ||psi(s)|| / ||psi(0)||.
#   Running this file prints a table and writes reference_values.csv.
#
# Run:  python shell_reference.py
#
# How it fits
#   Uses shell_mesh.py and shell_operator.py.  check_package.py re-computes the
#   table and compares it with reference_values.csv.
# =============================================================================
import csv
import os
import numpy as np
from scipy.sparse.linalg import expm_multiply

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state

R = 3.0                      # major radius (units of r0)
X_SRC = np.array([R + 1.0, 0.0, 0.0])   # source point


def evolve(S, psi0, s):
    """Return psi(s) = exp(-s S) psi0.

    Inputs : S sparse symmetric (n, n); psi0 (n,); s dimensionless time (alpha t / r0^2).
    Output : psi(s), shape (n,).
    """
    return expm_multiply(-s * S, psi0)


def quantities(X, m, psi0, psi, radius=1.0):
    """Return (heat_fraction, norm_retention) for the state psi.

    heat_fraction  = sum_{i: |x_i - x_src| <= radius} m_i u_i / sum_i m_i u_i,
                     where u_i = psi_i / sqrt(m_i) is the value at vertex i.
                     m_i u_i is the amount of heat attributed to vertex i
                     (value times the area it represents); the distance is the
                     straight-line distance in 3-D space.
    norm_retention = ||psi|| / ||psi0|| (ordinary Euclidean vector norms).

    Inputs : X (n, 3); m (n,); psi0 (n,) initial state; psi (n,) state at time s;
             radius, in units of r0.
    """
    u = psi / np.sqrt(m)                                    # back from psi to vertex values u
    near = np.linalg.norm(X - X_SRC, axis=1) <= radius      # vertices within the given distance of the source
    heat_fraction = (m[near] * u[near]).sum() / (m * u).sum()
    norm_retention = np.linalg.norm(psi) / np.linalg.norm(psi0)
    return heat_fraction, norm_retention


def reference_table():
    """List of rows (beta, n_theta, n_phi, n_vertices, s, heat_fraction, norm_retention)."""
    rows = []
    for beta in (0.0, 0.2):
        for n_theta, n_phi in ((8, 16), (16, 32)):
            X, tri = build_mesh(beta, n_theta, n_phi)
            W, m, S = build_operators(X, tri)
            u0, psi0 = initial_state(X, m)
            for s in (0.1, 1.0):
                hf, nr = quantities(X, m, psi0, evolve(S, psi0, s))
                rows.append((beta, n_theta, n_phi, n_theta * n_phi, s, hf, nr))
    return rows


HEADER = ["beta", "n_theta", "n_phi", "n_vertices", "s", "heat_fraction", "norm_retention"]

if __name__ == "__main__":
    rows = reference_table()
    print("%5s %8s %6s %10s %5s %15s %15s" % tuple(HEADER))
    for r in rows:
        print("%5.1f %8d %6d %10d %5.1f %15.10f %15.10f" % r)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_values.csv")
    with open(path, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(HEADER)
        for r in rows:
            wr.writerow([repr(float(v)) if isinstance(v, float) else v for v in r])   # full precision
    print("wrote", path)
