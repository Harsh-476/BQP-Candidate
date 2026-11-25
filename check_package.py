# =============================================================================
# check_package.py  --  quick self-check of the package (runs in a few seconds)
#
# Run:  python check_package.py
#
# Prints one PASS/FAIL line per check:
#   1. S is symmetric.
#   2. Rows of W sum to zero (W @ ones == 0), and S @ sqrt(m) == 0.
#   3. Total mesh area (sum of m) against the analytic torus area 4 pi^2 R r0 (beta = 0).
#   4. Re-computing the reference table reproduces reference_values.csv to 1e-10.
# Uses only the other files in this folder.
# =============================================================================
import csv
import os
import sys
import numpy as np

from shell_mesh import build_mesh
from shell_operator import build_operators
import shell_reference

ok_all = True


def report(name, ok, detail):
    """Print one result line and remember whether everything passed so far."""
    global ok_all
    ok_all = ok_all and ok
    print("%s  %s  (%s)" % ("PASS" if ok else "FAIL", name, detail))


# --- checks 1 and 2: matrix identities on the 16 x 32 mesh, both values of beta ---------------
for beta in (0.0, 0.2):
    X, tri = build_mesh(beta, 16, 32)
    W, m, S = build_operators(X, tri)
    asym = abs(S - S.T).max() / abs(S).max()                          # relative size of S - S^T
    report("S symmetric, beta=%.1f" % beta, asym < 1e-12, "max|S-S^T|/max|S| = %.2e" % asym)
    rs = np.abs(W @ np.ones(len(X))).max() / abs(W).max()             # W applied to the constant vector
    report("W @ ones == 0, beta=%.1f" % beta, rs < 1e-12, "max|W 1|/max|W| = %.2e" % rs)
    ns = np.linalg.norm(S @ np.sqrt(m)) / np.linalg.norm(np.sqrt(m))  # S applied to sqrt(m)
    report("S @ sqrt(m) == 0, beta=%.1f" % beta, ns < 1e-12, "|S sqrt(m)|/|sqrt(m)| = %.2e" % ns)

# --- check 3: total area against the analytic value 4 pi^2 R r0 (beta = 0) ---------------------
exact = 4.0 * np.pi ** 2 * 3.0 * 1.0
errs = {}
for n_theta, n_phi in ((16, 32), (32, 64)):
    X, tri = build_mesh(0.0, n_theta, n_phi)
    W, m, S = build_operators(X, tri)
    errs[(n_theta, n_phi)] = m.sum() / exact - 1.0                    # sum of lumped areas = total mesh area
report("total area vs 4 pi^2 R r0, beta=0, 16x32", abs(errs[(16, 32)]) < 0.02, "relative difference %.3e" % errs[(16, 32)])
report("total area vs 4 pi^2 R r0, beta=0, 32x64", abs(errs[(32, 64)]) < 0.005, "relative difference %.3e" % errs[(32, 64)])

# --- check 4: reference table against the shipped reference_values.csv ------------------------
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "reference_values.csv")) as f:
    shipped = [[float(v) for v in row] for row in list(csv.reader(f))[1:]]
fresh = shell_reference.reference_table()
worst = max(abs(a - b) for r1, r2 in zip(fresh, shipped) for a, b in zip(r1, r2))
report("reference table reproduces reference_values.csv (%d rows)" % len(shipped), len(fresh) == len(shipped) and worst < 1e-10, "max abs difference %.2e" % worst)

print("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
