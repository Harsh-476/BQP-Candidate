"""Read-only validation of the supplied classical reference package."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from shell_reference import X_SRC, evolve, quantities, reference_table


def main() -> None:
    with (ROOT / "reference_values.csv").open(newline="") as f:
        shipped = [[float(x) for x in row] for row in list(csv.reader(f))[1:]]
    fresh = reference_table()
    delta = np.asarray(fresh, dtype=float) - np.asarray(shipped, dtype=float)
    print("CSV reproduction (fresh - shipped):")
    print("row beta mesh s max_abs_column_delta")
    for i, (computed, reference) in enumerate(zip(fresh, shipped)):
        print(i + 1, computed[0], f"{computed[1]}x{computed[2]}", computed[4],
              f"{np.max(np.abs(delta[i])):.3e}")
        for col, label in ((5, "heat_fraction"), (6, "norm_retention")):
            abs_err = abs(computed[col] - reference[col])
            rel_err = abs_err / abs(reference[col]) if reference[col] else float("nan")
            print(f"  {label}: computed={computed[col]:.17g} shipped={reference[col]:.17g} "
                  f"abs={abs_err:.3e} rel={rel_err:.3e}")

    print("\nStructural and physical checks:")
    for beta in (0.0, 0.2):
        for nt, np_ in ((8, 16), (16, 32)):
            X, tri = build_mesh(beta, nt, np_)
            W, m, S = build_operators(X, tri)
            sym = (S - S.T).tocsr()
            sym_rel = np.max(np.abs(sym.data)) / np.max(np.abs(S.data)) if sym.nnz else 0.0
            null_rel = np.linalg.norm(S @ np.sqrt(m)) / np.linalg.norm(np.sqrt(m))
            eig = eigsh(S, k=4, which="SA", return_eigenvectors=False, tol=1e-10)
            area_rel = None
            if beta == 0:
                exact = 4 * np.pi**2 * 3.0
                area_rel = m.sum() / exact - 1
            u0, psi0 = initial_state(X, m)
            source_vertex = 0
            source_value = float(u0[source_vertex])
            expected = np.exp(-((X[source_vertex] - X_SRC) @ (X[source_vertex] - X_SRC)) / (2 * .3**2))
            # Independently evaluate the linear weighted heat fraction from psi.
            psi = evolve(S, psi0, .1)
            hf, nr = quantities(X, m, psi0, psi)
            near = np.linalg.norm(X - X_SRC, axis=1) <= 1.0
            direct_hf = np.sum(np.sqrt(m[near]) * psi[near]) / np.sum(np.sqrt(m) * psi)
            direct_nr = np.linalg.norm(psi) / np.linalg.norm(psi0)
            print(f"beta={beta:.1f} mesh={nt}x{np_}: symmetry_rel={sym_rel:.3e}; "
                  f"Ssqrt(m)_rel={null_rel:.3e}; eig4_min={eig.min():.6e}; "
                  f"eig4={np.array2string(eig, precision=4)}; area_rel="
                  f"{area_rel if area_rel is not None else 'n/a'}")
            print(f"  initial: ||psi0||={np.linalg.norm(psi0):.12g}; u0[0]={source_value:.12g}; "
                  f"fixed-source Gaussian discrepancy={abs(source_value-expected):.3e}")
            print(f"  quantities at s=.1: heat={hf:.15g} direct_linear={direct_hf:.15g}; "
                  f"norm_retention={nr:.15g} direct={direct_nr:.15g}")

    # Explicit source-convention check: the deformed (0,0) vertex is displaced.
    Xd, _ = build_mesh(.2, 8, 16)
    d = np.linalg.norm(Xd[0] - X_SRC)
    print(f"\nbeta=.2 fixed-source check: X[0]={Xd[0]}, source={X_SRC}, "
          f"chordal_distance={d:.12g}, Gaussian={np.exp(-d*d/(2*.3**2)):.12g}")


if __name__ == "__main__":
    main()
