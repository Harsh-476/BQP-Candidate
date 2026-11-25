# Heat on a torus-shaped shell: reference mesh and operator generator

This folder contains a small, self-contained Python package that builds the triangle mesh, the discrete
operator, and a classical reference solution for the heat-spreading problem on a torus-shaped shell.
It needs Python 3.9+ with `numpy` and `scipy` only.

## How to run

    python shell_reference.py     # prints the reference table, writes reference_values.csv
    python check_package.py       # short self-check, prints PASS/FAIL lines

## Files

| File | Contents |
|---|---|
| `shell_mesh.py` | `build_mesh(beta, n_theta, n_phi) -> (X, triangles)` |
| `shell_operator.py` | `build_operators(X, triangles) -> W, m, S`;  `initial_state(X, m) -> u0, psi0` |
| `shell_reference.py` | `evolve(S, psi0, s)`, `quantities(X, m, psi0, psi)`, and the table printer |
| `check_package.py` | self-check |
| `reference_values.csv` | the table printed by `shell_reference.py` |

## Definitions

* **Units.** Lengths are in units of the tube radius r0, so r0 = 1 and the major radius is R = 3. Time is the
  dimensionless s = alpha t / r0^2; the cases of interest are s = 0.1 and s = 1.
* **Surface.** X(theta, phi) = ((R + r cos theta) cos phi, (R + r cos theta) sin phi, r sin theta) with
  r = 1 + beta cos(3 phi) cos(2 theta); beta = 0 and beta = 0.2.
* **Vertices.** theta_a = 2 pi a / n_theta, phi_b = 2 pi b / n_phi, with a = 0..n_theta-1 and b = 0..n_phi-1
  (periodic in both). The vertex at (a, b) has index k = a * n_phi + b, so `X[k]` is its position.
  Each grid cell is cut into two triangles along the diagonal from (a, b) to (a+1, b+1), the same way in every cell.
* **Operator.** For an edge ij shared by two triangles, w_ij = (cot alpha_ij + cot beta_ij)/2, where alpha_ij and
  beta_ij are the angles opposite the edge in those two triangles. W_ij = -w_ij for i != j, and W_ii = sum_j w_ij.
  The lumped vertex area m_i is one third of the total area of the triangles that contain vertex i; M = diag(m).
  The semi-discrete equation is du/ds = -M^{-1} W u.
* **Symmetric form.** S = M^{-1/2} W M^{-1/2} and psi = M^{1/2} u, so that psi(s) = exp(-s S) psi(0).
* **Initial condition.** u0(x) = exp(-|x - x_src|^2 / (2 * 0.3^2)) at the vertices, with x_src = (R + 1, 0, 0).
  Here |.| is the ordinary straight-line (Euclidean, "chordal") distance in three-dimensional space between the
  vertex and the source point; it is not a distance measured along the surface.
* **Quantities of interest.**
  (i) Heat fraction within distance 1 of the source: the sum of m_i u_i over the vertices with |x_i - x_src| <= 1
  (straight-line distance, as above), divided by the sum of m_i u_i over all vertices, evaluated at time s.
  (ii) Norm retention: ||psi(s)|| / ||psi(0)||.

## What is not supplied

No solution algorithm other than the classical `expm_multiply` reference, and no quantum code or circuits.
