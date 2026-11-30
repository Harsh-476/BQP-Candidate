# Gaussian reconstruction audit

This audit covers the four Gaussian configurations (β=0/0.2, meshes 8×16 and 16×32) at `s=0` and the saved first variational update at `s=0.05`. It uses the PennyLane QNode state and saved trajectories; it does not modify the solver or supplied reference files.

At `s=0`, the normalized circuit state is the normalized classical vector, and reconstruction applies the original physical norm and retention separately: `ψ_rec=||ψ₀|| R φ`, `u_rec=ψ_rec/√m`. The recorded maximum relative errors were at floating-point roundoff. The first-step CSV independently records state, energy, retention, and heat diagnostics for every configuration and depth.

The original fixed Cartesian source remains `(4,0,0)` for both geometries. For β=0.2 the vertex at `(θ,φ)=(0,0)` is `(4.2,0,0)`, so its initial Gaussian value is `exp(-0.2²/(2·0.3²))≈0.800737`; the source was not moved to the deformed surface.

Raw Gaussian-only tables retained from mixed historical records are `results/data/gaussian_reconstruction_t0_diagnostics.csv` and `results/data/gaussian_reconstruction_first_step_diagnostics.csv`.
