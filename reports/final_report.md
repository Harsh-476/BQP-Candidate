# Variational imaginary-time heat evolution on a curved shell

## 1. Problem and discrete model

We study heat diffusion on a toroidal surface with major radius (R=3) and deformed minor radius
\[
r(\theta,\phi)=1+\beta\cos(3\phi)\cos(2\theta),\qquad \beta\in\{0,0.2\}.
\]
The embedding is (X=((R+r\cos\theta)\cos\phi,(R+r\cos\theta)\sin\phi,r\sin\theta)). The initial temperature is a chordal Gaussian of width 0.3 centered at the **fixed Cartesian point** (x_{src}=(4,0,0)), for both geometries. Consequently, for β=0.2, the mesh vertex at (0,0) is (4.2,0,0), not the source, and its initial value is (e^{-0.2^2/(2·0.3^2)}=0.8007374).

The heat equation is discretized on periodic triangular meshes using lumped vertex mass (M) and cotangent stiffness (W):
\[
M\dot u=-Wu,\quad S=M^{-1/2}WM^{-1/2},\quad \psi=M^{1/2}u,
\quad \dot\psi=-S\psi.
\]
Thus the semi-discrete reference is (\psi(s)=e^{-sS}\psi_0), evaluated with SciPy `expm_multiply`. Meshes are 8×16 (128 vertices, 7 qubits) and 16×32 (512 vertices, 9 qubits). The source, width, and geometry conventions are shared by the shipped reference and all experiments.

## 2. Numerical and variational method

The classical reference uses the sparse finite-element operator. Quantum amplitude encoding prepares (\phi_0=\psi_0/\|\psi_0\|) with PennyLane `qml.StatePrep`; the original physical norm is retained separately and restored when constructing physical temperature. Retention (R(s)=\|\psi(s)\|/\|\psi_0\|\) is reconstructed from energy through the recorded trapezoidal rule. Heat fraction is computed from the original linear sums, `Q=Σ_{d_i≤1}m_i u_i / Σ_i m_i u_i`, with `u_i=ψ_i/√m_i`; for complex circuit amplitudes, the reported fraction is the real part of this ratio. It is not computed from probabilities or absolute amplitudes.

The McLachlan real projection uses
\[
A_{ij}=\operatorname{Re}\langle D_i|D_j\rangle,\quad
C_i=\operatorname{Re}\langle D_i|S|\phi\rangle,\quad A\dot\theta=-C,
\]
with a truncated-SVD/regularized solve and explicit Euler integration. The selected Real-Amplitude Hardware-Efficient Ansatz uses three RY sublayers separated by even/odd open-chain nearest-neighbor CNOT brickwork and fixed inverse-CNOT compensation. It has 21 parameters and 33 RY/CNOT gates on 7 qubits, or 27 parameters and 43 gates on 9 qubits; reported PennyLane resource depth is 8 including StatePrep. State preparation is idealized. All simulation uses PennyLane `default.qubit`, analytic `shots=None`; no hardware or quantum-advantage claim is made.

## 3. Results

The original RY/RZ/IsingZZ depth-1 ansatz and the selected real-amplitude ansatz were both run at Δs=0.05. Table 1 reports depth-1 final errors at s=1 (normalized-state error, mass-weighted temperature error, and heat-fraction absolute error), plus integrator runtime. Refinement results below are the same real-amplitude circuit at Δs=0.025. Classical heat fraction and norm retention are shown in Table 2.

**Table 1. Original hardware-efficient versus real-amplitude ansatz at Δs=0.05, s=1.**

| β | Mesh | Ansatz | State error | Temperature error | Heat error | Runtime (s) |
|---:|:---:|:---|---:|---:|---:|---:|
| 0 | 8×16 | Original depth 1 | 0.6122 | 0.6904 | 0.0790 | 13.84 |
| 0 | 8×16 | Real-amplitude | 0.4151 | 0.5113 | 0.0812 | 24.03 |
| 0 | 16×32 | Original depth 1 | 0.8850 | 0.9513 | 0.0746 | 82.44 |
| 0 | 16×32 | Real-amplitude | 0.7057 | 0.7568 | 0.0351 | 119.47 |
| 0.2 | 8×16 | Original depth 1 | 0.5944 | 0.7711 | 0.1295 | 15.46 |
| 0.2 | 8×16 | Real-amplitude | 0.4127 | 0.4918 | 0.1024 | 26.05 |
| 0.2 | 16×32 | Original depth 1 | 0.8492 | 0.9289 | 0.1682 | 77.83 |
| 0.2 | 16×32 | Real-amplitude | 0.6435 | 0.7046 | 0.0865 | 119.45 |

The selected ansatz reduces all four state and temperature errors and three of four heat errors relative to original depth 1, with greater simulator runtime. Errors remain large; this is not a high-accuracy solution. The classical s=1 heat fractions / norm retentions are respectively 0.3290/0.2669 (β=0, 8×16), 0.2524/0.2059 (β=0, 16×32), 0.3576/0.2920 (β=0.2, 8×16), and 0.2929/0.2270 (β=0.2, 16×32).

**Table 2. Timestep refinement, Real-Amplitude ansatz.** Each cell gives Δs=0.05 → Δs=0.025; error metrics are at s=1 except heat errors shown at s=0.1/0.5/1.0. Positive or negative change is not hidden by averaging.

| β | Mesh | State error | Temperature error | Retention error | Energy error | Heat error (.1 / .5 / 1) | Max tangent residual | Runtime (s) |
|---:|:---:|---:|---:|---:|---:|:---|---:|---:|
| 0 | 8×16 | .4151→.4152 | .5113→.5102 | .1059→.1054 | .4138→.4135 | .03654→.03146 / .07299→.06969 / .08121→.08033 | .8676→.8667 | 24.0→43.5 |
| 0 | 16×32 | .7057→.6705 | .7568→.7199 | .1274→.1174 | .6641→.7411 | .04820→.03162 / **.02046→.09873** / **.03514→.08304** | .9371→.9109 | 119.5→230.6 |
| 0.2 | 8×16 | .4127→.4127 | .4918→.4921 | .1068→.1070 | .4471→.4483 | .03132→.02822 / .08933→.08764 / .10239→.10222 | .8784→.8774 | 26.0→48.3 |
| 0.2 | 16×32 | .6435→.6449 | .7046→.6985 | .1273→.1242 | .6918→.6816 | .04911→.04417 / .10470→.09167 / .08648→.08137 | .9024→.9046 | 119.4→239.2 |

Halving the step is mixed: normalized state error improves materially only for β=0, 16×32, while it worsens slightly in both coarse cases and β=0.2, 16×32. Temperature and retention errors improve on three of four cases. Energy error worsens on two. Heat error at s=0.1 improves in all four, but later heat errors worsen substantially for β=0, 16×32 (by 382.5% at s=0.5 and 136.3% at s=1, measured relative to the prior absolute error). Maximum tangent residual remains 0.867–0.911 after refinement, indicating a persistent local projection limitation. Refinement roughly doubles runtime and circuit evaluations (987→1,927 on 7 qubits; 1,239→2,419 on 9 qubits). It does not reliably cure variational error.

## 4. Interpretation and limitations

Mesh refinement increases qubits from 7 to 9 and the statevector dimension from 128 to 512; simulator cost and errors rise in several comparisons. Geometry deformation changes the classical heat fractions and does not remove the variational limitations. The oracle study and tangent diagnostics in `docs/expressibility_report.md` separate endpoint expressibility from trajectory following; a good endpoint fit alone is not a certificate that McLachlan integration follows the solution. The rejected Hamiltonian-inspired Pauli-rotation investigation is documented in `docs/ansatz2_cleanup_log.md`; its real-projection tangent directions were incompatible with the required real heat direction. The separate all-to-all oracle alternative is retained as an expressibility comparison, not a validated solver.

![Real-Amplitude tangent projection error over time](../results/figures/real_amplitude_tangent_error_vs_time.png)

*Figure 1. Local tangent projection error along the recorded Gaussian trajectories; the large residual persists across configurations.*

The principal measured limitation is the large tangent-space residual, alongside high final state/temperature errors and non-monotone response to timestep refinement. The study therefore answers the assignment’s limitation question quantitatively: this implementation does not establish a computational advantage over classical sparse evolution. PennyLane analytic statevector simulation is slower than the recorded classical solve, excludes state-preparation synthesis and hardware costs, and scales exponentially in qubit count. Results support using VQITE here as a constrained variational simulation study, not as a competitive heat solver.

## Reproducibility and result provenance

The raw baseline, real-amplitude, and Δs=0.025 time series/state histories remain in the paths indexed by `results/manifests/experiment_manifest.csv`. The full refinement table is `results/real_amplitude_dt_0.025/comparison.csv`; runtime and circuit counts are in `per_configuration.csv`. Reproduce commands and actual pinned versions are in `docs/reproducibility.md`. The report values are read from saved experiment CSVs; shipped classical values remain distinguished in `reference_values.csv`. The supplied checker and test suite are run after cleanup and their observed outputs are reported separately.
