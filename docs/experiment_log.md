# Experiment log

| Investigation | Outcome | Records |
|---|---|---|
| Supplied classical reference | Sparse finite-element reference for both geometries/meshes; fixed source `(4,0,0)`; `expm_multiply`. | `reference_values.csv`, `results/data/classical_validation.txt` |
| Hardware-efficient Gaussian VQITE | PennyLane depths 1 and 2; deeper is not uniformly more accurate and some long-time runs fail badly. | `results/data/experiment_summary.csv`, trajectory NPZs, `docs/technical_report.md` |
| Oracle expressibility and tangent projection | Exact-target optimization distinguishes best-found endpoint representation from trajectory following; optimizer convergence varies. | `results/data/oracle_*.csv`, `results/data/tangent_space_diagnostics.csv`, `docs/expressibility_report.md` |
| Hamiltonian-inspired Pauli-rotation Ansatz 2 | Rejected: recorded initial tangent directions conflict with the real-valued heat direction under the selected real McLachlan projection. Its removal is recorded separately; it is not a successful solver. | `docs/ansatz2_cleanup_log.md` |
| Real-Amplitude hardware-efficient VQITE | Selected Gaussian ansatz uses PennyLane StatePrep, native RY/CNOT operations, and zero-angle identity compensation. Errors and local tangent residuals remain substantial. | `src/bqp/real_amplitude_ansatz.py`, `results/data/real_amplitude_*.csv`, `docs/real_amplitude_ansatz_report.md` |
| Timestep refinement | Comparison Δs=0.05 vs 0.025 is mixed; state and physical-observable regressions remain, including large later heat errors on β=0, 16×32. | `results/real_amplitude_dt_0.025/`, `docs/real_amplitude_timestep_refinement_report.md` |

No hardware execution or quantum-advantage claim is made. The configuration-level index is `results/manifests/experiment_manifest.csv`.
