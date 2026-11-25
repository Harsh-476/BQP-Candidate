# BQP curved-shell VQITE project

This project retains the supplied reference package unchanged and adds a PennyLane VQITE study on `default.qubit`, an implicit-Euler comparison, automated tests, and reproducible plots. NumPy/SciPy handle the classical geometry, sparse operators, reference solution, and data analysis; PennyLane handles state preparation, gates, QNodes, state derivatives, Hamiltonian expectations, and expectation gradients.

See `docs/reproducibility.md` for environment setup and commands, `docs/methodology.md` for method details, `docs/technical_report.md` for the primary study, and `docs/expressibility_report.md` for oracle ansatz fits, tangent-space diagnostics, and the separation of endpoint representation from VQITE trajectory error. The original supplied `README.md` remains unchanged.
