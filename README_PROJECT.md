# BQP curved-shell VQITE project

This project retains the supplied reference package unchanged and adds a PennyLane VQITE study on `default.qubit`, an implicit-Euler comparison, automated tests, and reproducible plots. NumPy/SciPy handle the classical geometry, sparse operators, reference solution, and data analysis; PennyLane handles state preparation, gates, QNodes, state derivatives, Hamiltonian expectations, and expectation gradients.

See `docs/reproducibility.md` for environment setup and commands, `docs/methodology.md` for method details, and `docs/technical_report.md` for measured results. The original supplied `README.md` remains unchanged.
