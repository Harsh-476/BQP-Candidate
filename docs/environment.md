# Environment record

- Python: 3.12.16 at `/home/aerocode476/Workspace/Projects/BQP-Candidate/.venv/bin/python`.
- Direct dependencies: NumPy 2.3.3, SciPy 1.16.2, PennyLane 0.45.1, Matplotlib 3.10.7, pytest 8.4.2, ReportLab 4.4.4, gast 0.7.0.
- Quantum simulator: PennyLane `default.qubit`, analytic shots (`shots=None`); no Qiskit, PennyLane-Lightning device, or hardware backend is used by the project circuits. (PennyLane-Lightning is present only as an installed transitive package.) PennyLane Autograd backpropagation computes state derivatives; production sparse-Hamiltonian expectation gradients use PennyLane parameter-shift. A small-system Pauli-Hamiltonian backpropagation path is independently tested.
- Full resolved package set: `requirements-lock.txt` (captured with `.venv/bin/python -m pip freeze`).
- Terminal interpreter before setup: `/usr/bin/python`, Python 3.14.10.
- Workspace interpreter setting: `.vscode/settings.json` points to `${workspaceFolder}/.venv/bin/python`. A live VS Code process was not available to query during setup; the workspace setting will select this environment when opened.
- Setup: `/home/aerocode476/.local/bin/python3.12 -m venv .venv`; `.venv/bin/python -m pip install -r requirements.txt`.
- Validation command: `.venv/bin/python check_package.py`.
