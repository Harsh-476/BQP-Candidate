"""Regenerate Gaussian-only t=0 PennyLane reconstruction diagnostics."""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from shell_mesh import build_mesh
from shell_operator import build_operators, initial_state
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.state_preparation import normalize_initial_amplitudes, phase_aligned_error

def main():
    rows=[]
    for beta in (0.0,0.2):
      for nt,nphi in ((8,16),(16,32)):
        xyz,tri=build_mesh(beta,nt,nphi); _,m,S=build_operators(xyz,tri)
        u,psi=initial_state(xyz,m); phi,norm,nq=normalize_initial_amplitudes(psi)
        a=HardwareEfficientAnsatz(phi,1,S,seed=20261125); q=a.state(np.zeros(a.n_parameters))
        target=np.pad(phi,(0,q.size-phi.size)); rec=norm*q[:len(m)]; urec=rec/np.sqrt(m)
        rows.append({"beta":beta,"n_theta":nt,"n_phi":nphi,"vertices":len(m),"qubits":nq,"initial_physical_norm":norm,"circuit_state_norm":np.linalg.norm(q),"state_phase_aligned_error":phase_aligned_error(target,q),"psi_relative_reconstruction_error":np.linalg.norm(rec-psi)/np.linalg.norm(psi),"temperature_relative_reconstruction_error":np.linalg.norm(urec-u)/np.linalg.norm(u),"mass_weighted_relative_error":np.sqrt(np.sum(m*np.abs(urec-u)**2))/np.linalg.norm(psi)})
    out=ROOT/"results/data/gaussian_reconstruction_t0_diagnostics.csv"
    with out.open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} Gaussian reconstruction cases to {out.relative_to(ROOT)}")
if __name__=="__main__": main()
