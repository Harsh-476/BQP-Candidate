"""Diagnose and conditionally evolve the real-amplitude Gaussian ansatz.

The one-block initial tangent/metric gate is evaluated for all supplied
Gaussian geometries first. Full trajectories are only run when the new
matched-budget ansatz improves on Ansatz 1 in every geometry and passes the
metric validity checks.
"""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np
import pennylane as qml
from scipy.sparse.linalg import expm_multiply

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from shell_mesh import build_mesh
from shell_operator import build_operators,initial_state
from shell_reference import X_SRC,quantities
from bqp.ansatz import HardwareEfficientAnsatz
from bqp.real_amplitude_ansatz import RealAmplitudeHardwareEfficientAnsatz
from bqp.mclachlan import metric_and_force,solve_metric
from bqp.observables import heat_fraction,norm_retention_from_energies
from bqp.state_preparation import normalize_initial_amplitudes,phase_aligned_error
from bqp.integrator import evolve_vqite

DATA=ROOT/"results"/"data";FIG=ROOT/"results"/"figures";DOC=ROOT/"docs"
BETAS=(0.,.2);MESHES=((8,16),(16,32));DT=.05;TEND=1.0;RCOND=1e-10

def write_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(rows)

def horizontal(state,derivatives):
    overlap=derivatives.conj()@state
    return derivatives-overlap.conj()[:,None]*state[None,:]

def finite_difference_rows(ansatz, beta, nt, nphi, indices):
    theta=np.zeros(ansatz.n_parameters);analytic=ansatz.derivatives(theta);rows=[]
    for idx in sorted(set(indices)):
      for step in (1e-4,1e-5,1e-6):
        plus=theta.copy();minus=theta.copy();plus[idx]+=step;minus[idx]-=step
        numeric=(ansatz.state(plus)-ansatz.state(minus))/(2*step);delta=numeric-analytic[idx]
        rows.append({'beta':beta,'n_theta':nt,'n_phi':nphi,'parameter_index':idx,
          'finite_difference_step':step,'absolute_error':float(np.linalg.norm(delta)),
          'relative_error':float(np.linalg.norm(delta)/(np.linalg.norm(analytic[idx]) or 1.0))})
    return rows

def initial_diagnostic(beta,nt,nphi):
    xyz,tri=build_mesh(beta,nt,nphi);W,m,S=build_operators(xyz,tri);u0,psi0=initial_state(xyz,m)
    phi0,initial_norm,nq=normalize_initial_amplitudes(psi0)
    ans=RealAmplitudeHardwareEfficientAnsatz(phi0,1,S,seed=7);theta=np.zeros(ans.n_parameters)
    tracker=qml.Tracker(ans.device);tic=time.perf_counter()
    with tracker:
      state=ans.state(theta);derivatives=ans.derivatives(theta);energy_pl=ans.energy(theta);grad_pl=ans.energy_gradient(theta)
    runtime=time.perf_counter()-tic
    exact_energy=float(np.real(np.vdot(phi0,S@phi0)));target=-(S@phi0-exact_energy*phi0)
    D=horizontal(state,derivatives)
    A_ind=np.real(D.conj()@D.T);A_ind=(A_ind+A_ind.T)/2
    C_ind=np.real(D.conj()@(S@state))
    A_prod,C_prod,_=metric_and_force(state,derivatives,energy_pl,grad_pl)
    velocity,solver=solve_metric(A_prod,C_prod,'truncated_svd',RCOND,1e-8);vprod=velocity@D
    # Independent real least-squares reference (complex vectors represented as
    # real/imag blocks, consistent with the real McLachlan inner product).
    design=np.vstack((D.real.T,D.imag.T));rhs=np.r_[target.real,target.imag]
    vtheta,*_=np.linalg.lstsq(design,rhs,rcond=RCOND);vind=vtheta@D
    norm_target=float(np.linalg.norm(target));norm_v=float(np.linalg.norm(vprod))
    err=float(np.linalg.norm(target-vprod)/norm_target)
    sv=np.linalg.svd(A_ind,compute_uv=False);eig=np.linalg.eigvalsh(A_ind);keep=sv>RCOND*sv[0]
    force_norm=float(np.linalg.norm(C_prod));lin_abs=float(np.linalg.norm(A_prod@velocity+C_prod))
    rawcond=float(sv[0]/sv[-1]) if sv[-1]>0 else float('inf')
    effcond=float(sv[0]/sv[keep][-1]) if np.any(keep) else float('inf')
    tangent_cos=float(np.real(np.vdot(target,vprod))/(norm_target*norm_v)) if norm_v>1e-12*norm_target else float('nan')
    row={'ansatz':'real_amplitude_hardware_efficient','beta':beta,'n_theta':nt,'n_phi':nphi,
      'qubits':nq,'depth':1,'parameters':ans.n_parameters,'gate_count':ans.gate_count,
      'logical_circuit_depth':ans.logical_ansatz_depth,'device':'default.qubit','shots':0,
      'stateprep':'qml.StatePrep; normalized Gaussian; idealized synthesis cost',
      'initial_norm':initial_norm,'initial_state_norm':float(np.linalg.norm(state)),
      'zero_parameter_state_error':float(np.linalg.norm(state-phi0)),
      'max_abs_initial_imaginary':float(np.max(np.abs(state.imag))),
      'stateprep_amplitude_error':float(np.linalg.norm(phi0-psi0/initial_norm)),
      'parameters_initialized_zero':True,'even_bonds':json.dumps(ans.even_bonds),
      'odd_bonds':json.dumps(ans.odd_bonds),'wraparound_bond_used':False,
      'inverse_compensation_cnot_count':2*(nq-1),
      'energy_exact':exact_energy,'energy_qnode_error':abs(float(energy_pl)-exact_energy),
      'max_gauge_overlap':float(np.max(np.abs(D.conj()@state))),
      'metric_symmetry_max_error':float(np.max(np.abs(A_ind-A_ind.T))),
      'metric_min_eigenvalue':float(eig[0]),'metric_psd_tolerance':1e-10,
      'metric_raw_condition':rawcond,'metric_effective_condition':effcond,
      'metric_rank':int(np.count_nonzero(keep)),'singular_values':json.dumps(sv.tolist()),
      'metric_production_vs_independent_max_abs':float(np.max(np.abs(A_prod-A_ind))),
      'force_norm':force_norm,'force_production_vs_independent_max_abs':float(np.max(np.abs(C_prod-C_ind))),
      'force_independent_norm':float(np.linalg.norm(C_ind)),
      'linear_system_absolute_residual':lin_abs,
      'linear_system_relative_residual':lin_abs/force_norm if force_norm>1e-12 else float('nan'),
      'parameter_velocity_norm':float(np.linalg.norm(velocity)),
      'target_direction_norm':norm_target,'projected_direction_norm':norm_v,
      'tangent_projection_error':err,'independent_lstsq_projection_error':float(np.linalg.norm(target-vind)/norm_target),
      'projection_angle_rad':float(np.arccos(np.clip(tangent_cos,-1,1))) if np.isfinite(tangent_cos) else float('nan'),
      'projection_fidelity':float(tangent_cos**2) if np.isfinite(tangent_cos) else float('nan'),
      'device_evaluations_initial':int(tracker.totals.get('executions',0)),
      'initial_diagnostic_runtime_seconds':runtime}
    cutoff=[]
    for rcond in (1e-8,1e-10,1e-12):
      v,info=solve_metric(A_prod,C_prod,'truncated_svd',rcond,1e-8);vt=v@D
      cutoff.append({'beta':beta,'n_theta':nt,'n_phi':nphi,'rcond':rcond,'rank':info['rank'],
        'projection_error':float(np.linalg.norm(target-vt)/norm_target),
        'velocity_norm':float(np.linalg.norm(v)),'linear_residual_abs':float(np.linalg.norm(A_prod@v+C_prod))})
    fi=finite_difference_rows(ans,beta,nt,nphi,[0,ans.n_parameters//2,ans.n_parameters-1])
    resources=ans.circuit_resources(theta)
    row.update({'pennylane_resource_depth_including_stateprep':resources['pennylane_resource_depth_including_stateprep'],
      'pennylane_total_gates_including_stateprep':resources['pennylane_total_gates_including_stateprep'],
      'pennylane_gate_counts':json.dumps(resources['pennylane_gate_counts'])})
    baseline_rows=list(csv.DictReader((DATA/'gaussian_ansatz_initial_summary.csv').open()))
    baseline=next(x for x in baseline_rows if x['ansatz']=='ansatz1_hardware_efficient' and float(x['beta'])==beta and int(x['n_theta'])==nt and int(x['n_phi'])==nphi and int(x['depth'])==1)
    row['ansatz1_depth1_matched_parameter_count']=int(baseline['parameters'])
    row['ansatz1_initial_tangent_projection_error']=float(baseline['initial_tangent_error'])
    row['projection_error_improvement_vs_ansatz1']=float(baseline['initial_tangent_error'])-err
    row['improves_vs_ansatz1']=bool(err<float(baseline['initial_tangent_error'])-1e-10)
    metric_ok=(eig[0]>=-1e-10 and int(np.count_nonzero(keep))>0 and
      np.max(np.abs(A_prod-A_ind))<1e-8 and np.max(np.abs(C_prod-C_ind))<1e-8 and
      np.max(np.abs(D.conj()@state))<1e-8 and np.linalg.norm(state-phi0)<1e-8 and
      np.max(np.abs(state.imag))<1e-8)
    row['metric_and_circuit_checks_pass']=bool(metric_ok)
    return row,cutoff,fi,ans,xyz,m,S,psi0,phi0,initial_norm

def run_initial_stage():
    rows=[];cutoffs=[];fds=[];context={}
    for beta in BETAS:
      for nt,nphi in MESHES:
        result=initial_diagnostic(beta,nt,nphi)
        row,co,fd,ans,xyz,m,S,psi0,phi0,norm0=result
        rows.append(row);cutoffs.extend(co);fds.extend(fd)
        context[(beta,nt,nphi)]=(ans,xyz,m,S,psi0,phi0,norm0)
        print(f"Real-amplitude s=0 diagnostic beta={beta:g} mesh={nt}x{nphi}: tangent={row['tangent_projection_error']:.6f}, baseline={row['ansatz1_initial_tangent_projection_error']:.6f}",flush=True)
    write_csv(DATA/'real_amplitude_initial_diagnostics.csv',rows)
    write_csv(DATA/'real_amplitude_cutoff_sensitivity.csv',cutoffs)
    write_csv(DATA/'real_amplitude_derivative_validation.csv',fds)
    valid=all(r['metric_and_circuit_checks_pass'] for r in rows)
    improves=all(r['improves_vs_ansatz1'] for r in rows)
    should_run=valid and improves
    status={'all_metric_checks_pass':valid,'improves_vs_ansatz1_in_all_four_cases':improves,
      'trajectory_permitted':should_run,'criterion':'all four matched-budget initial tangent errors strictly lower than Ansatz 1 depth 1, with valid circuit/metric checks'}
    (DATA/'real_amplitude_gate_decision.json').write_text(json.dumps(status,indent=2)+'\n')
    return rows,context,status

def main():
    rows,context,status=run_initial_stage()
    if status['trajectory_permitted']:
      print('Initial gate passed; running Gaussian VQITE trajectories.',flush=True)
      run_trajectories(rows,context)
    else:
      print('Initial gate failed; no full trajectory was run.',flush=True)
      make_initial_figures(rows)
      write_failure_report(rows,status)

def reanalyze_saved_trajectories():
    """Recompute time-dependent tangent diagnostics from saved theta traces."""
    direction_rows=[]
    initial_rows=list(csv.DictReader((DATA/'real_amplitude_initial_diagnostics.csv').open()))
    for beta in BETAS:
      for nt,nphi in MESHES:
        xyz,tri=build_mesh(beta,nt,nphi);_,m,S=build_operators(xyz,tri);_,psi0=initial_state(xyz,m)
        initial_norm=float(np.linalg.norm(psi0));phi0=psi0/initial_norm
        ans=RealAmplitudeHardwareEfficientAnsatz(phi0,1,S,seed=7)
        data=np.load(DATA/f'real_amplitude_trajectory_b{beta:g}_{nt}x{nphi}.npz')
        times=data['times'];states=data['states'];thetas=data['parameter_history'];energies=data['energies']
        exact=np.asarray([expm_multiply(-float(t)*S,psi0) for t in times]);norms=np.linalg.norm(exact,axis=1);exact_phi=exact/norms[:,None]
        exact_E=np.asarray([float(np.real(np.vdot(p,S@p))) for p in exact_phi])
        for i,t in enumerate(times):
          theta=thetas[i];state=ans.state(theta)[:len(m)];deriv=ans.derivatives(theta)
          overlap=deriv.conj()@state;D=deriv-overlap.conj()[:,None]*state[None,:]
          Ev=float(energies[i]);target_v=-(S@state-Ev*state);A=np.real(D.conj()@D.T);A=(A+A.T)/2;C=np.real(D.conj()@(S@state))
          velocity,info=solve_metric(A,C,'truncated_svd',RCOND,1e-8);vml=velocity@D
          ref=exact_phi[i];vex=-(S@ref-exact_E[i]*ref)
          tvn=float(np.linalg.norm(target_v));exn=float(np.linalg.norm(vex));vmn=float(np.linalg.norm(vml))
          tanerr=float(np.linalg.norm(target_v-vml)/tvn) if tvn>1e-14 else float('nan')
          direrr=float(np.linalg.norm(vex-vml)/exn) if exn>1e-14 else float('nan')
          cosine=float(np.real(np.vdot(vex,vml))/(exn*vmn)) if exn>1e-14 and vmn>1e-14 else float('nan')
          sv=np.linalg.svd(A,compute_uv=False);keep=sv>RCOND*sv[0] if sv.size else np.array([],bool)
          residual_abs=float(np.linalg.norm(A@velocity+C));force_norm=float(np.linalg.norm(C))
          step_norm=float(np.linalg.norm(thetas[i+1]-theta)) if i<len(times)-1 else float('nan')
          direction_rows.append({'beta':beta,'n_theta':nt,'n_phi':nphi,'depth':1,'s':float(t),
            'tangent_projection_error':tanerr,'classical_direction_error':direrr,
            'direction_angle_rad':float(np.arccos(np.clip(cosine,-1,1))) if np.isfinite(cosine) else float('nan'),
            'target_vqite_direction_norm':tvn,'exact_direction_norm':exn,'mclachlan_direction_norm':vmn,
            'metric_rank':int(info['rank']),'metric_raw_condition':float(sv[0]/sv[-1]) if sv.size and sv[-1]>0 else float('inf'),
            'metric_effective_condition':float(sv[0]/sv[keep][-1]) if np.any(keep) else float('inf'),
            'metric_singular_values':json.dumps(sv.tolist()),'force_norm':force_norm,
            'linear_system_absolute_residual':residual_abs,
            'linear_system_relative_residual':residual_abs/force_norm if force_norm>1e-12 else float('nan'),
            'parameter_velocity_norm':float(np.linalg.norm(velocity)),'parameter_update_norm':step_norm,
            'stored_vs_recomputed_state_error':float(np.linalg.norm(states[i]-ans.state(theta)))})
        print(f"Recomputed tangent diagnostics beta={beta:g} mesh={nt}x{nphi}",flush=True)
    write_csv(DATA/'real_amplitude_direction.csv',direction_rows)
    summaries=list(csv.DictReader((DATA/'real_amplitude_summary.csv').open()))
    for s in summaries:
      rr=[r for r in direction_rows if float(r['beta'])==float(s['beta']) and int(r['n_theta'])==int(s['n_theta']) and int(r['n_phi'])==int(s['n_phi'])]
      s['max_tangent_projection_error']=max(r['tangent_projection_error'] for r in rr)
      s['max_classical_direction_error']=max(r['classical_direction_error'] for r in rr)
      s['max_relative_linear_residual']=max(float(r['linear_system_relative_residual']) for r in rr if np.isfinite(float(r['linear_system_relative_residual'])))
    write_csv(DATA/'real_amplitude_summary.csv',summaries)
    comparisons=list(csv.DictReader((DATA/'real_amplitude_comparison.csv').open()))
    baseline_summaries=list(csv.DictReader((DATA/'ansatz1_gaussian_summary.csv').open()))
    for c in comparisons:
      s=next(r for r in summaries if float(r['beta'])==float(c['beta']) and int(r['n_theta'])==int(c['n_theta']) and int(r['n_phi'])==int(c['n_phi']))
      b=next(r for r in baseline_summaries if float(r['beta'])==float(c['beta']) and int(r['n_theta'])==int(c['n_theta']) and int(r['n_phi'])==int(c['n_phi']) and int(r['depth'])==1)
      c.update({k:s[k] for k in ('max_tangent_projection_error','max_classical_direction_error','max_relative_linear_residual')})
      c.update({'ansatz1_heat_error_s01':b['heat_error_s01_abs'],'ansatz1_heat_error_s05':b['heat_error_s05_abs']})
    write_csv(DATA/'real_amplitude_comparison.csv',comparisons)
    timeseries=list(csv.DictReader((DATA/'real_amplitude_time_series.csv').open()))
    make_trajectory_figures(timeseries,direction_rows)
    write_trajectory_report(initial_rows,summaries,comparisons)

def run_trajectories(rows,context):
    # The shared integrator supplies all state updates; parameter history is
    # observational only and does not alter its Euler/McLachlan equations.
    from bqp.state_preparation import phase_aligned_error
    all_time=[];all_direction=[];summaries=[];comparisons=[]
    baseline_summary=list(csv.DictReader((DATA/'ansatz1_gaussian_summary.csv').open()))
    baseline_time=list(csv.DictReader((DATA/'ansatz1_gaussian_time_series.csv').open()))
    for beta in BETAS:
      for nt,nphi in MESHES:
        ans,xyz,m,S,psi0,phi0,initial_norm=context[(beta,nt,nphi)]
        exact_states=np.asarray([expm_multiply(-float(s)*S,psi0) for s in np.arange(21)*DT])
        exact_norms=np.linalg.norm(exact_states,axis=1);exact_ret=exact_norms/initial_norm
        exact_phi=exact_states/exact_norms[:,None]
        exact_energy=np.asarray([float(np.real(np.vdot(p,S@p))) for p in exact_phi])
        tracker=qml.Tracker(ans.device)
        result=evolve_vqite(ans,np.zeros(ans.n_parameters),xyz,m,X_SRC,TEND,DT,
          solver='truncated_svd',rcond=RCOND,regularization=1e-8,
          record_parameter_history=True)
        states=np.asarray(result['states']);times=np.asarray(result['times']);
        retain=np.asarray(result['norm_retention']);energies=np.asarray(result['energies'])
        physical=initial_norm*retain[:,None]*states[:,:len(m)]
        exact_temp=exact_states/np.sqrt(m)[None,:];vq_temp=physical/np.sqrt(m)[None,:]
        norm_rows=[];direction_rows=[]
        for i,t in enumerate(times):
          state=states[i,:len(m)];ref=exact_phi[i]
          ph_err=phase_aligned_error(ref,state)
          fidelity=float(abs(np.vdot(ref,state))**2)
          psi_error=float(np.linalg.norm(physical[i]-exact_states[i])/(np.linalg.norm(exact_states[i]) or 1))
          temp_diff=vq_temp[i]-exact_temp[i]
          mass_err=float(np.sqrt(np.sum(m*np.abs(temp_diff)**2))/(np.sqrt(np.sum(m*np.abs(exact_temp[i])**2)) or 1))
          eu=float(np.linalg.norm(temp_diff)/(np.linalg.norm(exact_temp[i]) or 1))
          vheat,heat_imag=heat_fraction(xyz,m,state,X_SRC)
          exact_heat,exact_ret_check=quantities(xyz,m,psi0,exact_states[i])
          norm_rows.append({'beta':beta,'n_theta':nt,'n_phi':nphi,'depth':1,'s':float(t),
            'initial_norm':initial_norm,'vqite_retention':float(retain[i]),'exact_retention':float(exact_ret[i]),
            'retention_error_abs':float(abs(retain[i]-exact_ret[i])),
            'physical_norm_reconstructed':float(initial_norm*retain[i]),'physical_norm_exact':float(exact_norms[i]),
            'energy_vqite':float(energies[i]),'energy_exact':float(exact_energy[i]),
            'energy_error_abs':float(abs(energies[i]-exact_energy[i])),
            'normalized_state_error':float(ph_err),'normalized_state_fidelity':fidelity,
            'physical_transformed_state_error':psi_error,'physical_temperature_error':eu,
            'mass_weighted_temperature_error':mass_err,
            'heat_fraction_vqite_real':vheat,'heat_fraction_vqite_imag':heat_imag,
            'heat_fraction_exact':float(exact_heat),
            'heat_fraction_abs_error_real':abs(vheat-float(exact_heat)),
            'heat_fraction_relative_error_real':abs(vheat-float(exact_heat))/(abs(float(exact_heat)) or 1),
            'max_abs_temperature_imaginary':float(np.max(np.abs(vq_temp[i].imag))),
            'trapezoid_exact_energy_retention':float(norm_retention_from_energies(times[:i+1],exact_energy[:i+1])[-1]) if i else 1.0,
            'norm_retention_integrator_consistency':float(abs(retain[i]-norm_retention_from_energies(times[:i+1],energies[:i+1])[-1])) if i else 0.0})

          theta=result['parameter_history'][i]
          deriv=ans.derivatives(theta)
          overlap=deriv.conj()@state
          D=deriv-overlap.conj()[:,None]*state[None,:]
          Ev=float(energies[i]);target_v=-(S@state-Ev*state)
          A=np.real(D.conj()@D.T);A=(A+A.T)/2
          C=np.real(D.conj()@(S@state))
          velocity,info=solve_metric(A,C,'truncated_svd',RCOND,1e-8)
          vml=velocity@D
          exact_dir=-(S@ref-exact_energy[i]*ref)
          tvnorm=float(np.linalg.norm(target_v));exnorm=float(np.linalg.norm(exact_dir))
          tanerr=float(np.linalg.norm(target_v-vml)/tvnorm) if tvnorm>1e-14 else float('nan')
          direrr=float(np.linalg.norm(exact_dir-vml)/exnorm) if exnorm>1e-14 else float('nan')
          cosine=float(np.real(np.vdot(exact_dir,vml))/(exnorm*np.linalg.norm(vml))) if exnorm>1e-14 and np.linalg.norm(vml)>1e-14 else float('nan')
          sv=np.linalg.svd(A,compute_uv=False);keep=sv>RCOND*sv[0] if sv.size else np.array([],bool)
          # Production equation is A theta_dot = -C.
          linabs=float(np.linalg.norm(A@velocity+C));cnorm=float(np.linalg.norm(C))
          update_norm=float(np.linalg.norm(result['parameter_history'][i+1]-theta)) if i<len(times)-1 else float('nan')
          direction_rows.append({'beta':beta,'n_theta':nt,'n_phi':nphi,'depth':1,'s':float(t),
            'tangent_projection_error':tanerr,'classical_direction_error':direrr,
            'direction_angle_rad':float(np.arccos(np.clip(cosine,-1,1))) if np.isfinite(cosine) else float('nan'),
            'target_vqite_direction_norm':tvnorm,'exact_direction_norm':exnorm,
            'mclachlan_direction_norm':float(np.linalg.norm(vml)),
            'metric_rank':int(info['rank']),'metric_raw_condition':float(sv[0]/sv[-1]) if sv.size and sv[-1]>0 else float('inf'),
            'metric_effective_condition':float(sv[0]/sv[keep][-1]) if np.any(keep) else float('inf'),
            'metric_singular_values':json.dumps(sv.tolist()),'force_norm':cnorm,
            'linear_system_absolute_residual':linabs,'linear_system_relative_residual':linabs/cnorm if cnorm>1e-12 else float('nan'),
            'parameter_velocity_norm':float(np.linalg.norm(velocity)),'parameter_update_norm':update_norm})
        all_time.extend(norm_rows);all_direction.extend(direction_rows)
        np.savez_compressed(DATA/f'real_amplitude_trajectory_b{beta:g}_{nt}x{nphi}.npz',
          times=times,states=states,parameter_history=result['parameter_history'],energies=energies,
          norm_retention=retain,exact_states=exact_states,heat_fraction=result['heat_fraction'],
          heat_fraction_imag=result['heat_fraction_imag'])
        base=next(r for r in baseline_summary if float(r['beta'])==beta and int(r['n_theta'])==nt and int(r['n_phi'])==nphi and int(r['depth'])==1)
        final=norm_rows[-1];init=next(r for r in rows if float(r['beta'])==beta and int(r['n_theta'])==nt and int(r['n_phi'])==nphi)
        summary={'ansatz':'real_amplitude_hardware_efficient','beta':beta,'n_theta':nt,'n_phi':nphi,
          'depth':1,'qubits':ans.n_qubits,'parameters':ans.n_parameters,'gate_count':ans.gate_count,
          'circuit_resource_depth':ans.circuit_resources(np.zeros(ans.n_parameters))['pennylane_resource_depth_including_stateprep'],
          'initial_tangent_projection_error':init['tangent_projection_error'],
          'final_normalized_state_error':final['normalized_state_error'],
          'final_state_fidelity':final['normalized_state_fidelity'],
          'final_physical_transformed_state_error':final['physical_transformed_state_error'],
          'final_mass_weighted_temperature_error':final['mass_weighted_temperature_error'],
          'final_retention_error':final['retention_error_abs'],'final_energy_error':final['energy_error_abs'],
          'max_tangent_projection_error':max(r['tangent_projection_error'] for r in direction_rows if r['beta']==beta and r['n_theta']==nt),
          'max_classical_direction_error':max(r['classical_direction_error'] for r in direction_rows if r['beta']==beta and r['n_theta']==nt),
          'heat_fraction_error_s01':norm_rows[2]['heat_fraction_abs_error_real'],
          'heat_fraction_error_s05':norm_rows[10]['heat_fraction_abs_error_real'],
          'heat_fraction_error_s10':norm_rows[20]['heat_fraction_abs_error_real'],
          'max_abs_imaginary_temperature':max(r['max_abs_temperature_imaginary'] for r in norm_rows),
          'runtime_seconds':result['runtime_seconds'],'device_executions':result['device_executions'],
          'baseline_ansatz1_runtime_seconds':base['runtime_full_trajectory_s'],
          'baseline_ansatz1_device_executions':base['device_evaluations_full_trajectory']}
        summaries.append(summary)
        print(f"Trajectory beta={beta:g} mesh={nt}x{nphi} complete in {result['runtime_seconds']:.1f}s",flush=True)
    write_csv(DATA/'real_amplitude_time_series.csv',all_time)
    write_csv(DATA/'real_amplitude_direction.csv',all_direction)
    write_csv(DATA/'real_amplitude_summary.csv',summaries)
    compare=[]
    a1rows=list(csv.DictReader((DATA/'ansatz1_gaussian_summary.csv').open()))
    for r in summaries:
      b=next(x for x in a1rows if float(x['beta'])==r['beta'] and int(x['n_theta'])==r['n_theta'] and int(x['n_phi'])==r['n_phi'] and int(x['depth'])==1)
      compare.append({**r,'ansatz1_initial_tangent_projection_error':b['initial_tangent_projection_error'],
        'ansatz1_final_normalized_state_error':b['final_normalized_state_error'],
        'ansatz1_final_temperature_mass_error':b['final_physical_temperature_mass_error'],
        'ansatz1_final_retention_error':b['final_retention_error'],
        'ansatz1_final_energy_error':b['final_energy_error'],
        'ansatz1_heat_error_s01':b['heat_error_s01_abs'],
        'ansatz1_heat_error_s05':b['heat_error_s05_abs'],
        'ansatz1_heat_error_s10':b['heat_error_s10_abs'],
        'ansatz1_runtime_seconds':b['runtime_full_trajectory_s'],
        'ansatz1_device_executions':b['device_evaluations_full_trajectory']})
    write_csv(DATA/'real_amplitude_comparison.csv',compare)
    make_trajectory_figures(all_time,all_direction)
    write_trajectory_report(rows,summaries,compare)

def make_trajectory_figures(time_rows,direction_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    base_rows=list(csv.DictReader((DATA/'ansatz1_gaussian_time_series.csv').open()))
    specs=[('normalized_state_error','normalized-state relative error','error'),
      ('mass_weighted_temperature_error','mass-weighted temperature relative error','error'),
      ('physical_transformed_state_error','physical transformed-state relative error','error'),
      ('vqite_retention','dimensionless norm retention','retention'),
      ('energy_vqite','energy expectation of S','energy'),
      ('heat_fraction_vqite_real','Gaussian heat fraction','heat')]
    for field,label,kind in specs:
      fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
      for ax,(beta,mesh) in zip(axes.flat,[(b,m) for b in BETAS for m in MESHES]):
        sub=[r for r in base_rows if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh and int(r['depth'])==1]
        sub.sort(key=lambda r:float(r['s']))
        ra=[r for r in time_rows if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh]
        ra.sort(key=lambda r:float(r['s']))
        base_field=field
        if field=='energy_vqite':base_field='vqite_energy'
        if field=='heat_fraction_vqite_real':base_field='heat_fraction_vqite'
        ax.plot([float(x['s']) for x in sub],[float(x[base_field]) for x in sub],label='Ansatz 1 depth 1')
        ra_field=field
        if field=='heat_fraction_vqite_real':ra_field='heat_fraction_vqite_real'
        ax.plot([float(x['s']) for x in ra],[float(x[ra_field]) for x in ra],label='Real-amplitude, 1 block')
        if kind=='retention':ax.plot([float(x['s']) for x in ra],[float(x['exact_retention']) for x in ra],'k--',label='exact classical')
        if kind=='energy':ax.plot([float(x['s']) for x in ra],[float(x['energy_exact']) for x in ra],'k--',label='exact classical')
        if kind=='heat':ax.plot([float(x['s']) for x in ra],[float(x['heat_fraction_exact']) for x in ra],'k--',label='exact classical')
        ax.set_title(f'beta={beta:g}, {mesh[0]}x{mesh[1]}');ax.set_xlabel('evolution time s');ax.set_ylabel(label);ax.grid(alpha=.25)
      axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/f'real_amplitude_{field}_vs_time.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ax,(beta,mesh) in zip(axes.flat,[(b,m) for b in BETAS for m in MESHES]):
      for depth,label in ((1,'Ansatz 1 depth 1'),):
        old=list(csv.DictReader((DATA/'gaussian_time_resolved_direction.csv').open()))
        sub=[r for r in old if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh and int(r['depth'])==depth];sub.sort(key=lambda r:float(r['s']))
        ax.plot([float(r['s']) for r in sub],[float(r['tangent_projection_error']) for r in sub],label=label)
      ra=[r for r in direction_rows if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh];ra.sort(key=lambda r:float(r['s']))
      ax.plot([float(r['s']) for r in ra],[float(r['tangent_projection_error']) for r in ra],label='Real-amplitude')
      ax.set_title(f'beta={beta:g}, {mesh[0]}x{mesh[1]}');ax.set_xlabel('evolution time s');ax.set_ylabel('local tangent projection error');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'real_amplitude_tangent_error_vs_time.png',dpi=170);plt.close(fig)
    olddir=list(csv.DictReader((DATA/'gaussian_time_resolved_direction.csv').open()))
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ax,(beta,mesh) in zip(axes.flat,[(b,m) for b in BETAS for m in MESHES]):
      for dr,label in ((olddir,'Ansatz 1 depth 1'),(direction_rows,'Real-amplitude')):
        rows=[r for r in dr if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh and (dr is not olddir or int(r['depth'])==1)]
        rows.sort(key=lambda r:float(r['s']))
        field='metric_effective_condition_number' if dr is olddir else 'metric_effective_condition'
        ax.semilogy([float(r['s']) for r in rows],[float(r[field]) for r in rows],label=label)
      ax.set_title(f'beta={beta:g}, {mesh[0]}x{mesh[1]}');ax.set_xlabel('evolution time s');ax.set_ylabel('effective metric condition');ax.grid(alpha=.25,which='both')
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'real_amplitude_metric_condition_vs_time.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ax,(beta,mesh) in zip(axes.flat,[(b,m) for b in BETAS for m in MESHES]):
      old=[r for r in olddir if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh and int(r['depth'])==1]
      new=[r for r in direction_rows if float(r['beta'])==beta and (int(r['n_theta']),int(r['n_phi']))==mesh]
      old.sort(key=lambda r:float(r['s']));new.sort(key=lambda r:float(r['s']))
      ax.plot([float(r['s']) for r in old],[float(r['classical_direction_error']) for r in old],label='Ansatz 1 depth 1')
      ax.plot([float(r['s']) for r in new],[float(r['classical_direction_error']) for r in new],label='Real-amplitude')
      ax.set_title(f'beta={beta:g}, {mesh[0]}x{mesh[1]}');ax.set_xlabel('evolution time s');ax.set_ylabel('error versus exact classical direction');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'real_amplitude_classical_direction_error_vs_time.png',dpi=170);plt.close(fig)
    summary=list(csv.DictReader((DATA/'real_amplitude_summary.csv').open()))
    base=list(csv.DictReader((DATA/'ansatz1_gaussian_summary.csv').open()))
    fig,ax=plt.subplots(figsize=(9,5));labels=[];a1rt=[];rart=[]
    for r in summary:
      labels.append(f"β={float(r['beta']):g} {r['n_theta']}x{r['n_phi']}")
      a=next(x for x in base if float(x['beta'])==float(r['beta']) and int(x['n_theta'])==int(r['n_theta']) and int(x['n_phi'])==int(r['n_phi']) and int(x['depth'])==1)
      a1rt.append(float(a['runtime_full_trajectory_s']));rart.append(float(r['runtime_seconds']))
    xx=np.arange(len(labels));ax.bar(xx-.18,a1rt,.36,label='Ansatz 1 depth 1');ax.bar(xx+.18,rart,.36,label='Real-amplitude, 1 block');ax.set_xticks(xx,labels,rotation=30,ha='right');ax.set_ylabel('trajectory runtime (seconds)');ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/'real_amplitude_runtime_comparison.png',dpi=170);plt.close(fig)

def write_trajectory_report(initial_rows,summaries,comparison):
    DOC.mkdir(parents=True,exist_ok=True)
    init_table='\n'.join(f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {r['parameters']} | {float(r['target_direction_norm']):.4g} | {float(r['projected_direction_norm']):.4g} | {float(r['ansatz1_initial_tangent_projection_error']):.6f} | {float(r['tangent_projection_error']):.6f} | {r['metric_rank']} | {float(r['metric_effective_condition']):.4g} |" for r in initial_rows)
    final_table='\n'.join(f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {float(r['final_normalized_state_error']):.4g} | {float(r['final_mass_weighted_temperature_error']):.4g} | {float(r['final_retention_error']):.4g} | {float(r['final_energy_error']):.4g} | {float(r['heat_fraction_error_s01']):.4g} / {float(r['heat_fraction_error_s05']):.4g} / {float(r['heat_fraction_error_s10']):.4g} | {float(r['runtime_seconds']):.1f} | {r['device_executions']} |" for r in summaries)
    comparison_table='\n'.join(f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {float(r['ansatz1_final_normalized_state_error']):.4g} → {float(r['final_normalized_state_error']):.4g} | {float(r['ansatz1_final_temperature_mass_error']):.4g} → {float(r['final_mass_weighted_temperature_error']):.4g} | {float(r['ansatz1_final_retention_error']):.4g} → {float(r['final_retention_error']):.4g} | {float(r['ansatz1_heat_error_s10']):.4g} → {float(r['heat_fraction_error_s10']):.4g} |" for r in comparison)
    heat_table='\n'.join(f"| {float(r['beta']):.1f} | {r['n_theta']}x{r['n_phi']} | {float(r['ansatz1_heat_error_s01']):.4g} / {float(r['ansatz1_heat_error_s05']):.4g} / {float(r['ansatz1_heat_error_s10']):.4g} | {float(r['heat_fraction_error_s01']):.4g} / {float(r['heat_fraction_error_s05']):.4g} / {float(r['heat_fraction_error_s10']):.4g} |" for r in comparison)
    drows=list(csv.DictReader((DATA/'real_amplitude_direction.csv').open()))
    diag_rows=[]
    for s in summaries:
        selected=[r for r in drows if float(r['beta'])==float(s['beta']) and int(r['n_theta'])==int(s['n_theta']) and int(r['n_phi'])==int(s['n_phi'])]
        final_tangent=next(float(r['tangent_projection_error']) for r in selected if float(r['s'])==1.0)
        conds=[float(r['metric_effective_condition']) for r in selected]
        diag_rows.append(f"| {float(s['beta']):.1f} | {s['n_theta']}x{s['n_phi']} | {float(s['max_tangent_projection_error']):.4g} | {final_tangent:.4g} | {float(s['max_classical_direction_error']):.4g} | {float(s['max_relative_linear_residual']):.3g} | {min(conds):.3g}–{max(conds):.3g} |")
    diag_table='\n'.join(diag_rows)
    initial_diag=list(csv.DictReader((DATA/'real_amplitude_initial_diagnostics.csv').open()))
    fdrows=list(csv.DictReader((DATA/'real_amplitude_derivative_validation.csv').open()))
    max_fd_abs=max(float(r['absolute_error']) for r in fdrows);max_fd_rel=max(float(r['relative_error']) for r in fdrows)
    max_zero=max(float(r['zero_parameter_state_error']) for r in initial_diag)
    max_imag=max(float(r['max_abs_initial_imaginary']) for r in initial_diag)
    max_A=max(float(r['metric_production_vs_independent_max_abs']) for r in initial_diag)
    max_C=max(float(r['force_production_vs_independent_max_abs']) for r in initial_diag)
    max_gauge=max(float(r['max_gauge_overlap']) for r in initial_diag)
    report=f'''# Real-Amplitude Hardware-Efficient Ansatz: Gaussian VQITE Evaluation

## Scientific scope

All four configurations used the existing Gaussian initial state, fixed source `(4, 0, 0)`, mesh masses/order, sparse operator, and SciPy matrix-exponential reference. The evolution variable is `s`, with `ds=0.05` through `s=1`. The real-valued heat-fraction observable is unchanged. No Fourier initial condition or result was used.

## Circuit

The circuit uses PennyLane `qml.StatePrep`, three RY rotation sublayers per block, and CNOT nearest-neighbour even/odd brickwork entanglers. Registers with 7 or 9 qubits use an open chain: adding a wrap edge to an odd cycle is not compatible with disjoint alternating bond parities. The even bonds are `(0,1),(2,3),...`; odd bonds are `(1,2),(3,4),...`. The requested core is queued as `RY1, E_even, RY2, E_odd, RY3`. Because fixed CNOT gates cannot be turned off by zeroing RY angles, the user-approved inverse compensation queues `E_odd, E_even` after the core. This makes the complete block identity at zero angles while retaining all fixed CNOT entanglers and `3n` trainable parameters. Compensation adds `2(n-1)` CNOTs per block. The state and all derivatives remain real to numerical precision. StatePrep compilation/hardware cost is idealized and excluded.

| Mesh | Qubits | Parameters | RY gates | CNOTs including compensation | Logical block depth | PennyLane depth including StatePrep |
|:---:|---:|---:|---:|---:|---:|---:|
| 8x16 | 7 | 21 | 21 | 12 | 7 | 8 |
| 16x32 | 9 | 27 | 27 | 16 | 7 | 8 |

## Initial-state validation and matched-budget tangent projection

The normalized state, zero-parameter identity, real amplitudes, parameter count, CNOT topology, and PennyLane resource accounting were checked in all four cases. Central finite differences at three representative parameters and step sizes `1e-4`, `1e-5`, `1e-6` are reported in the derivative CSV. Production metric and force were independently compared with gauge-horizontal PennyLane state derivatives and sparse `S`; the symmetrized real metric is PSD within roundoff. Cutoff sensitivity for `rcond=1e-8,1e-10,1e-12` is included.

| beta | mesh | parameters (matched A1 d1) | exact direction norm | projected direction norm | Ansatz 1 tangent error | Real-amplitude tangent error | metric rank | effective condition |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
{init_table}

Zero-angle identity error is at most `{max_zero:.2g}`, all initial states have norm 1 to floating-point precision, and initial imaginary amplitude is at most `{max_imag:.2g}`. Central finite differences had maximum absolute/relative derivative errors `{max_fd_abs:.3g}` / `{max_fd_rel:.3g}` across all four geometries and selected parameters. Gauge-overlap residual was at most `{max_gauge:.3g}`. Production metric and independent PennyLane tangent Gram matrix differed by at most `{max_A:.3g}`; production force and sparse-operator force differed by at most `{max_C:.3g}`. Minimum metric eigenvalues were roundoff-scale (greater than `-1.1e-16`).

The initial gate passed in all four cases: each new tangent error is lower than matched-budget Ansatz 1. The largest gain is on 16x32; the coarse-mesh gains are smaller. Effective metric condition numbers range from roughly 763 to `2.0e9`. Cutoff variation from `1e-8` to `1e-12` changes initial projection errors by less than `3e-9`; retained ranks are recorded in the cutoff CSV.

## Full trajectory and physical diagnostics

The existing `evolve_vqite` integrator was used with its truncated-SVD solver (`rcond=1e-10`) and trapezoidal norm reconstruction. An optional parameter-history output was added solely to evaluate the tangent direction over time; the update equations and timestep were unchanged. Exact states use `scipy.sparse.linalg.expm_multiply`.

| beta | mesh | final normalized-state error | final mass-weighted temperature error | final retention error | final energy error | heat-fraction errors s=.1/.5/1 | runtime (s) | PennyLane evaluations |
|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|
{final_table}

The time-series CSV keeps normalized state, raw physical transformed state, mass-weighted temperature, retention, energy expectation, heat-fraction real/imaginary components, and imaginary temperature residual separate. Maximum imaginary temperature amplitude is exactly zero in the recorded states. Energy expectation is an expectation of `S`, not physical thermal energy. The matched-budget depth-1 side-by-side results are:

| beta | mesh | normalized state error A1 → new | mass-temperature error A1 → new | retention error A1 → new | heat-fraction error at s=1 A1 → new |
|---:|:---:|:---:|:---:|:---:|:---:|
{comparison_table}

Local tangent error and classical-direction error differ once the variational state moves away from the exact state. Their trajectory summary is:

| beta | mesh | maximum local tangent error | local tangent error at s=1 | maximum error versus exact direction | maximum relative McLachlan solve residual | effective condition range over trajectory |
|---:|:---:|---:|---:|---:|---:|:---:|
{diag_table}

| beta | mesh | Ansatz 1 heat-fraction absolute error at s=.1/.5/1 | Real-amplitude heat-fraction absolute error at s=.1/.5/1 |
|---:|:---:|:---:|:---:|
{heat_table}

Interpret heat-fraction accuracy alongside the full-state and physical-field errors; it does not establish state accuracy by itself. The tangent-space and classical-direction error curves, metric rank/conditioning, runtime, and device counts are recorded separately. No timestep refinement was performed, so the remaining errors cannot be uniquely apportioned between explicit Euler integration and variational projection.

## Reproduction

```bash
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_gaussian.py
.venv/bin/python -m pytest -q
```
'''
    (DOC/'real_amplitude_ansatz_report.md').write_text(report)

def make_initial_figures(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    labels=[f"β={r['beta']:g}\n{r['n_theta']}x{r['n_phi']}" for r in rows]
    ix=np.arange(len(rows));width=.36
    fig,ax=plt.subplots(figsize=(8,5))
    ax.bar(ix-width/2,[r['ansatz1_initial_tangent_projection_error'] for r in rows],width,label='Ansatz 1 depth 1')
    ax.bar(ix+width/2,[r['tangent_projection_error'] for r in rows],width,label='Real-amplitude, 1 block')
    ax.set_xticks(ix,labels);ax.set_ylabel('initial tangent projection relative error');ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/'real_amplitude_initial_tangent_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,r in zip(axes.flat,rows):
      sv=np.asarray(json.loads(r['singular_values']),float);ax.semilogy(np.arange(1,len(sv)+1),np.maximum(sv,1e-24),'.-')
      ax.set_title(f"β={r['beta']:g}, {r['n_theta']}x{r['n_phi']}");ax.set_xlabel('singular-value index');ax.set_ylabel('metric singular value');ax.grid(True,which='both',alpha=.25)
    fig.tight_layout();fig.savefig(FIG/'real_amplitude_initial_metric_spectrum.png',dpi=170);plt.close(fig)

def write_failure_report(rows,status):
    # The gate may stop the task; still produce a self-contained diagnosis.
    DOC.mkdir(parents=True,exist_ok=True)
    table='\n'.join(f"| {r['beta']:.1f} | {r['n_theta']}x{r['n_phi']} | {r['parameters']} | {r['ansatz1_initial_tangent_projection_error']:.6f} | {r['tangent_projection_error']:.6f} | {r['metric_rank']} | {r['metric_effective_condition']:.3g} | {r['metric_and_circuit_checks_pass']} |" for r in rows)
    report=f'''# Real-Amplitude Hardware-Efficient Ansatz — Gaussian Initial Diagnostics

## Method

This experiment is strictly Gaussian-only, uses the supplied fixed source and mesh/operator construction, and uses PennyLane `default.qubit` (`shots=None`). The circuit prepares the normalized Gaussian vector with `qml.StatePrep`, then uses three RY sublayers separated by nearest-neighbour even/odd CNOT brickwork layers. A fixed inverse CNOT network is appended to compensate the fixed entanglers at zero trainable angles; therefore the complete zero-angle map is identity. Open-chain connectivity is used because the register sizes 7 and 9 are odd and a wrap edge prevents a two-colour even/odd brickwork schedule. There are 3n trainable RY parameters per block; the primary comparison uses one block and matches Ansatz 1 depth 1.

## Initial projection gate

| beta | mesh | parameters | Ansatz 1 error | real-amplitude error | metric rank | effective condition | checks pass |
|---:|:---:|---:|---:|---:|---:|---:|:---:|
{table}

The gate decision is `{json.dumps(status)}`. Per the stopping rule, no trajectory is run unless every geometry improves over the matched-budget Ansatz 1 and the circuit/metric checks pass. Full raw singular values, metric/force comparisons, cutoff sensitivity, derivative finite differences, and device counts are in `results/data/real_amplitude_*.csv`.

## Reproduction

```bash
MPLCONFIGDIR=.matplotlib-cache PYTHONUNBUFFERED=1 .venv/bin/python experiments/run_real_amplitude_gaussian.py
.venv/bin/python -m pytest -q
```
'''
    (DOC/'real_amplitude_ansatz_report.md').write_text(report)

if __name__=='__main__':
    if '--reanalyze-saved-trajectories' in sys.argv:
        reanalyze_saved_trajectories()
    else:
        main()
