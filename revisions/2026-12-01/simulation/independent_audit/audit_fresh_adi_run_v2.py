"""Independent closed-run audit for the fresh reviewed ADI extension source.

Reads source/launch/data receipts, actual fields, histories and EVERY compact
call. Does not call a transport kernel, Model or Pressure. Pilot/full scope is
retained explicitly; no convergence or manuscript acceptance is inferred.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,gzip,hashlib,json,math
import numpy as np
from fresh_artifact_replay_v2 import CallReplay,fraction_record,exact
from audit_synthetic_tracer_v1 import identical,negative
from audit_mechanisms import check_hydraulics

STAGE=Path(__file__).resolve().parents[1]
SOURCE_SHA='0261ea9ac9025875a4f7cc73babd4c6c6d3cdc007af76d67f136601c5a7a49af'
EPS=np.finfo(float).eps
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def expected_clock(dt,stop):
    def ramp(T,scale):
        g=1+dt/T;a=scale*1e-4*(dt/4);logg=math.log(g)
        n=math.ceil(math.log1p(T*(g-1)/a)/logg)
        first=T*(g-1)/math.expm1(n*logg);h=first*np.exp(np.arange(n)*logg)
        return h*(T/float(h.sum()))
    initial,restart=ramp(800.,1.),ramp(160.,.25)
    events=(0.,1800.,3600.,7200.,18000.,18360.,21600.,36000.,54000.)
    start=[];step=[];t=0.;epoch=0.;window=800.;local=0;event=1
    while t<54000.-1e-8:
        if abs(t-18000.)<1e-7 and epoch!=18000.:
            t=18000.;epoch=t;window=160.;local=0
        values=restart if epoch else initial
        h=float(values[local]) if local<len(values) and t-epoch<window-1e-7 else dt
        h=min(h,54000.-t)
        if t<epoch+window-1e-7:h=min(h,epoch+window-t)
        if event<len(events):h=min(h,events[event]-t)
        assert h>0;start.append(t);step.append(h);t+=h;local+=1
        if abs(t-epoch-window)<1e-7:t=epoch+window
        if event<len(events) and abs(t-events[event])<1e-7:event+=1
    a,b=np.array(start),np.array(step);take=(a+b)<=stop
    assert (a+b)[take][-1]==stop
    return a[take],b[take]

def audit(run,invocation,output):
    run=Path(run).resolve();invocation=Path(invocation).resolve();output=Path(output).resolve()
    assert run.is_relative_to(STAGE) and invocation.is_relative_to(STAGE) and not output.exists()
    pins={}
    def pin(path,digest=None):
        path=Path(path).resolve();assert path.is_relative_to(STAGE)
        value=sha(path)
        if digest is not None:assert value==digest,str(path)
        key=path.relative_to(STAGE).as_posix()
        if key in pins:assert pins[key]==value
        pins[key]=value
    s=read(run/'summary.json');pin(run/'summary.json')
    assert s['method_id']=='adi_kinetic_extension_v1' and s['source_manifest_sha256']==SOURCE_SHA
    assert s['all_call_guards_passed'] is True and s['production_outcomes_independently_accepted'] is False
    receipt=read(invocation);pin(invocation);job=receipt['job'];names=job['cases'];stop=job['stop_time_s'];full=stop==54000.
    assert receipt['status']=='finalized_before_process_creation' and receipt['source_manifest_sha256']==SOURCE_SHA
    assert s['full15h_result']==full and s['phase']==job['phase'] and s['level']==job['level'] and list(s['cases'])==names
    assert s['parameters']['duration']==job['pressure_horizon_s']==54000. and s['parameters']['dt']==job['dt_s']
    assert (STAGE/job['output_relative_to_stage']).resolve()==run and receipt['automatic_retry'] is False
    assert receipt['numba_threads']==job['numba_threads'] and receipt['blas_threads']==job['blas_threads']==2
    assert receipt['available_ram_before_bytes']>=max(2*1024**3,job['minimum_available_ram_bytes'])
    assert s['runtime']['threads']==str(job['numba_threads']) and s['runtime']['blas_threads']=='2'
    assert Path(s['runtime']['executable']).resolve()==Path(receipt['executable']).resolve()
    argv=receipt['argv'];approval_path=Path(argv[argv.index('--execution-approval')+1]).resolve();approval=read(approval_path)
    pin(approval_path,receipt['execution_approval_sha256']);assert s['actual_execution_approval_sha256']==sha(approval_path)
    assert approval['authorized'] is True and approval['job']==job and s['actual_execution_role']==approval['role']
    assert approval['role']==('full_campaign' if full else 'actual_model_pilot')
    for name,digest in approval['sealed_inputs'].items():pin(STAGE/name,digest)
    source=STAGE/s['source_directory_relative_to_stage'];manifest=read(source/'production_source_manifest.json');pin(source/'production_source_manifest.json',SOURCE_SHA)
    for name,digest in manifest['source_files'].items():pin(source/name,digest)
    for name,digest in manifest['immutable_inputs'].items():pin(STAGE/name,digest)
    review=approval['source_review'];rp=STAGE/review['relative_to_stage'];pin(rp,review['sha256'])
    assert read(rp)['production_source_review_passed'] is True
    begin=invocation.with_name(invocation.stem+'_controller_start.json');end=invocation.with_name(invocation.stem+'_controller_closed.json')
    st,ex=read(begin),read(end);pin(begin);pin(end);pin(invocation.with_name(invocation.stem+'_stdout_stderr.log'))
    assert st['status']=='running' and ex['status']=='closed' and ex['exit_code']==0
    assert st['owned_child_PID']==ex['owned_child_PID']>0 and st['launcher_PID']==ex['launcher_PID']>0
    assert st['immutable_invocation_sha256']==ex['immutable_invocation_sha256']==sha(invocation)
    for name,digest in s['data_hashes'].items():pin(run/name,digest)
    pin(STAGE/'reference_config.json',s['reference_config_sha256'])
    init=read(run/'invocation_and_source_receipt.json')
    assert init['job']==job and init['invocation_sha256']==sha(invocation) and init['source_manifest_sha256']==SOURCE_SHA
    with np.load(run/'transport_clock.npz') as z:clock={k:z[k].copy() for k in z.files}
    starts,steps=expected_clock(job['dt_s'],stop)
    assert identical(clock['start_time_s'],starts) and identical(clock['step_s'],steps)
    assert identical(clock['midpoint_query_s'],starts+steps/2) and identical(clock['pressure_end_query_s'],starts+steps)
    assert s['steps']==len(starts) and sha(run/'transport_clock.npz')==s['actual_clock_sha256']
    assert s['temporal_schedule']=={'name':'candidate160','initial_startup_s':800.,'restart_start_s':18000.,'restart_duration_s':160.,'restart_first_argument_scale':.25,'source_jump_smoothed':False}
    with np.load(run/'case_accepted_clocks.npz') as z:
        assert set(z.files)=={n+tail for n in names for tail in ('_start_s','_step_s')}
        for n in names:assert identical(z[n+'_start_s'],starts) and identical(z[n+'_step_s'],steps)
    with np.load(run/'flow_snapshots.npz') as z:flow={k:z[k].copy() for k in z.files}
    hydro={'source_hashes':{}};check_hydraulics(run,s,flow,hydro)
    shape=(len(flow['x'])-2,len(flow['y'])-2);assert list(shape)==job['interior_shape']
    vx,vy=flow['volume_x'],flow['volume_y'];vol=vx[:,None]*vy[None,:]
    assert abs(s['effective_inlet_width']-.04)<1e-12
    ledgers=read(run/'artifact_ledger.json');finals=read(run/'artifact_final_gates.json')
    replays={n:CallReplay(shape[0]*shape[1],shape[1],s['cases'][n]['reaction_parameters']) for n in names}
    total=0
    with gzip.open(run/'all_call_checks.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);index=total//len(names);n=names[total%len(names)]
            assert index<len(starts) and row['case']==n
            replays[n].add(row,float(starts[index]),float(steps[index]),SOURCE_SHA);total+=1
    assert total==len(starts)*len(names)
    cases={};all_raw=True;all_art=True
    mapping={'max_inventory':'maximum_negative_inventory','exposure':'unweighted_exposure','bexposure':'Bweighted_exposure',
      'area_time':'negative_area_time_support','Barea_time':'negative_Barea_time_support','driving':'direct_driving',
      'negative_Gc':'negative_Gc','ghost':'ghost_input','E':'E_signed','Eabs':'E_absolute'}
    water=None
    for n in names:
        c=s['cases'][n];l=ledgers[n];a=l['artifacts'];r=replays[n]
        assert r.calls==s['steps']==l['accepted_steps']==a['calls'] and l['accepted_end_time']==stop
        assert c['complete_array_domain_scans']==3*r.calls and c['expected_completed_callbacks']==2*np.prod(shape)*r.calls
        for own,producer in mapping.items():assert getattr(r,own)==fraction_record(a[producer]),(n,own)
        assert r.raw_counts==a['raw_counts'] and r.elapsed==F(*map(int,a['elapsed_step_sum']['fraction']))
        S=float(l['initial_mass']+float(l['gross'][0]+l['gross'][3]));assert l['initial_mass']==0.
        diag=r.diagnostics(S,stop);all_art=all_art and diag['artifact_caps_passed']
        assert finals[n]==c['artifact_gates'] and finals[n]['all_caps_passed'] is True and finals[n]['scale_S_native']==S
        for key,val in r.measures(stop).items():
            normalized=val.scale(F(1)/exact(S)) if S else val
            assert normalized==fraction_record(finals[n]['measures'][key]['normalized'])
        assert c['relative_max_mass_residual']<1e-9 and c['max_mass_residual']==l['maxima']['mass']
        hist=np.atleast_1d(np.genfromtxt(run/(n+'_history.csv'),delimiter=',',names=True))
        assert hist['time_s'][0]==0 and hist['time_s'][-1]==stop and np.all(np.diff(hist['time_s'])>0)
        for column in hist.dtype.names:
            if column!='last_target_inlet_rate':assert np.isfinite(hist[column]).all(),(n,column)
        reconstructed=hist['inventory']-hist['cumulative_in']+hist['cumulative_out']+hist['cumulative_degradation']
        maxhist=max(float(np.max(abs(reconstructed))),float(np.max(abs(hist['residual']))))
        mass_pass=(maxhist<1e-9*S and c['relative_max_mass_residual']<1e-9) if S else maxhist==c['max_mass_residual']==0
        all_raw=all_raw and mass_pass
        for column in ('cumulative_in','cumulative_out','active_degraded','passive_degraded'):
            assert hist[column][0]==0 and np.all(np.diff(hist[column])>=0)
        with np.load(run/(n+'_snapshots.npz')) as z:
            assert identical(z['x'],flow['x']) and identical(z['y'],flow['y'])
            last_inventory=None
            for time in s['snapshot_times_s']:
                k=str(round(time));cc,aa,bb=(z[k+tail] for tail in ('_c','_ca','_cp'))
                assert cc.shape==aa.shape==bb.shape==shape and np.isfinite(cc).all() and np.isfinite(aa).all() and np.isfinite(bb).all()
                assert np.all(cc>=-1e-12) and not negative(aa).any() and not negative(bb).any()
                assert np.all(aa<=s['parameters']['capacity_a']) and np.all(bb<=s['parameters']['capacity_p'])
                if time==0:assert np.all(cc==0) and np.all(aa==0) and np.all(bb==0)
                H=flow[k+'_B']
                if n in ('S','SM'):
                    with np.load(run/'steady_fields.npz') as sz:H=sz['B_ss']
                inventory=float(np.sum(vol*(H*cc+aa+bb)))
                hrow=hist[np.argmin(abs(hist['time_s']-time))];assert hrow['time_s']==time
                assert abs(inventory-float(hrow['inventory']))<=4096*EPS*max(abs(inventory),S)
                if time==stop:last_inventory=inventory
        z=np.array(l['cumulative']);finalR=last_inventory-z[1]+z[8]+z[9]+z[10]
        assert abs(finalR)<1e-9*S if S else finalR==0
        if n not in ('S','SM'):
            data=np.stack([hist[k] for k in ('water_in','water_out','water_inlet_rate_at_time','water_outlet_rate_at_time','hydraulic_L1_defect','hydraulic_signed_defect','hydraulic_content_change')])
            if water is None:water=data
            else:assert identical(water,data),'Solute/dispersion-dependent hydraulic accounting'
        cases[n]={'passed':bool(mass_pass and diag['artifact_caps_passed']),'all_call_domain_and_completion_passed':True,
          'raw_physical_mass_passed':bool(mass_pass),'artifact_caps_passed':bool(diag['artifact_caps_passed']),
          'numerical_diagnostics':diag,'history_max_reconstructed_or_recorded_raw_R_over_FINAL_S':maxhist/S if S else 0.,
          'final_independent_raw_field_residual':finalR,'source_case_definition':c['definition']}
    if job['phase']=='reference':
        with np.load(run/'forcing.npz') as z:
            assert identical(z['start_time_s'],starts) and identical(z['step_s'],steps)
            for n in names:
                assert z['J_'+n].shape==starts.shape and np.isfinite(z['J_'+n]).all()
                assert np.all(z['cb_'+n]==s['parameters']['c_inlet'])
                difference=abs(float(np.sum(steps*z['J_'+n]))-s['cases'][n]['signed_inlet_amount'])
                assert difference<=4096*EPS*max(abs(s['cases'][n]['signed_inlet_amount']),s['cases'][n]['cumulative_in'])
    pin(Path(__file__));pin(Path(__file__).with_name('fresh_artifact_replay_v2.py'));pin(Path(__file__).with_name('fresh_artifact_replay_small_02.json'))
    pin(Path(__file__).with_name('fresh_auditor_v2_source_correction_review_01.json'))
    pin(Path(__file__).with_name('audit_mechanisms.py'));pin(Path(__file__).with_name('audit_synthetic_tracer_v1.py'))
    assert all(sha(STAGE/name)==digest for name,digest in pins.items())
    passed=all_raw and all_art and all(v['passed'] for v in cases.values())
    result={'passed':bool(passed),'method_id':s['method_id'],'source_version':2,'source_manifest_sha256':SOURCE_SHA,
      'run_relative_to_stage':run.relative_to(STAGE).as_posix(),'full15h_result':full,'phase':job['phase'],'level':job['level'],'dt_s':job['dt_s'],
      'cases':cases,'source_hashes':{'summary.json':sha(run/'summary.json'),**s['data_hashes']},'all_call_domain_and_completion_passed':True,
      'raw_physical_mass_passed':bool(all_raw),'artifact_caps_passed':bool(all_art),'actual_prechild_source_job_runtime_and_closed_owned_child_verified':True,
      'pressure_geometry_boundary_checks':hydro,'clock_profile':'candidate160','accepted_end_time_s':stop,'actual_accepted_steps':s['steps'],
      'all_call_records_replayed':total,'separate_convergence_or_accuracy_established':False,'publication_authorized':False,'sealed_files':pins}
    output.mkdir(parents=True);path=output/'fresh_run_audit.json';path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':bool(passed),'report':str(path),'sha256':sha(path),'full15h_result':full,'all_call_records':total}))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--invocation',required=True);p.add_argument('--output',required=True);a=p.parse_args();audit(a.run,a.invocation,a.output)
