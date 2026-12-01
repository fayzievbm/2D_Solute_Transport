"""Gated fresh producer source. NO actual-model approval is supplied here.

CLI/schema preparation is allowed. Model/Pressure/output creation requires
independent production-source review plus a specific later execution approval.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,sys,time,traceback
from .execution_gate import HERE,STAGE,METHOD_ID,issue_job,verified_source,sha,require_actual_context

HISTORY_NAMES=('time_s','inventory','dissolved_inventory','active_inventory','passive_inventory',
    'cumulative_in','cumulative_out','cumulative_degradation','active_degraded','passive_degraded','aqueous_degraded',
    'inlet_advective','inlet_dispersive','inlet_gross_input','inlet_gross_output','outlet_gross_output','outlet_gross_input',
    'signed_inlet_amount','water_in','water_out','water_inlet_rate_at_time','water_outlet_rate_at_time',
    'last_applied_inlet_c','last_applied_inlet_net_rate','last_target_inlet_rate','positive_inlet_first_moment',
    'signed_inlet_first_moment','residual','c_at_005_mid','ca_at_005_mid','cp_at_005_mid','c_at_05_mid','c_at_1_mid','c_at_2_mid',
    'hydraulic_L1_defect','hydraulic_signed_defect','hydraulic_content_change','last_matching_rate_residual')

def clean(value):
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    return value

def write_json(path,value):path.write_text(json.dumps(clean(value),indent=2)+'\n',encoding='utf-8')

def validate_invocation(path,permit,job):
    path=Path(path).resolve();data=json.loads(path.read_text())
    if not path.is_relative_to(STAGE.resolve()) or data.get('status')!='finalized_before_process_creation':raise PermissionError('Immutable prechild invocation required')
    if data.get('job')!=job or data.get('source_manifest_sha256')!=permit.manifest_sha256 or data.get('execution_approval_sha256')!=permit.approval_sha256:
        raise PermissionError('Specific invocation/source/approval mismatch')
    if data.get('available_ram_before_bytes',0)<2*1024**3:raise PermissionError('Missing prechild RAM gate')
    if data.get('numba_threads')!=permit.numba_threads or data.get('blas_threads')!=permit.blas_threads:raise PermissionError('Invocation backend mismatch')
    if Path(data['executable']).resolve()!=Path(sys.executable).resolve() or data['argv']!=sys.argv:
        raise PermissionError('Actual executable/argv differs from sealed invocation')
    spec=Path(data['argv'][data['argv'].index('--job-spec')+1]).resolve()
    if not spec.is_relative_to(STAGE.resolve()) or sha(spec)!=data['job_spec_sha256']:raise PermissionError('Job-spec source differs')
    if sha(Path(permit.approval_path))!=permit.approval_sha256:raise PermissionError('Execution approval changed after issue')
    return path,data

def _compact_support(s):
    def side(r):
        return {'count':r['count'],'normal_count':r['normal_count'],'subnormal_count':r['subnormal_count'],
            'min_amplitude_bits':f"{r['min_amplitude_bits']:016x}",'max_amplitude_bits':f"{r['max_amplitude_bits']:016x}",
            'negative_or_signed_support_area_native':r['native_area'],'B_area_native':r['native_Barea']}
    return {'raw_min_bits':f"{s['raw_min_bits']:016x}",'raw_max_bits':f"{s['raw_max_bits']:016x}",
        'raw_negative_count':s['raw_negative_count'],'raw_negative_normal_count':s['raw_negative_normal_count'],
        'raw_negative_subnormal_count':s['raw_negative_subnormal_count'],'raw_negative_zero_count':s['raw_negative_zero_count'],
        'Ncells':s['Ncells'],'m':s['operation_path_m'],'negative':side(s['negative']),'positive':side(s['positive'])}

def call_record(name,count,start,step,extra):
    b=extra['fast_artifact_bounds'];n=b['states']['input_c0']['Ncells']
    return {'case':name,'global_step_index':count,'start_time_s':start,'step_s':step,
        'actual_midpoint_query_s':start+step/2,'actual_pressure_endpoint_query_s':start+step,
        'core_completed':True,'default_c11a_callback':True,'expected_completed_callback_count':2*n,
        'complete_domain_array_scans':3,'scalar_status_and_parallel_completion_passed':True,
        'state_supports':{k:_compact_support(v) for k,v in b['states'].items()},
        'E_supports':[_compact_support(v['support']) for v in b['reaction_defects']],
        'E_native_estimate':b['grouped_E_native_estimate'],
        'E_product_zero_lost_counts':[v['weighted_product_zero_lost_count'] for v in b['reaction_defects']],
        'E_product_subnormal_counts':[v['weighted_product_subnormal_count'] for v in b['reaction_defects']],
        'Gc_native_estimates':b['Gc_native_estimates'],'Gc_signed_metric':b['Gc_signed_metric'],
        'boundary_supports':{side:{k:v for k,v in b['boundary_ghost'][side].items() if k not in ('weight_interval','amount')}
            for side in ('inlet','outlet')},'raw_physical_step_R':extra['raw_physical_mass_residual'],
        'source_manifest_sha256':extra['source_manifest_sha256']}

def validate_new_reference(reference,job,config_hash,manifest_sha,starts,steps,np,physical_parameters):
    import importlib.metadata as md
    from .case_schema import REFERENCE_CASES,PHYSICAL_KEYS
    from .clock import PROFILE
    reference=Path(reference).resolve();summary=json.loads((reference/'summary.json').read_text())
    if summary.get('method_id')!=METHOD_ID or summary.get('source_manifest_sha256')!=manifest_sha:
        raise PermissionError('Historical/other-method reference forcing is forbidden')
    if summary.get('full15h_result') is not True or summary.get('all_call_guards_passed') is not True or summary.get('phase')!='reference' or set(summary['cases'])!=set(REFERENCE_CASES):
        raise PermissionError('Complete guarded fresh same-method BVI reference required')
    if summary['level']!=job['level'] or summary['parameters']['dt']!=job['dt_s'] or summary['reference_config_sha256']!=config_hash:
        raise PermissionError('Reference grid/clock/config differs')
    if summary['runtime']['threads']!=str(job['numba_threads']) or summary['runtime']['blas_threads']!=str(job['blas_threads']):raise PermissionError('Reference backend differs')
    if Path(summary['runtime']['executable']).resolve()!=Path(sys.executable).resolve() or summary['runtime']['packages']!={k:md.version(k) for k in ('numpy','scipy','numba','llvmlite')}:
        raise PermissionError('Reference executable/numerical packages differ')
    if summary['parameters']['duration']!=54000. or summary['temporal_schedule']!=PROFILE:raise PermissionError('Reference horizon/profile differs')
    for key in PHYSICAL_KEYS:
        if summary['parameters'][key]!=physical_parameters[key]:raise PermissionError('Reference physical parameter '+key)
    with np.load(reference/'forcing.npz') as z:forcing={k:z[k].copy() for k in z.files}
    if not np.array_equal(forcing['start_time_s'],starts) or not np.array_equal(forcing['step_s'],steps):raise PermissionError('Fresh reference actual clock differs')
    for key in ('J_B','J_V','J_I','cb_B','cb_V','cb_I'):
        if forcing[key].shape!=starts.shape or not np.isfinite(forcing[key]).all():raise PermissionError('Incomplete forcing '+key)
    for name in ('forcing.npz','flow_snapshots.npz'):
        if sha(reference/name)!=summary['data_hashes'][name]:raise PermissionError('Reference file changed: '+name)
    return forcing,{'summary.json':sha(reference/'summary.json'),'forcing.npz':sha(reference/'forcing.npz'),'flow_snapshots.npz':sha(reference/'flow_snapshots.npz')}

def _run_approved(job,permit,invocation_path):
    # This is deliberately BEFORE imports/constructors/output. A preflight
    # permit cannot enter the actual-model producer, even on a small grid.
    if permit.role not in ('actual_model_pilot','full_campaign'):raise PermissionError('Actual-model producer requires a later specific execution role')
    require_actual_context(permit,job)
    invocation_path,invocation_data=validate_invocation(invocation_path,permit,job)
    spec_path=Path(invocation_data['argv'][invocation_data['argv'].index('--job-spec')+1]).resolve()
    dynamic_inputs={str(invocation_path):sha(invocation_path),str(spec_path):sha(spec_path),permit.approval_path:permit.approval_sha256}
    for name,digest in json.loads(Path(permit.approval_path).read_text()).get('sealed_inputs',{}).items():
        dynamic_inputs[str((STAGE/name).resolve())]=digest
    manifest,manifest_sha=verified_source()
    if manifest_sha!=permit.manifest_sha256:raise PermissionError('Source changed after approval')
    from dataclasses import asdict,replace
    import gzip,importlib.metadata as md
    import numpy as np
    from .clock import make_schedule,PROFILE
    from .case_schema import REFERENCE_CASES,CONTROL_CASES,validate_cases,source_value,definition,compatible_metadata
    from .kinetic_parameters import parameters_with_controls
    from .campaign_ledger import CaseLedger
    from .transaction import advance_case
    from .failure_evidence import HydraulicQueryContext,CaseCallContext,collect_failure
    from .fast_artifacts import record_tree,exact,Interval
    from .transport_control import EVENT_NAMES
    # Local immutable libraries are imported only after actual execution gates.
    legacy=HERE/'base/legacy';sys.path.insert(0,str(legacy))
    for name in ('blocked_solver','reference_solver','blocked_transport','blocked_base','pressure_implicit','floating_point','worker_floating_point'):
        if name in sys.modules and not Path(sys.modules[name].__file__).resolve().is_relative_to(legacy.resolve()):
            raise PermissionError('Foreign cached physical library: '+name)
    from blocked_solver import Model,coordinates,full
    from reference_solver import Parameters
    from pressure_implicit import Pressure
    from floating_point import flush_subnormals
    from worker_floating_point import worker_subnormals
    import blocked_transport as hydraulics
    from .base.storage_transport import hydraulic_content_metrics
    from .steady_reference import steady
    wall_start=time.perf_counter();phase=job['phase'];names=validate_cases(phase,job['cases'])
    if os.environ.get('NUMBA_NUM_THREADS')!=str(permit.numba_threads) or os.environ.get('OPENBLAS_NUM_THREADS')!='2':raise PermissionError('Actual backend differs')
    from numba import get_num_threads
    if get_num_threads()!=permit.numba_threads:raise PermissionError('Actual Numba worker count differs before Model construction')
    output=(STAGE/job['output_relative_to_stage']).resolve()
    if not output.is_relative_to(STAGE.resolve()) or output.exists():raise FileExistsError('New isolated output required: '+str(output))
    config_path=STAGE/'reference_config.json';config=json.loads(config_path.read_text());config_hash=sha(config_path)
    dynamic_inputs[str(config_path.resolve())]=config_hash
    policy=json.loads((HERE/'physical_policy.json').read_text())
    if config['Dref_m2_s']!=policy['Dref_m2_s'] or config['inlet_width_m']!=.04:raise PermissionError('Prespecified physical scalar changed')
    p=replace(Parameters(),L=64.,dx=.003125/2**job['level'],dy=.0025/2**job['level'],dt=job['dt_s'],duration=54000.,inlet_mode='fixed_width')
    if p.inlet_width!=.04 or p.p_ambient!=1e5:raise PermissionError('Inlet/ambient physical parameters changed')
    starts,steps,events=make_schedule(p.dt,54000.,18000.);ends=starts+steps;stop=float(job['stop_time_s'])
    if not np.any(ends==stop):raise PermissionError('Pilot stop is not an actual predeclared shared-clock endpoint')
    events=sorted(set(v for v in events if v<=stop)|{stop})
    x,y=coordinates(p.L,job['level'])
    if (len(x)-2,len(y)-2)!=permit.expected_shape:raise PermissionError('Approved geometry size differs')
    forcing=None;reference_sources={};reference=None;Fnorm={}
    if phase=='controls':
        reference=(STAGE/job['reference_relative_to_stage']).resolve()
        forcing,reference_sources=validate_new_reference(reference,job,config_hash,manifest_sha,starts,steps,np,asdict(p))
        mid=starts+steps/2
        for name,phi in (('F1',.001),('F2',.0005)):
            numerator=float(np.sum(steps*forcing['J_B']));denominator=float(np.sum(steps*forcing['J_B']*(-np.expm1(-phi*mid))))
            if min(numerator,denominator)<=0:raise ValueError('Infeasible prespecified shaped loading')
            Fnorm[name]=numerator/denominator
    output.mkdir(parents=True)
    write_json(output/'invocation_and_source_receipt.json',{'job':job,'source_manifest_sha256':manifest_sha,
        'execution_approval_sha256':permit.approval_sha256,'invocation_sha256':sha(invocation_path),
        'reference_config_sha256':config_hash,'reference_sources':reference_sources,'method_id':METHOD_ID,
        'physical_policy':policy,'source_shaped_flux_normalizations':dict(Fnorm),'all_fields_unobserved_until_constructed':True})
    model=None;pressure=None;states={};ledgers={};histories={n:[] for n in names};snapshots={n:{} for n in names};flow={}
    case_starts={n:[] for n in names};case_steps={n:[] for n in names};new_forcing={k:[] for k in ('J_B','J_V','J_I','cb_B','cb_V','cb_I')}
    t=0.;completed=0;current_case=None;commit_phase='before_model';last_history=-1e20;event_index=0;last_log=time.perf_counter()
    q0=qm=q1=B0=Bh=B1=wx=wy0=wy1=None
    query_context=HydraulicQueryContext();case_context=None

    def source_at(n,time,side='right'):
        return source_value(n,time,p.c_inlet,ledgers[n].maxima['last_cb'],side)

    def save_outputs(final=False):
        common=dict(x=x,y=y,volume_x=model.vx,volume_y=model.vy,inlet_fraction=model.f)
        np.savez_compressed(output/'flow_snapshots.npz',**common,**flow)
        if steady_data is not None:np.savez_compressed(output/'steady_fields.npz',**common,**{k:steady_data[k] for k in ('q_ss','wx','wy','B_ss')})
        for n in names:
            np.savez_compressed(output/(n+'_snapshots.npz'),**common,**snapshots[n])
            np.savetxt(output/(n+'_history.csv'),np.asarray(histories[n]),delimiter=',',comments='',header=','.join(HISTORY_NAMES))
        np.savez_compressed(output/'transport_clock.npz',start_time_s=starts[:completed],step_s=steps[:completed],
            midpoint_query_s=starts[:completed]+steps[:completed]/2,pressure_end_query_s=ends[:completed])
        np.savez_compressed(output/'case_accepted_clocks.npz',**{n+'_start_s':np.asarray(case_starts[n]) for n in names},
            **{n+'_step_s':np.asarray(case_steps[n]) for n in names})
        if phase=='reference':np.savez_compressed(output/'forcing.npz',start_time_s=starts[:completed],step_s=steps[:completed],
            **{k:np.asarray(v[:completed]) for k,v in new_forcing.items()})
        write_json(output/'artifact_ledger.json',{n:ledgers[n].record(True) for n in names})
        if final:
            if verified_source()[1]!=manifest_sha:raise RuntimeError('Production source changed')
            for path,digest in dynamic_inputs.items():
                if sha(Path(path))!=digest:raise RuntimeError('Pinned runtime input changed: '+path)

    def checkpoint():
        label=str(round(t));data={'time_s':np.array(t),'completed_steps':np.array(completed),'pressure_q':q0}
        for n in names:
            l=ledgers[n];data.update({n+'_state':states[n],n+'_cumulative':l.cumulative,n+'_gross':l.gross,
                n+'_boundary':l.boundary,n+'_event_totals':l.events,n+'_event_quadrature':l.event_quadratures})
        np.savez_compressed(output/('checkpoint_'+label+'.npz'),**data)
        write_json(output/('checkpoint_'+label+'.json'),{'time_s':t,'steps':completed,'source_manifest_sha256':manifest_sha,
            'cases':{n:ledgers[n].record(True) for n in names},'resume_authorized':False})
        save_outputs()

    def record(force=False):
        nonlocal last_history,event_index,last_log,current_case,commit_phase,case_context
        event=event_index<len(events) and abs(t-events[event_index])<1e-7
        sample=1. if t<=800 or 18000<=t<=18800 else 8.
        due=force or event or t-last_history>=sample-1e-8
        if time.perf_counter()-last_log>=30:
            print(f'{output.name}: {t/3600:.4f}/{stop/3600:g}h',flush=True);last_log=time.perf_counter()
        if not due:return
        commit_phase='recording';current_case=None;case_context=None
        B=p.porosity+p.storage*q0
        wnow=p.storage*hydraulics.flux(q0,model.pxa,model.pxb,0,p.p_inlet-p.p_ambient)
        if event:
            key=str(round(t));flow[key+'_p']=full(q0,model.f,p.p_inlet-p.p_ambient)+p.p_ambient
            flow[key+'_wx']=wnow.copy();flow[key+'_wy']=p.storage*hydraulics.flux(q0,model.pya,model.pyb,1);flow[key+'_B']=B.copy()
            for n in names:
                current_case=n
                for tag,value in zip(('c','ca','cp'),states[n]):snapshots[n][key+'_'+tag]=value.copy()
                side='left' if n in ('U','UP') and abs(t-18000)<1e-7 else 'right'
                snapshots[n][key+'_cb']=np.array(source_at(n,t,side));snapshots[n][key+'_a_boundary']=np.array(ledgers[n].boundary[0])
                snapshots[n][key+'_cp_boundary']=np.array(ledgers[n].boundary[1]);snapshots[n][key+'_side']=np.array('pre_switch' if side=='left' else 'regular')
            event_index+=1
        if t>last_history+1e-8:
            jy=int(np.argmin(abs(y[1:-1]-.4)))
            for n in names:
                current_case=n
                l=ledgers[n];z=l.cumulative;g=l.gross;m=l.maxima;c,a,b=states[n]
                H=steady_data['B_ss'] if n in ('S','SM') else B
                aq,ac,pa=[float(np.sum(vol*v)) for v in (H*c,a,b)];mass=aq+ac+pa;loss=float(z[8]+z[9]+z[10]);R=mass-l.initial_mass-z[1]+loss
                wc=steady_data['wx'] if n in ('S','SM') else wnow
                qi=float(np.dot(model.vy,wc[0]));qo=float(np.dot(model.vy,wc[-1]));at=lambda v,xx:float(np.interp(xx,x[1:-1],v[:,jy]))
                histories[n].append([t,mass,aq,ac,pa,z[2],z[3],loss,z[8],z[9],z[10],z[4],z[5],*g,z[4]+z[5],z[12],z[13],qi,qo,
                    m['last_cb'],m['last_J'],m['last_target'],m['positive_moment'],z[25],R,at(c,.05),at(a,.05),at(b,.05),at(c,.5),at(c,1.),at(c,2.),
                    z[15],z[16],z[17],m['last_match']])
                if len(histories[n][-1])!=len(HISTORY_NAMES):raise RuntimeError('History schema mismatch')
                m['mass']=max(m['mass'],abs(R))
            last_history=t
        current_case=None

    trace_stream=None
    try:
        # FIRST actual constructors in this module, behind all runtime gates.
        model=Model(p,x,y,all_cases=False)
        shape=model.q.shape;vol=model.vx[:,None]*model.vy[None,:];q0=np.zeros(shape)
        query_context.observe('q_initial',q0,0.,'Actual newly initialized pressure field')
        DxI=np.full_like(model.Dx[0],config['Dref_m2_s']);DyI=np.full_like(model.Dy[0],config['Dref_m2_s'])
        states={n:np.zeros((3,*shape)) for n in names};ledgers={n:CaseLedger() for n in names}
        params={n:parameters_with_controls(model.r,kd=config['passive_desorption_kd_s_inv'] if n in ('P','UP') else 0.,adsorbed_decay=n!='A0') for n in names}
        pressure=Pressure(model,54000.,rtol=1e-8,atol=1e-7)
        steady_data=steady(model,operator=pressure.op,check_sparse=False) if any(n in ('S','SM') for n in names) else None
        trace_stream=gzip.open(output/'all_call_checks.jsonl.gz','wt',encoding='utf-8');record(True)
        with worker_subnormals() as worker_fp,flush_subnormals() as main_fp:
            write_json(output/'floating_point_runtime.json',{'worker':worker_fp,'main':main_fp,'scope':'Original main/worker FTZ controls during actual steps; restored on exit'})
            for count,(start,step) in enumerate(zip(starts,steps)):
                if t>=stop:break
                if abs(t-start)>1e-8:raise ValueError('Actual shared clock drift')
                current_case=None;case_context=None;commit_phase='hydraulic_queries'
                qm=q1=B0=Bh=B1=wx=wy0=wy1=None
                query_context.begin(t,float(step),q0)
                delta=float(step/2);tm=float(t+delta)
                query_context.request('q_mid',tm);qm=pressure.at(tm)
                query_context.observe('q_mid',qm,tm,'Actual returned pressure midpoint query')
                query_context.request('q_end',float(t+step));q1=pressure.at(float(t+step))
                query_context.observe('q_end',q1,float(t+step),'Actual returned pressure endpoint query')
                query_context.phase='hydraulic_flux_construction';commit_phase='hydraulic_flux_construction'
                wx=p.storage*hydraulics.flux(qm,model.pxa,model.pxb,0,p.p_inlet-p.p_ambient)
                query_context.observe('wx_mid',wx,tm,'Actual transient midpoint X-face flux')
                wy0=p.storage*hydraulics.flux(q0,model.pya,model.pyb,1)
                query_context.observe('wy_start',wy0,t,'Actual transient start Y-face flux')
                wy1=p.storage*hydraulics.flux(q1,model.pya,model.pyb,1)
                query_context.observe('wy_end',wy1,float(t+step),'Actual transient end Y-face flux')
                B0=p.porosity+p.storage*q0
                query_context.observe('B_start',B0,t,'Actual transient start content')
                Bh=p.porosity+p.storage*qm
                query_context.observe('B_half',Bh,tm,'Actual transient half content')
                B1=p.porosity+p.storage*q1
                query_context.observe('B_end',B1,float(t+step),'Actual transient end content')
                query_context.phase='hydraulics_available'
                for n in names:
                    current_case=n;case_context=None;commit_phase='case_input_selection';ss=n in ('S','SM');variable=n in ('V','VM','VMI')
                    dx,dy=(DxI,DyI) if n=='I' else (model.Dx[int(variable)],model.Dy[int(variable)])
                    b0,bh,b1=(steady_data['B_ss'],)*3 if ss else (B0,Bh,B1)
                    wxn,wyn0,wyn1=(steady_data['wx'],steady_data['wy'],steady_data['wy']) if ss else (wx,wy0,wy1)
                    target=None
                    if n in ('VM','SM'):target=float(forcing['J_B'][count])
                    elif n=='VMI':target=float(forcing['J_I'][count])
                    elif n in ('F1','F2'):target=float(Fnorm[n]*(-np.expm1(-(.001 if n=='F1' else .0005)*tm))*forcing['J_B'][count])
                    cb=source_at(n,tm)
                    flow_args=(wxn,wyn0,wyn1,dx,dy,model.hx,model.hy,model.vx,model.vy,model.f,delta,cb,params[n],b0,bh,b1)
                    meta=compatible_metadata(n,Fnorm)
                    case_context=CaseCallContext(n,t,float(step),float(cb),target,meta['hydraulic_mode'],meta['dispersion'],flow_args)
                    commit_phase='trial'
                    accepted=advance_case(states[n],ledgers[n],flow_args,name=n,start=t,step=float(step),target=target,execution=permit)
                    case_context.status='accepted_transaction_before_caller_commit'
                    encoded=json.dumps(clean(call_record(n,count,t,float(step),accepted.extras)))+'\n'
                    # Only a fully accepted operator+postcheck trial commits.
                    states[n]=accepted.state;ledgers[n]=accepted.ledger;commit_phase='committed'
                    case_context.status='committed'
                    case_starts[n].append(float(start));case_steps[n].append(float(step))
                    if phase=='reference':new_forcing['J_'+n].append(float(accepted.extras['inlet_net_rate']));new_forcing['cb_'+n].append(float(accepted.inlet))
                    trace_stream.write(encoded);commit_phase='recorded'
                current_case=None;case_context=None;commit_phase='global_pressure_commit'
                q0=q1.copy();t=float(t+step);completed=count+1
                for boundary in (800.,18000.,18160.):
                    if abs(t-boundary)<1e-7:t=boundary
                record()
                if abs(t-18000)<1e-7 or abs(t-36000)<1e-7:checkpoint()
        record(True);trace_stream.close();trace_stream=None;save_outputs(True)
        results={};final_gates={};full=t==54000. and all(l.accepted_steps==completed for l in ledgers.values())
        complete_case_set=set(names)==set(REFERENCE_CASES if phase=='reference' else CONTROL_CASES)
        for n in names:
            current_case=n;commit_phase='final_validation'
            l=ledgers[n];z=l.cumulative;g=l.gross;m=l.maxima;last=histories[n][-1];S=l.campaign_scale()
            gate=l.artifacts.final_gates(S,t);final_gates[n]=record_tree(gate,True)
            mass_ok=m['mass']==0. if S==0 else m['mass']/S<1e-9
            if not mass_ok or not gate['all_caps_passed']:raise ValueError('Final raw physical mass/artifact criterion failed: '+n)
            c,a,b=states[n]
            results[n]=dict(inventory=last[1],dissolved_inventory=last[2],active_inventory=last[3],passive_inventory=last[4],
                cumulative_in=float(z[2]),cumulative_out=float(z[3]),active_degraded=float(z[8]),passive_degraded=float(z[9]),aqueous_degraded=float(z[10]),
                inlet_advective=float(z[4]),inlet_dispersive=float(z[5]),inlet_gross_input=float(g[0]),inlet_gross_output=float(g[1]),
                outlet_gross_output=float(g[2]),outlet_gross_input=float(g[3]),signed_inlet_amount=float(z[4]+z[5]),
                water_in=float(z[12]),water_out=float(z[13]),hydraulic_L1_defect=float(z[15]),hydraulic_signed_defect=float(z[16]),hydraulic_content_change=float(z[17]),
                max_mass_residual=m['mass'],relative_max_mass_residual=m['mass']/S if S else 0.,max_half_step_residual=m['half_mass'],
                max_hydraulic_compatibility_rate=m['hyd_rate'],min_c=float(c.min()),max_c=float(c.max()),max_ca=float(a.max()),max_cp=float(b.max()),
                cb_min=m['cb_min'],cb_max=m['cb_max'],positive_mean_entry_time_s=m['positive_moment']/g[0] if g[0] else None,
                signed_inlet_first_moment=float(z[25]),positive_mean_entry_time_scope='Positive inlet influx only; excludes backflux and is not residence time',
                max_matching_relative_rate_error=m['matching'],max_matching_absolute_rate_error=m['matching_absolute'],
                target_inlet_amount=m['target_amount'],actual_matched_inlet_amount=m['actual_matched_amount'],
                event_totals=dict(zip(EVENT_NAMES,l.events.tolist())),event_endpoint_quadratures=dict(zip(EVENT_NAMES[:-1],l.event_quadratures[:-1].tolist())),
                reaction_parameters=params[n].tolist(),definition=definition(n),artifact_gates=final_gates[n],
                clean_water_positive_boundary_native=l.clean_water_positive_boundary_native,
                clean_water_ghost_interval=l.clean_water_ghost_interval.record(True),clean_water_physical_new_loading_claimed=False,
                complete_array_domain_scans=3*l.accepted_steps,expected_completed_callbacks=2*shape[0]*shape[1]*l.accepted_steps,
                **compatible_metadata(n,Fnorm))
        write_json(output/'artifact_final_gates.json',final_gates)
        hashes={p.name:sha(p) for p in output.iterdir() if p.suffix in ('.npz','.csv','.gz','.json') and p.name!='summary.json'}
        summary=dict(status='complete guarded numerical production; independent convergence/accuracy audit still required',
            method_id=METHOD_ID,phase=phase,cases=results,parameters=asdict(p),level=job['level'],steps=completed,snapshot_times_s=events,
            full15h_result=full,all_call_guards_passed=True,production_outcomes_independently_accepted=False,
            complete_phase_case_set=complete_case_set,
            source_manifest_sha256=manifest_sha,default_scalar_sha256=manifest['default_scalar_sha256'],source_directory_relative_to_stage=HERE.relative_to(STAGE).as_posix(),
            reference_config_sha256=config_hash,reference_sources=reference_sources,reference_path_relative_to_stage=reference.relative_to(STAGE).as_posix() if reference else None,
            temporal_schedule=PROFILE,source_shaped_flux_normalizations=dict(Fnorm),actual_clock_sha256=sha(output/'transport_clock.npz'),data_hashes=hashes,
            pressure_stats=pressure.stats,steady_stats=steady_data['stats'] if steady_data else None,mesh_nodes=[len(x),len(y)],
            effective_inlet_width=float(np.dot(model.f,model.vy)),Dref_interpretation=policy['Dref_interpretation'],
            runtime=dict(python=sys.version,executable=sys.executable,threads=str(permit.numba_threads),blas_threads=str(permit.blas_threads),
                packages={k:md.version(k) for k in ('numpy','scipy','numba','llvmlite')}),elapsed_seconds=time.perf_counter()-wall_start,
            actual_execution_approval_sha256=permit.approval_sha256,actual_execution_role=permit.role,
            concentration_scale='One common dimensionless reference; adsorbed amounts per reference bulk volume',
            actual_fp_context_sha256=sha(output/'floating_point_runtime.json'),
            kinetic_event_scope='Endpoint proxies, not exact event counts or continuous sticking duration')
        write_json(output/'summary.json',summary);print(json.dumps({'completed':str(output),'full15h_result':full}),flush=True)
        return summary
    except BaseException as exc:
        if trace_stream is not None:
            try:trace_stream.close()
            except BaseException:pass
        arrays,scope,failure_metadata=collect_failure(exc,query_context,case_context)
        for n in states:
            arrays[n+'_last_committed_state']=states[n]
            arrays[n+'_last_committed_cumulative']=ledgers[n].cumulative
            arrays[n+'_last_committed_gross']=ledgers[n].gross
        try:
            if arrays:np.savez_compressed(output/'failure_fields.npz',**arrays)
            write_json(output/'failure.json',dict(status='failed or stopped; retained',full15h_result=False,accepted_result=False,
                exception=repr(exc),traceback=traceback.format_exc(),case=current_case,commit_phase=commit_phase,global_time_s=t,global_completed_steps=completed,
                case_accepted_counts={n:l.accepted_steps for n,l in ledgers.items()},case_accepted_end_times={n:l.accepted_end_time for n,l in ledgers.items()},
                case_ledgers={n:l.record(True) for n,l in ledgers.items()},field_scope=scope,
                state_arrays_unobserved_if_missing=True,source_manifest_sha256=manifest_sha,execution_approval_sha256=permit.approval_sha256,
                pinned_runtime_inputs=dynamic_inputs,actual_failure_context=record_tree(failure_metadata,True)))
        except BaseException as capture_error:
            print('Failure capture itself failed: '+repr(capture_error),file=sys.stderr,flush=True)
        raise

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--schema',action='store_true')
    p.add_argument('--job-spec');p.add_argument('--execution-approval');p.add_argument('--invocation');a=p.parse_args(argv)
    if a.schema:
        print((HERE/'output_schema.json').read_text());return 0
    if not(a.job_spec and a.execution_approval and a.invocation):raise PermissionError('Source preparation is not actual-model execution approval')
    requested=json.loads(Path(a.job_spec).read_text());permit=issue_job(a.execution_approval,requested)
    return _run_approved(requested,permit,a.invocation)

if __name__=='__main__':main()
