"""Controlled mechanistic comparisons; new output directories only.

Run reference B/V/I first. Controls consume its exact per-step signed inlet
rates; no interpolated sparse history is used to claim loading equivalence.
"""
from pathlib import Path
from dataclasses import asdict, replace
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'base/legacy'))
os.environ.setdefault('NUMBA_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('NUMBA_CACHE_DIR',str(STAGE/'nc'))
Path(os.environ['NUMBA_CACHE_DIR']).mkdir(parents=True,exist_ok=True)
import numpy as np
from blocked_solver import Model, coordinates, full
from reference_solver import Parameters
from pressure_implicit import Pressure
from corrected_solver import startup_steps
from floating_point import flush_subnormals
from worker_floating_point import worker_subnormals
import blocked_transport as hydraulics
from base.storage_transport import hydraulic_content_metrics, METRIC_NAMES
from reaction_controls import reaction_controls, parameters_with_controls
from steady_reference import steady
from transport_control import advance_control

REFERENCE_CASES=('B','V','I')
CONTROL_CASES=('VM','VMI','S','SM','A0','P','E1','E2','U','UP','F1','F2')
FIXED_TIMES=(0.,1800.,3600.,7200.,18000.,18360.,21600.,36000.,54000.)
HISTORY_NAMES=(
    'time_s','inventory','dissolved_inventory','active_inventory','passive_inventory',
    'cumulative_in','cumulative_out','cumulative_degradation','active_degraded',
    'passive_degraded','aqueous_degraded','inlet_advective','inlet_dispersive',
    'inlet_gross_input','inlet_gross_output','outlet_gross_output','outlet_gross_input',
    'signed_inlet_amount','water_in','water_out','water_inlet_rate_at_time',
    'water_outlet_rate_at_time','last_applied_inlet_c','last_applied_inlet_net_rate',
    'last_target_inlet_rate','positive_inlet_first_moment','signed_inlet_first_moment',
    'residual','c_at_005_mid','ca_at_005_mid','cp_at_005_mid',
    'c_at_05_mid','c_at_1_mid','c_at_2_mid','hydraulic_L1_defect',
    'hydraulic_signed_defect','hydraulic_content_change','last_matching_rate_residual')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def source_hashes():
    return {p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*.py')}


def make_schedule(dt,duration,switch):
    if dt<=0 or duration<=0 or switch<=0:raise ValueError('Positive clock inputs required')
    startup,_=startup_steps(dt,initial=1e-4*(dt/4))
    restart,_=startup_steps(dt,end=40.,initial=1e-4*(dt/4))
    events=sorted(set(v for v in (*FIXED_TIMES,duration,switch) if 0<=v<=duration))
    t=0.;count=0;local_count=0;epoch=0.;ramp_end=800.;index=1;starts=[];steps=[]
    while t<duration-1e-8:
        if abs(t-switch)<1e-7 and epoch!=switch:
            t=switch;epoch=switch;ramp_end=40.;local_count=0
        family=restart if epoch else startup
        step=float(family[local_count]) if local_count<len(family) and t-epoch<ramp_end-1e-7 else dt
        step=min(step,duration-t)
        if t<epoch+ramp_end-1e-7:step=min(step,epoch+ramp_end-t)
        if index<len(events):step=min(step,events[index]-t)
        if step<=0:raise ValueError('Invalid event clock')
        starts.append(t);steps.append(step)
        t+=step;count+=1;local_count+=1
        if abs(t-epoch-ramp_end)<1e-7:t=epoch+ramp_end
        if index<len(events) and abs(t-events[index])<1e-7:index+=1
    return np.asarray(starts),np.asarray(steps),events


def run(output,phase='reference',reference_path=None,level=0,dt=2.,duration=54000.,
        selected=None,switch=None):
    function_wall_start=time.perf_counter()
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    cfg_path=STAGE/'reference_config.json'
    config=json.loads(cfg_path.read_text(encoding='utf-8'))
    config_hash_start=sha(cfg_path)
    switch=float(config['washout_switch_time_s'] if switch is None else switch)
    names=list(selected or (REFERENCE_CASES if phase=='reference' else CONTROL_CASES))
    allowed=REFERENCE_CASES if phase=='reference' else CONTROL_CASES
    if not names or len(names)!=len(set(names)) or any(n not in allowed for n in names):raise ValueError(names)
    p=replace(Parameters(),L=64.,dx=.003125/2**level,dy=.0025/2**level,dt=dt,
              duration=duration,inlet_mode='fixed_width')
    x,y=coordinates(p.L,level)
    model=Model(p,x,y,all_cases=False)
    pressure=Pressure(model,duration,rtol=1e-8,atol=1e-7)
    steady_data=steady(model,operator=pressure.op,check_sparse=False) if any(n in ('S','SM') for n in names) else None
    starts,steps,events=make_schedule(dt,duration,switch)
    physical_names=('L','H','storage','porosity','inlet_width','c_inlet','p_ambient','p_inlet',
                    'permeability_x','permeability_y','viscosity','D_x','D_y','D0','omega_D',
                    'capacity_a','capacity_p','transition_a','transition_p','beta_ar','beta_aa',
                    'beta_ad','beta_p0','lambda_c','lambda_a','lambda_p')
    reference_summary=None;forcing=None;reference_sources={}
    if phase=='controls':
        if reference_path is None:raise ValueError('Controls require the complete same-clock reference')
        reference_path=Path(reference_path).resolve()
        reference_summary=json.loads((reference_path/'summary.json').read_text())
        if reference_summary['phase']!='reference' or set(reference_summary['cases'])!=set(REFERENCE_CASES):
            raise ValueError('Reference B/V/I campaign is incomplete')
        for key in physical_names:
            if reference_summary['parameters'][key]!=asdict(p)[key]:raise ValueError('Reference parameter '+key)
        if reference_summary['level']!=level or reference_summary['parameters']['dt']!=dt or reference_summary['parameters']['duration']!=duration:
            raise ValueError('Reference resolution/clock differs')
        if reference_summary['reference_config_sha256']!=sha(cfg_path):raise ValueError('Reference normalization changed')
        with np.load(reference_path/'forcing.npz') as z:forcing={k:z[k].copy() for k in z.files}
        if not np.array_equal(forcing['start_time_s'],starts) or not np.array_equal(forcing['step_s'],steps):
            raise ValueError('Actual reference stage clock differs')
        for key in ('J_B','J_V','J_I','cb_B','cb_V','cb_I'):
            if key not in forcing or forcing[key].shape!=starts.shape or not np.isfinite(forcing[key]).all():
                raise ValueError('Invalid reference forcing '+key)
        for name in ('summary.json','forcing.npz','flow_snapshots.npz'):
            reference_sources[name]=sha(reference_path/name)
            if name!='summary.json' and reference_sources[name]!=reference_summary['data_hashes'][name]:
                raise ValueError('Reference data changed: '+name)
        Fnorm={}
        tm=starts+steps/2
        for name,phi in (('F1',.001),('F2',.0005)):
            numerator=float(np.sum(steps*forcing['J_B']))
            denominator=float(np.sum(steps*forcing['J_B']*(-np.expm1(-phi*tm))))
            if min(numerator,denominator)<=0:raise ValueError('Infeasible shaped loading normalization')
            Fnorm[name]=numerator/denominator
    else:Fnorm={}
    shape=model.q.shape;vol=model.vx[:,None]*model.vy[None,:]
    DxI=np.full_like(model.Dx[0],config['Dref_m2_s'])
    DyI=np.full_like(model.Dy[0],config['Dref_m2_s'])
    states={n:np.zeros((3,*shape)) for n in names}
    params={n:parameters_with_controls(model.r,kd=config['passive_desorption_kd_s_inv'] if n in ('P','UP') else 0.,
                                     adsorbed_decay=n!='A0') for n in names}
    cumulative={n:np.zeros(len(METRIC_NAMES)) for n in names}
    gross={n:np.zeros(4) for n in names}
    boundaries={n:np.zeros(2) for n in names}
    event_totals={n:None for n in names};event_quadrature={n:None for n in names}
    histories={n:[] for n in names};snapshots={n:{} for n in names};flow={}
    maxima={n:dict(mass=0.,half_mass=0.,matching=0.,matching_absolute=0.,
                   cb_min=np.inf,cb_max=-np.inf,hyd_rate=0.,positive_moment=0.,
                   target_amount=0.,actual_matched_amount=0.,last_cb=0.,last_J=0.,last_target=np.nan,last_match=0.) for n in names}
    last_metrics={n:None for n in names};event_names=None
    new_forcing={k:[] for k in ('J_B','J_V','J_I','cb_B','cb_V','cb_I')}
    transient_q=np.zeros(shape)
    source_before=source_hashes()
    output.mkdir(parents=True)
    (output/'source_receipt_start.json').write_text(json.dumps(source_before,indent=2),encoding='utf-8')
    wall_start=time.perf_counter();last_log=wall_start;last_history=-1e20;event_index=0;t=0.;completed=0

    def inlet_at(n,time,side='right'):
        if n in ('VM','VMI','SM','F1','F2'):return maxima[n]['last_cb']
        if n in ('E1','E2'):return p.c_inlet*(-np.expm1(-(.001 if n=='E1' else .0005)*time))
        if n in ('U','UP') and (time>switch+1e-8 or (abs(time-switch)<1e-8 and side!='left')):return 0.
        return p.c_inlet

    def water_rates(wx):
        return float(np.dot(model.vy,wx[0])),float(np.dot(model.vy,wx[-1]))

    def dump_checkpoint(time_value):
        label=str(round(time_value))
        arrays={'time_s':np.array(time_value),'completed_steps':np.array(completed),'pressure_q':transient_q}
        for n in names:
            arrays[n+'_state']=states[n];arrays[n+'_cumulative']=cumulative[n]
            arrays[n+'_gross']=gross[n];arrays[n+'_boundary']=boundaries[n]
            if event_totals[n] is not None:
                arrays[n+'_event_totals']=event_totals[n];arrays[n+'_event_quadrature']=event_quadrature[n]
        np.savez_compressed(output/('checkpoint_'+label+'.npz'),**arrays)
        (output/('checkpoint_'+label+'.json')).write_text(json.dumps(dict(
            time_s=time_value,steps=completed,maxima=maxima,source_hashes=source_before,
            note='Recovery state only. Any restart must replay/verify the pressure clock and restore all histories; no approximate restart is claimed'),indent=2),encoding='utf-8')
        save_outputs(final=False)

    def record(force=False):
        nonlocal last_history,event_index,last_log
        is_event=event_index<len(events) and abs(t-events[event_index])<1e-7
        sample_interval=1. if t<=800 or switch<=t<=switch+800 else 8.
        due=force or is_event or t-last_history >= sample_interval-1e-8
        now=time.perf_counter()
        if now-last_log>=30:
            print(f'{output.name}: {t/3600:.4f}/{duration/3600:g} h; elapsed {now-wall_start:.1f}s',flush=True)
            last_log=now
        if not due:return
        B=p.porosity+p.storage*transient_q
        wxnow=p.storage*hydraulics.flux(transient_q,model.pxa,model.pxb,0,p.p_inlet-p.p_ambient)
        wy_now=None
        Q,Qout=water_rates(wxnow)
        if is_event:
            key=str(round(t))
            flow[key+'_p']=full(transient_q,model.f,p.p_inlet-p.p_ambient)+p.p_ambient
            flow[key+'_wx']=wxnow.copy()
            wy_now=p.storage*hydraulics.flux(transient_q,model.pya,model.pyb,1)
            flow[key+'_wy']=wy_now;flow[key+'_B']=B.copy()
            for n in names:
                for index,tag in enumerate(('c','ca','cp')):snapshots[n][key+'_'+tag]=states[n][index].copy()
                side='left' if n in ('U','UP') and abs(t-switch)<1e-7 else 'right'
                snapshots[n][key+'_cb']=np.array(inlet_at(n,t,side))
                snapshots[n][key+'_a_boundary']=np.array(boundaries[n][0])
                snapshots[n][key+'_cp_boundary']=np.array(boundaries[n][1])
                snapshots[n][key+'_side']=np.array('pre_switch' if side=='left' else 'regular')
            event_index+=1
        if due and t>last_history+1e-8:
            for n in names:
                H=steady_data['B_ss'] if n in ('S','SM') else B
                c,a,b=states[n];z=cumulative[n];g=gross[n];m=maxima[n]
                aq,ac,pa=[float(np.sum(vol*v)) for v in (H*c,a,b)]
                mass=aq+ac+pa;loss=float(z[8]+z[9]+z[10]);R=mass-z[1]+loss
                wx_case=steady_data['wx'] if n in ('S','SM') else wxnow
                qi,qo=water_rates(wx_case)
                jy=int(np.argmin(abs(y[1:-1]-.4)))
                at=lambda v,xx:float(np.interp(xx,x[1:-1],v[:,jy]))
                histories[n].append([t,mass,aq,ac,pa,z[2],z[3],loss,z[8],z[9],z[10],z[4],z[5],
                    *g,z[4]+z[5],z[12],z[13],qi,qo,m['last_cb'],m['last_J'],m['last_target'],
                    m['positive_moment'],z[25],R,at(c,.05),at(a,.05),at(b,.05),at(c,.5),at(c,1.),at(c,2.),z[15],z[16],z[17],m['last_match']])
                assert len(histories[n][-1])==len(HISTORY_NAMES)
                m['mass']=max(m['mass'],abs(R))
            last_history=t

    def save_outputs(final):
        common=dict(x=x,y=y,volume_x=model.vx,volume_y=model.vy,inlet_fraction=model.f)
        if steady_data is not None:
            static={key:steady_data[key] for key in ('q_ss','wx','wy','B_ss')}
            np.savez_compressed(output/'steady_fields.npz',**common,**static)
        np.savez_compressed(output/'flow_snapshots.npz',**common,**flow)
        for n in names:
            np.savez_compressed(output/(n+'_snapshots.npz'),**common,**snapshots[n])
            np.savetxt(output/(n+'_history.csv'),np.asarray(histories[n]),delimiter=',',comments='',header=','.join(HISTORY_NAMES))
        if phase=='reference':
            np.savez_compressed(output/'forcing.npz',start_time_s=starts[:completed],step_s=steps[:completed],
                                **{key:np.asarray(value) for key,value in new_forcing.items()})
        if final:
            after=source_hashes()
            if after!=source_before:raise RuntimeError('Frozen production source changed during run')

    record(True)
    with worker_subnormals(),flush_subnormals():
        for count,(start,step) in enumerate(zip(starts,steps)):
            if abs(t-start)>1e-8:raise ValueError('Clock drift')
            delta=float(step/2);tm=float(t+delta)
            qm=pressure.at(tm);q1=pressure.at(float(t+step))
            wx=p.storage*hydraulics.flux(qm,model.pxa,model.pxb,0,p.p_inlet-p.p_ambient)
            wy0=p.storage*hydraulics.flux(transient_q,model.pya,model.pyb,1)
            wy1=p.storage*hydraulics.flux(q1,model.pya,model.pyb,1)
            B0=p.porosity+p.storage*transient_q;Bh=p.porosity+p.storage*qm;B1=p.porosity+p.storage*q1
            hyd=hydraulic_content_metrics(B0,Bh,B1,wx,wy0,wy1,model.vx,model.vy,delta)
            if steady_data is not None:
                Hs=steady_data['B_ss'];ws=steady_data['wx'];ys=steady_data['wy']
                hyd_s=hydraulic_content_metrics(Hs,Hs,Hs,ws,ys,ys,model.vx,model.vy,delta)
            for n in names:
                issteady=n in ('S','SM');var=n in ('V','VM','VMI')
                dx,dy=(DxI,DyI) if n=='I' else (model.Dx[int(var)],model.Dy[int(var)])
                b0,bh,b1=(Hs,Hs,Hs) if issteady else (B0,Bh,B1)
                wxn,wyn0,wyn1=(ws,ys,ys) if issteady else (wx,wy0,wy1)
                target=None
                if n in ('VM','SM'):target=float(forcing['J_B'][count])
                elif n=='VMI':target=float(forcing['J_I'][count])
                elif n in ('F1','F2'):
                    phi=.001 if n=='F1' else .0005
                    target=float(Fnorm[n]*(-np.expm1(-phi*tm))*forcing['J_B'][count])
                cb=inlet_at(n,tm)
                met,cb,extra=advance_control(*states[n],wxn,wyn0,wyn1,dx,dy,model.hx,model.hy,
                    model.vx,model.vy,model.f,delta,cb,params[n],b0,bh,b1,reaction_controls,
                    start_time=t,target_inlet_rate=target,hydraulic_metrics=hyd_s if issteady else hyd)
                cumulative[n]+=met.sum(axis=0)
                gg=np.asarray(extra['stage_gross_boundary']);gross[n]+=gg.sum(axis=0)
                ee=np.asarray(extra['stage_events'])
                if event_totals[n] is None:
                    event_names=list(extra['event_names']);event_totals[n]=np.zeros(ee.shape[1]);event_quadrature[n]=np.zeros(ee.shape[1])
                event_totals[n]+=ee.sum(axis=0);event_quadrature[n]+=delta*ee.sum(axis=0)
                z=cumulative[n];m=maxima[n];last_metrics[n]=met[-1].copy()
                m['last_cb']=float(cb);m['last_J']=float(extra['inlet_net_rate'])
                m['last_target']=float(target) if target is not None else np.nan
                m['last_match']=float(extra['target_inlet_rate_residual']) if target is not None else 0.
                m['cb_min']=min(m['cb_min'],cb);m['cb_max']=max(m['cb_max'],cb)
                m['positive_moment']+=float(gg[:,0].sum())*tm
                m['half_mass']=max(m['half_mass'],float(abs(met[:,21]).max()))
                m['hyd_rate']=max(m['hyd_rate'],float(met[:,14].max()))
                mass=float(met[-1,0]);loss=float(z[8]+z[9]+z[10])
                m['mass']=max(m['mass'],abs(mass-z[1]+loss))
                if target is not None:
                    m['target_amount']+=float(step*target);m['actual_matched_amount']+=float(met[:,4:6].sum())
                    m['matching_absolute']=max(m['matching_absolute'],abs(m['last_match']))
                    m['matching']=max(m['matching'],abs(m['last_match'])/max(abs(target),1e-30))
                    if abs(m['last_match'])>1e-12*max(abs(target),1e-12)+1e-20:raise ValueError('Stage loading mismatch')
                for unused in range(2):
                    an,bn,*_=reaction_controls(cb,float(boundaries[n][0]),float(boundaries[n][1]),delta,params[n])
                    boundaries[n][:]=(an,bn)
                if phase=='reference':
                    new_forcing['J_'+n].append(float(extra['inlet_net_rate']))
                    new_forcing['cb_'+n].append(float(cb))
            transient_q=q1.copy();t=float(t+step);completed=count+1
            for boundary in (800.,switch,switch+40.):
                if abs(t-boundary)<1e-7:t=boundary
            record()
            if abs(t-switch)<1e-7 or abs(t-36000)<1e-7:dump_checkpoint(t)
    record(True);save_outputs(final=True)
    if sha(cfg_path)!=config_hash_start:raise RuntimeError('Frozen reference configuration changed')
    results={}
    for n in names:
        z=cumulative[n];m=maxima[n];last=histories[n][-1]
        g=gross[n];c,a,b=states[n]
        if abs(g[0]+g[3]-z[2])>1e-12 or abs(g[1]+g[2]-z[3])>1e-12:raise ValueError('Gross ledger reconciliation')
        if abs(g[0]-g[1]-z[4]-z[5])>1e-12:raise ValueError('Inlet ledger reconciliation')
        if m['mass']/max(z[2],1e-300)>=1e-9:raise ValueError('Solute balance failed')
        results[n]=dict(inventory=last[1],dissolved_inventory=last[2],active_inventory=last[3],passive_inventory=last[4],
            cumulative_in=float(z[2]),cumulative_out=float(z[3]),active_degraded=float(z[8]),
            passive_degraded=float(z[9]),aqueous_degraded=float(z[10]),inlet_advective=float(z[4]),
            inlet_dispersive=float(z[5]),inlet_gross_input=float(g[0]),inlet_gross_output=float(g[1]),
            outlet_gross_output=float(g[2]),outlet_gross_input=float(g[3]),signed_inlet_amount=float(z[4]+z[5]),
            water_in=float(z[12]),water_out=float(z[13]),hydraulic_L1_defect=float(z[15]),
            hydraulic_signed_defect=float(z[16]),hydraulic_content_change=float(z[17]),
            max_mass_residual=m['mass'],relative_max_mass_residual=m['mass']/z[2],max_half_step_residual=m['half_mass'],
            max_hydraulic_compatibility_rate=m['hyd_rate'],min_c=float(c.min()),max_c=float(c.max()),
            max_ca=float(a.max()),max_cp=float(b.max()),cb_min=m['cb_min'],cb_max=m['cb_max'],
            positive_mean_entry_time_s=m['positive_moment']/g[0],signed_inlet_first_moment=float(z[25]),
            positive_mean_entry_time_scope='positive inlet influx only; excludes signed washout/backflux and is not a residence time',
            max_matching_relative_rate_error=m['matching'],max_matching_absolute_rate_error=m['matching_absolute'],
            target_inlet_amount=m['target_amount'],actual_matched_inlet_amount=m['actual_matched_amount'],
            event_totals=dict(zip(event_names,event_totals[n].tolist())),
            event_endpoint_quadratures=dict(zip(event_names[:-1],event_quadrature[n][:-1].tolist())),
            hydraulic_mode='steady' if n in ('S','SM') else 'transient',
            dispersion='variable_scalar' if n in ('V','VM','VMI') else 'constant_isotropic' if n=='I' else 'constant_anisotropic',
            reaction_parameters=params[n].tolist(),source={'kind':'matched_stage_net' if n in ('VM','VMI','SM') else
                'equal_final_shaped_net' if n in ('F1','F2') else 'exponential_concentration' if n in ('E1','E2') else
                'clean_water_washout' if n in ('U','UP') else 'constant_concentration',
                'matched_reference':'I' if n=='VMI' else 'B' if n in ('VM','SM','F1','F2') else None,
                'phi_s_inv':.001 if n in ('E1','F1') else .0005 if n in ('E2','F2') else None,
                'shaped_flux_normalization':Fnorm.get(n), 'switch_time_s':switch if n in ('U','UP') else None})
    data_hashes={path.name:sha(path) for path in output.iterdir()
                 if path.suffix in ('.npz','.csv') and not path.name.startswith('checkpoint_')}
    summary=dict(status='completed controls; independent convergence/physics audit required',phase=phase,
        parameters=asdict(p),level=level,steps=completed,snapshot_times_s=events,cases=results,
        source_hashes=source_before,source_directory_relative_to_stage=HERE.relative_to(STAGE).as_posix(),
        reference_config_sha256=config_hash_start,reference_sources=reference_sources,
        data_hashes=data_hashes,
        reference_directory=str(reference_path) if reference_path is not None else None,
        reference_path_relative_to_stage=reference_path.relative_to(STAGE).as_posix() if reference_path is not None and reference_path.is_relative_to(STAGE) else None,
        pressure_stats=pressure.stats,steady_stats=steady_data['stats'] if steady_data is not None else None,
        mesh_nodes=[len(x),len(y)],effective_inlet_width=float(np.dot(model.f,model.vy)),
        temporal_schedule=dict(initial_startup_s=800.,post_switch_startup_s=40.,
            first_step_formula='1e-4*(dt/4)',growth_formula='1+dt/startup_duration',
            scope='Same refined clock in every reference/control case; physical source jumps unsmoothed'),
        snapshot_layout='c,ca,cp INTERIOR only; coordinates include boundaries. Shared transient B and pressure/face fields in flow_snapshots; steady B_ss/wx/wy in steady_fields. Scalar cb/a_boundary/cp_boundary are zero-storage algebraic boundary values.',
        switch_snapshot_convention='At source switch time, U/UP snapshots store the pre-switch left limit cb=c0; interior stocks continuous. Later snapshots use clean-water cb=0.',
        concentration_scale='one common dimensionless reference; adsorbed variables per reference bulk volume; integrated solute quantities m2 on that scale',
        kinetic_event_scope='endpoint proxies, not exact local event counts or continuous sticking duration',
        runtime=dict(python=sys.version,executable=sys.executable,threads=os.environ['NUMBA_NUM_THREADS'],blas_threads=os.environ['OPENBLAS_NUM_THREADS'],
                     packages={n:md.version(n) for n in ('numpy','scipy','numba','llvmlite')}),elapsed_seconds=time.perf_counter()-wall_start)
    summary['total_wall_seconds_including_initialization']=time.perf_counter()-function_wall_start
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(dict(completed=str(output),phase=phase,cases=names,steps=completed,elapsed_seconds=summary['elapsed_seconds'],
                          maximum_mass_residual=max(v['relative_max_mass_residual'] for v in results.values())),indent=2),flush=True)
    return summary


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--output',required=True);a.add_argument('--phase',choices=('reference','controls'),default='reference')
    a.add_argument('--reference');a.add_argument('--level',type=int,default=0);a.add_argument('--dt',type=float,default=2.)
    a.add_argument('--duration',type=float,default=54000.);a.add_argument('--cases');a.add_argument('--switch-time',type=float)
    args=a.parse_args()
    run(args.output,args.phase,args.reference,args.level,args.dt,args.duration,
        args.cases.split(',') if args.cases else None,args.switch_time)
