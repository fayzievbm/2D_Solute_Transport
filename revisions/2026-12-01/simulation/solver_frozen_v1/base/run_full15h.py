"""Matched diagnostic runs for kinetic completion and mobile-water storage.

These are staged reviewer-revision calculations, not final manuscript figures.
All output directories must be new. Legacy modules are isolated local copies.
"""
from pathlib import Path
from dataclasses import replace, asdict
import os, sys, argparse, json, time, hashlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'legacy'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('NUMBA_NUM_THREADS', '4')
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT.parent / 'numba_cache'))
Path(os.environ['NUMBA_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
import numpy as np
from blocked_solver import Model, coordinates, full
from reference_solver import Parameters
from pressure_implicit import Pressure
from corrected_solver import startup_steps
from floating_point import flush_subnormals
from worker_floating_point import worker_subnormals
import blocked_transport as legacy_transport
from reaction_kernels import reaction_original, reaction_completed
from storage_transport import advance_transport, METRIC_NAMES


def run(output, level=0, dt=4., duration=54000., modes="legacy_fixed,completed_fixed,completed_mobile"):
    selected_modes = modes.split(",")
    assert selected_modes and all(v in ("legacy_fixed","completed_fixed","completed_mobile") for v in selected_modes)
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new output directory')
    output.mkdir(parents=True)
    p = replace(Parameters(), L=64., dx=.003125/2**level,
                dy=.0025/2**level, dt=dt, duration=duration,
                inlet_mode='fixed_width')
    x, y = coordinates(p.L, level)
    reference = Model(p, x, y, all_cases=False)
    pressure = Pressure(reference, duration, rtol=1e-8, atol=1e-7)
    names = [f'{mode}_{dispersion}' for mode in
             selected_modes
             for dispersion in ('constant', 'variable')]
    shape = reference.q.shape
    states = {name: np.zeros((3, *shape)) for name in names}
    cumulative = {name: np.zeros(len(METRIC_NAMES)) for name in names}
    max_residual = dict.fromkeys(names, 0.)
    max_half_residual = dict.fromkeys(names, 0.)
    max_content_defect = dict.fromkeys(names, 0.)
    histories = {name: [] for name in names}
    snapshots = {name: {} for name in names}
    flow = {}
    volume = reference.vx[:, None] * reference.vy[None, :]
    const_content = np.full(shape, p.porosity)
    q0 = np.zeros(shape)
    t, count, last_history = 0., 0, -1e20
    events = sorted(set([v for v in (0.,1800.,3600.,7200.,18000.,54000.)
                         if v <= duration] + [duration]))
    event_index = 0
    last_metrics = {}
    start = last_log = time.perf_counter()

    def record(force=False):
        nonlocal last_history, event_index, last_log
        is_event = event_index < len(events) and abs(t-events[event_index]) < 1e-7
        if is_event:
            key = str(round(t))
            flow[key+'_p'] = full(q0,reference.f,p.p_inlet-p.p_ambient)+p.p_ambient
            flow[key+'_wx'] = p.storage*legacy_transport.flux(q0,reference.pxa,reference.pxb,0,p.p_inlet-p.p_ambient)
            flow[key+'_wy'] = p.storage*legacy_transport.flux(q0,reference.pya,reference.pyb,1)
            for name in names:
                for index, phase in enumerate(('c','ca','cp')):
                    snapshots[name][key+'_'+phase] = states[name][index].copy()
                snapshots[name][key+'_B'] = (p.porosity+p.storage*q0 if 'mobile' in name else const_content).copy()
            event_index += 1
        if force or is_event or t-last_history >= (1. if t <= 800 else 8.)-1e-8:
            for name in names:
                z = cumulative[name]
                content = p.porosity+p.storage*q0 if 'mobile' in name else const_content
                c,a,b = states[name]
                mass = float(np.sum(volume*(content*c+a+b)))
                loss = z[8]+z[9]+z[10]
                histories[name].append([t,mass,z[2],z[3],loss,z[4],z[5],z[8],z[9],z[10],z[12],z[13],z[25],mass-z[1]+loss])
            last_history = t
        now = time.perf_counter()
        if now-last_log >= 20:
            print(f'{output.name}: {t/3600:.4f}/{duration/3600:g} h; elapsed {now-start:.1f} s',flush=True)
            last_log = now

    record(True)
    schedule, growth = startup_steps(dt, initial=1e-4*(dt/4))
    with worker_subnormals(), flush_subnormals():
        while t < duration-1e-8:
            step = float(schedule[count]) if count < len(schedule) and t < 800-1e-7 else dt
            step = min(step,duration-t)
            if event_index < len(events):
                step = min(step,events[event_index]-t)
            delta = step/2
            qm = pressure.at(t+delta)
            q1 = pressure.at(t+step)
            wx = p.storage*legacy_transport.flux(qm,reference.pxa,reference.pxb,0,p.p_inlet-p.p_ambient)
            wy0 = p.storage*legacy_transport.flux(q0,reference.pya,reference.pyb,1)
            wy1 = p.storage*legacy_transport.flux(q1,reference.pya,reference.pyb,1)
            mobile_B0=p.porosity+p.storage*q0
            mobile_Bh=p.porosity+p.storage*qm
            mobile_B1=p.porosity+p.storage*q1
            for name in names:
                index = int(name.endswith('variable'))
                mobile = 'mobile' in name
                B0 = mobile_B0 if mobile else const_content
                Bh = mobile_Bh if mobile else const_content
                B1 = mobile_B1 if mobile else const_content
                reaction = reaction_original if name.startswith('legacy') else reaction_completed
                metrics = advance_transport(*states[name],wx,wy0,wy1,
                    reference.Dx[index],reference.Dy[index],reference.hx,reference.hy,
                    reference.vx,reference.vy,reference.f,delta,p.c_inlet,reference.r,
                    B0,Bh,B1,reaction,start_time=t)
                cumulative[name] += metrics.sum(axis=0)
                z = cumulative[name]
                mass = float(metrics[-1,0])  # Independent NumPy verification remains at saved histories/snapshots and in the final audit.
                max_residual[name] = max(max_residual[name],abs(mass-z[1]+z[8]+z[9]+z[10]))
                max_half_residual[name] = max(max_half_residual[name],float(abs(metrics[:,21]).max()))
                max_content_defect[name] = max(max_content_defect[name],float(metrics[:,14].max()))
                last_metrics[name] = metrics[-1]
            q0 = q1.copy()
            t += step
            count += 1
            if abs(t-800) < 1e-7:t=800.
            record()
        record(True)
    common = dict(x=x,y=y,volume_x=reference.vx,volume_y=reference.vy,inlet_fraction=reference.f)
    np.savez_compressed(output/'flow_snapshots.npz',**common,**flow)
    result = {}
    for name in names:
        np.savez_compressed(output/(name+'_snapshots.npz'),**common,**snapshots[name])
        rows = histories[name]
        if len(rows)>1 and rows[-1][0]==rows[-2][0]:rows.pop()
        np.savetxt(output/(name+'_history.csv'),rows,delimiter=',',comments='',header=
            'time_s,inventory,cumulative_in,cumulative_out,cumulative_degradation,inlet_advective,inlet_dispersive,active_degraded,passive_degraded,aqueous_degraded,water_in,water_out,inlet_first_moment,residual')
        z = cumulative[name]
        last = rows[-1]
        result[name] = dict(inventory=last[1],cumulative_in=z[2],cumulative_out=z[3],
            active_degraded=z[8],passive_degraded=z[9],aqueous_degraded=z[10],
            inlet_advective=z[4],inlet_dispersive=z[5],water_in=z[12],water_out=z[13],
            mean_input_time_s=z[25]/z[2],max_mass_residual=max_residual[name],
            relative_max_mass_residual=max_residual[name]/z[2],max_half_step_residual=max_half_residual[name],
            min_final_c=float(states[name][0].min()),max_final_c=float(states[name][0].max()),
            maximum_content_compatibility_defect_rate=max_content_defect[name],
            integrated_abs_content_compatibility_defect=z[15])
        assert result[name]['relative_max_mass_residual'] < 1e-8
        assert abs(z[4]+z[5]-z[2]) < 1e-12
    summary = dict(status='full-duration kinetic and storage comparison; acceptance assessed separately',parameters=asdict(p),
        snapshot_layout='c, ca, cp, B contain INTERIOR nodes only; x,y include boundaries; use x[1:-1],y[1:-1] for plotting. No adsorbed inlet reservoirs are evolved by this diagnostic runner.',
        snapshot_time_keys='Physical time in seconds, not time divided by dt. Flow pressure includes boundary nodes; Darcy velocities are face fields.',
        level=level,steps=count,cases=result,elapsed_seconds=time.perf_counter()-start,
        modes=selected_modes,mesh_nodes=[len(x),len(y)],
        runtime_threads=dict(numba=os.environ.get('NUMBA_NUM_THREADS'),blas=os.environ.get('OPENBLAS_NUM_THREADS')),
        storage_definition='B=theta0+Sp*(p-p0); reference theta0 retained in dispersion',
        kinetic_definition='completed active: event-resolved attracting-threshold completion; passive unchanged explicit',
        source_hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.py')},
        pressure_stats=pressure.stats, implementation="fused solute bookkeeping with separate NumPy hydraulic diagnostics; see DIAGNOSTIC_CORRECTION.txt")
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'completed':str(output),'elapsed_seconds':summary['elapsed_seconds'],'cases':result}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--level',type=int,default=0)
    parser.add_argument('--dt',type=float,default=4.)
    parser.add_argument('--duration',type=float,default=54000.)
    parser.add_argument('--modes',default='legacy_fixed,completed_fixed,completed_mobile')
    args = parser.parse_args()
    run(args.output,args.level,args.dt,args.duration,args.modes)
