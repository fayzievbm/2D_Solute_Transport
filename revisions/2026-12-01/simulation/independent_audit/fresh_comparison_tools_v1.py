"""Fresh-source-only physical comparisons/accounting; no legacy acceptor reuse."""
from pathlib import Path
from contextlib import contextmanager
from fractions import Fraction as F
import hashlib,json
import numpy as np
from comparison_tools import (compare_snapshots,compare_histories,observation_grid,
    full_field,interpolate,field_metrics,TIMES,PHASES)
from audit_mechanisms import close

STAGE=Path(__file__).resolve().parents[1]
SOURCE_SHA='0261ea9ac9025875a4f7cc73babd4c6c6d3cdc007af76d67f136601c5a7a49af'
REFERENCE={'B','V','I'};CONTROLS={'VM','VMI','S','SM','A0','P','E1','E2','U','UP','F1','F2'}
PRIMARY_HISTORY=('inventory','cumulative_in','cumulative_degradation','c_at_005_mid','ca_at_005_mid','cp_at_005_mid')
INTEGRAL_NAMES=('inventory','cumulative_in','cumulative_degradation','dissolved_inventory','active_inventory','passive_inventory')
PAIRS={'V_minus_B':('V','B'),'I_minus_B':('I','B'),'V_minus_I':('V','I'),
 'VM_minus_B':('VM','B'),'VMI_minus_I':('VMI','I'),'S_minus_B':('S','B'),'SM_minus_B':('SM','B'),
 'A0_minus_B':('A0','B'),'P_minus_B':('P','B'),'E1_minus_B':('E1','B'),'E2_minus_B':('E2','B'),
 'F1_minus_B':('F1','B'),'F2_minus_B':('F2','B'),'U_minus_B':('U','B'),'UP_minus_U':('UP','U'),'UP_minus_P':('UP','P')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def identical(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()

class FreshRun:
    def __init__(self,audit_path,expected_source_sha=SOURCE_SHA):
        self.audit_path=Path(audit_path).resolve();self.audit=read(self.audit_path)
        assert self.audit['passed'] is True and self.audit['full15h_result'] is True
        assert self.audit['method_id']=='adi_kinetic_extension_v1' and self.audit['source_manifest_sha256']==expected_source_sha
        for key in ('all_call_domain_and_completion_passed','raw_physical_mass_passed','artifact_caps_passed'):assert self.audit[key] is True
        self.path=STAGE/self.audit['run_relative_to_stage'];self.seals=dict(self.audit['sealed_files'])
        self.seals[self.audit_path.relative_to(STAGE).as_posix()]=sha(self.audit_path)
        for name,digest in self.audit['source_hashes'].items():
            path=self.path/name;assert sha(path)==digest,str(path)
            self.seals[path.relative_to(STAGE).as_posix()]=digest
        self.summary=read(self.path/'summary.json');self.p=self.summary['parameters'];self.level=self.summary['level']
        assert self.summary['method_id']=='adi_kinetic_extension_v1' and self.summary['source_manifest_sha256']==expected_source_sha
        self.runmap={n:self for n in self.summary['cases']};self.reference=self.path
    def history(self,name):return np.atleast_1d(np.genfromtxt(self.path/(name+'_history.csv'),delimiter=',',names=True))
    def snapshot(self,name):return np.load(self.path/(name+'_snapshots.npz'))
    def case(self,name):return self.summary['cases'][name]

class FreshDataset:
    def __init__(self,reference,controls,complete=True):
        groups=list(controls) if isinstance(controls,(list,tuple)) else [controls]
        assert groups and set(reference.summary['cases'])==REFERENCE and reference.summary['phase']=='reference'
        self.ref=reference;self.ctrl=groups[0];self.reference=reference.path;self.controls=groups[0].path
        self.p=reference.p;self.level=reference.level;self.runmap={n:reference for n in REFERENCE};self.seals=dict(reference.seals)
        seen=set()
        for control in groups:
            current=set(control.summary['cases'])
            assert current and current<=CONTROLS and not seen&current and control.summary['phase']=='controls';seen|=current
            assert reference.p==control.p and reference.level==control.level
            assert control.summary['reference_path_relative_to_stage']==reference.path.relative_to(STAGE).as_posix()
            for key in ('threads','blas_threads','executable','packages'):assert reference.summary['runtime'][key]==control.summary['runtime'][key]
            for file in ('summary.json','forcing.npz','flow_snapshots.npz'):assert control.summary['reference_sources'][file]==sha(reference.path/file)
            with np.load(reference.path/'flow_snapshots.npz') as a,np.load(control.path/'flow_snapshots.npz') as b:
                assert set(a.files)==set(b.files) and all(identical(a[k],b[k]) for k in a.files),'Independent transport-dependent hydraulic trajectory'
            self.runmap.update({n:control for n in current});self.seals.update(control.seals)
        if complete:assert seen==CONTROLS
        for n in seen-{'S','SM'}:
            for key in ('water_in','water_out','hydraulic_L1_defect','hydraulic_signed_defect','hydraulic_content_change','max_hydraulic_compatibility_rate'):
                assert self.case(n)[key]==self.case('B')[key],(n,key)
    def case(self,name):return self.runmap[name].summary['cases'][name]
    def snapshot(self,name):return self.runmap[name].snapshot(name)
    def history(self,name):return self.runmap[name].history(name)

def compare_cases(coarse,fine,names,kind):
    """Original frozen ROI/point/integral/history thresholds, no legacy case set."""
    assert kind in ('spatial','temporal')
    rows={}
    for name in names:
        with coarse.snapshot(name) as a,fine.snapshot(name) as b:row=compare_snapshots(a,b)
        ca,fi=coarse.history(name),fine.history(name);row['histories']=compare_histories(ca,fi)
        row['maximum_primary_history_difference_over_peak']=max(row['histories'][k]['difference_over_fine_peak'] for k in PRIMARY_HISTORY)
        row['final_integrals']={}
        for key in INTEGRAL_NAMES:
            a,b=float(ca[key][-1]),float(fi[key][-1])
            change=abs(a-b)/abs(b) if b else (0. if a==b else float('inf'))
            row['final_integrals'][key]={'coarse':a,'fine':b,'relative_change':change}
        row['maximum_integral_change']=max(v['relative_change'] for v in row['final_integrals'].values())
        row['passed']=(row['maximum_relative_L2']<.01 and row['maximum_integral_change']<.02 and row['maximum_point_difference_over_peak']<.02) if kind=='spatial' else (row['maximum_relative_L2']<.002 and row['maximum_primary_history_difference_over_peak']<.002)
        row['field_support_m']={'x_interval':[0.,4.],'y_interval':[0.,.8],'weighting':'fine cell volume clipped at x=4m'}
        rows[name]=row
    return {'kind':kind,'cases':rows,'passed':all(v['passed'] for v in rows.values()),
      'maximum_relative_L2':max(v['maximum_relative_L2'] for v in rows.values()),
      'maximum_integral_change':max(v['maximum_integral_change'] for v in rows.values()),
      'maximum_point_difference_over_peak':max(v['maximum_point_difference_over_peak'] for v in rows.values()),
      'maximum_primary_history_difference_over_peak':max(v['maximum_primary_history_difference_over_peak'] for v in rows.values())}

def compare_pressure(coarse,fine):
    rows={}
    with np.load(coarse.reference/'flow_snapshots.npz') as a,np.load(fine.reference/'flow_snapshots.npz') as b:
        chosen,xx,yy,weight=observation_grid(b)
        for t in TIMES:
            av=interpolate(a[f'{t}_p']-coarse.p['p_ambient'],a['x'],a['y'],xx,yy)
            bv=(b[f'{t}_p'][1:-1,1:-1]-fine.p['p_ambient'])[chosen]
            num=float(np.sum(weight*(av-bv)**2));den=float(np.sum(weight*bv**2))
            rows[str(t)]={'relative_L2':float(np.sqrt(num/den)) if den else (0. if num==0 else float('inf')),
              'maximum_absolute_difference_Pa':float(np.max(abs(av-bv)))}
    return {'fields':rows,'maximum_relative_L2':max(v['relative_L2'] for v in rows.values()),'gauge_not_absolute_pressure':True,'field_support_x_m':[0.,4.]}

def compare_steady(coarse,fine):
    with np.load(coarse.controls/'steady_fields.npz') as a,np.load(fine.controls/'steady_fields.npz') as b:
        af=full_field(a['q_ss'],a['inlet_fraction'],coarse.p['p_inlet']-coarse.p['p_ambient'])
        _,xx,yy,weight=observation_grid(b);av=interpolate(af,a['x'],a['y'],xx,yy)
        chosen,_,_,_=observation_grid(b);bv=b['q_ss'][chosen]
        regional=field_metrics(av,bv,a['x'],a['y'],xx,yy,weight)
        avfull=interpolate(af,a['x'],a['y'],b['x'][1:-1],b['y'][1:-1]);w=b['volume_x'][:,None]*b['volume_y'][None,:]
        diagnostic=float(np.sqrt(np.sum(w*(avfull-b['q_ss'])**2)/np.sum(w*b['q_ss']**2)))
        q={}
        for label,index in (('inlet',0),('outlet',-1)):
            qa=float(np.dot(a['wx'][index],a['volume_y']));qb=float(np.dot(b['wx'][index],b['volume_y']))
            q[label]={'coarse':qa,'fine':qb,'relative_change':abs(qa-qb)/abs(qb) if qb else (0. if qa==0 else float('inf'))}
        equal={k:identical(a[k],b[k]) for k in ('x','y','volume_x','volume_y','inlet_fraction','q_ss','B_ss','wx','wy')}
    return {'q_ss_regional':regional,'full_domain_q_ss_relative_L2_diagnostic':diagnostic,'discharge':q,
      'maximum_discharge_relative_change':max(v['relative_change'] for v in q.values()),'bitwise_equal_fields':equal,'all_fields_bitwise_equal':all(equal.values())}

def controlled_accounting(dataset):
    """Integrated control design, canonical water, physical fates; not full CBC replay."""
    rs,cs=dataset.ref.summary,dataset.ctrl.summary
    with np.load(dataset.reference/'forcing.npz') as z:forcing={k:z[k].copy() for k in z.files}
    h,starts=forcing['step_s'],forcing['start_time_s'];mid=starts+h/2;rows={}
    config=read(STAGE/'reference_config.json')
    for name in sorted(REFERENCE|CONTROLS):
        case=dataset.case(name);r=np.array(case['reaction_parameters']);assert len(r)==14
        assert r[13]==(config['passive_desorption_kd_s_inv'] if name in ('P','UP') else 0.)
        assert np.all(r[11:13]==0) if name=='A0' else np.all(r[11:13]==[dataset.p['lambda_a'],dataset.p['lambda_p']])
        source=case['source'];row={'source_kind':source['kind'],'all_step_applied_CBC_observed_in_trace':False,
          'all_step_range_and_matching_source_enforced':True}
        target=None
        if name in ('VM','SM'):target=forcing['J_B']
        elif name=='VMI':target=forcing['J_I']
        elif name in ('F1','F2'):
            phi=.001 if name=='F1' else .0005;baseline=float(np.sum(h*forcing['J_B']));den=float(np.sum(h*forcing['J_B']*(-np.expm1(-phi*mid))))
            K=baseline/den;close(case['source']['shaped_flux_normalization'],K,atol=1e-14,label='fresh shaped normalization')
            target=K*(-np.expm1(-phi*mid))*forcing['J_B']
            close(float(np.sum(h*target)),baseline,atol=1e-12,rtol=1e-10,label='equal final fresh signed net input')
            row['normalization']=K;row['equal_final_net_reference']='B'
        if target is not None:
            amount=float(np.sum(h*target));moment=float(np.sum(h*target*mid))
            for key in ('signed_inlet_amount','target_inlet_amount','actual_matched_inlet_amount'):close(case[key],amount,atol=1e-12,rtol=1e-10,label=name+'/'+key)
            close(case['signed_inlet_first_moment'],moment,atol=1e-10,rtol=1e-10,label=name+'/firstmoment')
            worst=1e-12*max(float(np.max(abs(target))),1e-12)+1e-20
            assert case['max_matching_absolute_rate_error']<=worst
            row.update(target_net_amount=amount,target_signed_first_moment=moment,target_mean_net_entry_time_s=moment/amount,
              observed_max_matching_absolute_rate_residual=case['max_matching_absolute_rate_error'],
              individual_step_matching_scope='Reviewed producer enforces every step; independent totals/moment/range checks here, no unarchived full CBC/target replay')
        else:
            expected=dataset.p['c_inlet']*(-np.expm1(-(.001 if name=='E1' else .0005)*mid)) if name in ('E1','E2') else np.where(mid>18000.,0.,dataset.p['c_inlet']) if name in ('U','UP') else np.full_like(mid,dataset.p['c_inlet'])
            close(case['cb_min'],float(expected.min()),atol=1e-14,label=name+'/prescribed source minimum')
            close(case['cb_max'],float(expected.max()),atol=1e-14,label=name+'/prescribed source maximum')
            row['prescribed_CBC_formula_range_verified']=[float(expected.min()),float(expected.max())]
        I=case['cumulative_in'];assert I>0
        row['physical_fate_fractions_of_actual_gross_positive_input']={
          'dissolved':case['dissolved_inventory']/I,'active':case['active_inventory']/I,'passive':case['passive_inventory']/I,
          'active_degradation':case['active_degraded']/I,'passive_degradation':case['passive_degraded']/I,
          'signed_aqueous_degradation':case['aqueous_degraded']/I,'exported_gross':case['cumulative_out']/I}
        row['physical_fate_fraction_sum']=sum(row['physical_fate_fractions_of_actual_gross_positive_input'].values())
        assert abs(row['physical_fate_fraction_sum']-1)<1e-9
        row['gross_and_net_entry_are_distinct']=True;row['prespecified_Dref_not_fresh_equal_mean_control']=name in ('I','VMI')
        rows[name]=row
    magnitude={}
    with np.load(dataset.reference/'flow_snapshots.npz') as flow:
        x,y=flow['x'][1:-1],flow['y'][1:-1]
        volume=flow['volume_x'][:,None]*flow['volume_y'][None,:];B=flow['54000_B']
        D=dataset.p['D0']*(1+np.exp(-dataset.p['omega_D']*x[:,None]))*(1+4*y[None,:]/dataset.p['H']*(1-y[None,:]/dataset.p['H']))
        for name in ('B','I'):
            with dataset.snapshot(name) as z:c=z['54000_c']
            mask=(x[:,None]<=4.)&(c/dataset.p['c_inlet']>=1e-4)
            weights=B*c*volume;selected=float(np.sum(weights[mask]));assert selected>0
            mean=float(np.sum((weights*D)[mask])/selected)
            magnitude[name]={'aqueous_weighted_variable_cell_D_m2_s':mean,'fixed_prespecified_Dref_m2_s':config['Dref_m2_s'],
              'fixed_Dref_minus_fresh_weighted_D_over_fresh_weighted_D':(config['Dref_m2_s']-mean)/mean,
              'selected_cells':int(mask.sum()),'selected_area_m2':float(np.sum(volume[mask])),
              'selected_dissolved_inventory':selected,'fraction_of_fresh_dissolved_inventory':selected/float(np.sum(weights)),
              'selected_D_min_m2_s':float(D[mask].min()),'selected_D_max_m2_s':float(D[mask].max()),
              'mask':'x<=4m and c/c0>=1e-4 at15h; weights=B*c*actual cell volume',
              'time_s':54000.,'diagnostic_only_no_parameter_retuning':True}
    return {'passed':True,'cases':rows,'CBC_scope':'Known prescribed formula/ranges and independent integrated net designs; per-step operator CBC/matching remains source-enforced, not independently archived/replayed',
      'dispersion_magnitude_diagnostics':magnitude,
      'water_background_source_independence_verified':True,'physical_signed_aqueous_loss_retained':True,'no_physical_calibration_or_global_error_bound':True}

def paired_native_quantities(case):
    """Exact compatible-summary inputs/order used by the publication adapter."""
    names=('dissolved_inventory','active_inventory','passive_inventory','inventory','active_degraded','passive_degraded',
      'aqueous_degraded','cumulative_in','signed_inlet_amount','inlet_gross_input','inlet_gross_output','outlet_gross_output','outlet_gross_input')
    q={k:float(case[k]) for k in names}
    q['adsorbed']=case['active_inventory']+case['passive_inventory']
    q['degraded']=sum(case[k] for k in ('aqueous_degraded','active_degraded','passive_degraded'))
    q['downstream_net_export']=case['outlet_gross_output']-case['outlet_gross_input']
    q.update(dissolved=q['dissolved_inventory'],active=q['active_inventory'],passive=q['passive_inventory'],stored=q['inventory'],
      gross_input=q['cumulative_in'],net_inlet_supply=q['signed_inlet_amount'],upstream_return=q['inlet_gross_output'])
    return q

def pairing_record(dataset,purpose,qualified,finer_verification_for=(),is_finer_comparison=False):
    """Derive a comparison identity from actual audited grid/source files."""
    with np.load(dataset.reference/'flow_snapshots.npz') as z:
        grid={key+'_array_sha256':hashlib.sha256(np.ascontiguousarray(z[key]).tobytes()).hexdigest()
          for key in ('x','y','volume_x','volume_y','inlet_fraction')}
        grid['mesh_nodes']=[len(z['x']),len(z['y'])]
    runs={run.path:run for run in dataset.runmap.values()}
    sources={run.summary['source_manifest_sha256'] for run in runs.values()};assert len(sources)==1
    clock={run.summary['temporal_schedule']['name'] for run in runs.values()};assert len(clock)==1
    return {'dataset':dataset,'purpose':purpose,'qualified':bool(qualified),'grid_id':grid,
      'level':dataset.level,'dt_s':dataset.p['dt'],'clock_profile':next(iter(clock)),
      'source_manifest_sha256':next(iter(sources)),'cases':sorted(dataset.runmap),
      'files':{k:v for run in runs.values() for k,v in run.seals.items()},
      'finer_verification_for':sorted(finer_verification_for),'is_finer_comparison':bool(is_finer_comparison)}

def paired_direction_assessment(records,required_finer_cases,production_id='L2_dt2'):
    """All qualified common-configuration pair evidence; unresolved is permitted.

    Each record has dataset plus metadata purpose/qualified/grid_id/level/dt_s/
    clock_profile/source_manifest_sha256/cases/files, and optionally a list
    finer_verification_for identifying independently qualified own-case finer
    evidence. This never mixes a partner from another configuration.
    """
    assert production_id in records and records[production_id]['qualified'] is True
    required=set(required_finer_cases);metadata={};pairs={}
    for key,spec in records.items():
        for name in ('purpose','qualified','grid_id','level','dt_s','clock_profile','source_manifest_sha256','cases','files'):assert name in spec,(key,name)
        metadata[key]={k:v for k,v in spec.items() if k!='dataset'}
        assert set(spec['cases'])==set(spec['dataset'].runmap)
    production=records[production_id];production_dt=float(production['dt_s'])
    physical={k:v for k,v in production['dataset'].p.items() if k not in ('dx','dy','dt')}
    for key,spec in records.items():
        if spec['qualified'] is True:
            assert {k:v for k,v in spec['dataset'].p.items() if k not in ('dx','dy','dt')}==physical,(key,'Different physical model')
            assert spec['clock_profile']==production['clock_profile'],(key,'Incomparable clock profile')
    for label,(changed,reference) in PAIRS.items():
        wanted={changed,reference};eligible={k:v for k,v in records.items() if v['qualified'] is True and wanted<=set(v['cases'])}
        assert production_id in eligible
        base=production['dataset'];qa=paired_native_quantities(base.case(reference));qb=paired_native_quantities(base.case(changed))
        finer_ids=[k for k,v in eligible.items() if v.get('is_finer_comparison') is True or v['level']>production['level'] or wanted&set(v.get('finer_verification_for',()))]
        missing=set();coverage={}
        for member in sorted(wanted&required):
            own={k:v for k,v in records.items() if v['qualified'] is True and member in v.get('finer_verification_for',())}
            shared=[k for k,v in own.items() if wanted<=set(v['cases']) and float(v['dt_s'])==production_dt]
            absent=set()
            if not shared:
                if not own:absent.add(member)
                else:
                    for v in own.values():absent|=wanted-set(v['cases'])
                    if not absent:absent|=wanted
                missing|=absent
            coverage[member]={'qualified_own_finer_comparison_ids':list(own),'common_pair_at_production_dt_ids':shared,
              'missing_or_noncomparable_partner_cases':sorted(absent)}
        quantities={}
        for field in qa:
            estimates={};native={}
            for key,spec in eligible.items():
                ds=spec['dataset'];refq=paired_native_quantities(ds.case(reference));chgq=paired_native_quantities(ds.case(changed))
                N=refq['signed_inlet_amount'];assert N>0
                value=100*(chgq[field]-refq[field])/N
                estimates[key]=value;native[key]={'changed_quantity_native':chgq[field],'reference_quantity_native':refq[field],'reference_net_supply_native':N}
            mesh={};time={};keys=list(eligible)
            for i,left in enumerate(keys):
                for right in keys[i+1:]:
                    a,b=eligible[left],eligible[right]
                    if a['clock_profile']!=b['clock_profile']:continue
                    ga=json.dumps(a['grid_id'],sort_keys=True);gb=json.dumps(b['grid_id'],sort_keys=True)
                    edge=left+'__'+right;difference=abs(estimates[left]-estimates[right])
                    if ga!=gb and float(a['dt_s'])==float(b['dt_s']):mesh[edge]=difference
                    if ga==gb and float(a['dt_s'])!=float(b['dt_s']):time[edge]=difference
            # The three already declared primary datasets supply both axes;
            # absent data is never synthesized as an artificial zero edge.
            assert mesh and time,(label,field,'Missing primary paired-refinement coverage')
            fine=estimates[production_id];maxmesh=max(mesh.values());maxtime=max(time.values())
            stable=bool(fine!=0 and all(fine*v>0 for v in estimates.values()))
            exceeds=bool(abs(fine)>max(maxmesh,maxtime));resolved=bool(stable and exceeds and not missing)
            quantities[field]={'production_effect_percent_of_reference_net_supply':fine,
              'estimates_percent_of_reference_net_supply':estimates,'comparison_ids':keys,
              'production_changed_quantity_native':native[production_id]['changed_quantity_native'],
              'production_reference_quantity_native':native[production_id]['reference_quantity_native'],
              'production_reference_net_supply_native':native[production_id]['reference_net_supply_native'],
              'native_quantity_inputs_by_comparison':native,'mesh_changes_percentage_points':mesh,'time_changes_percentage_points':time,
              'maximum_available_paired_mesh_change_percentage_points':maxmesh,'maximum_available_paired_time_change_percentage_points':maxtime,
              'direction_stable_across_all_available_pairs':stable,'production_effect_exceeds_maximum_available_refinement_change':exceeds,
              'missing_required_finer_partner':bool(missing),'missing_required_finer_partner_cases':sorted(missing),
              'all_available_direction_resolved':resolved,
              'interpretation':'Direction exceeds all observed available paired same-axis refinement changes; no statistical-significance or absolute-error claim' if resolved else 'Unresolved direction or no nonzero effect demonstrated across all applicable qualified paired evidence'}
        pairs[label]={'changed_case':changed,'reference_case':reference,'comparison_ids':list(eligible),
          'available_finer_comparison_ids':finer_ids,'missing_required_finer_partner':bool(missing),
          'missing_required_finer_partner_cases':sorted(missing),'required_finer_coverage':coverage,'quantities':quantities}
    return {'assessment_complete':True,'all_available_qualified_pairs_used':True,'required_finer_cases':sorted(required),
      'comparisons':metadata,'pairs':pairs,'every_direction_must_resolve_for_campaign_acceptance':False,
      'native_quantity_input_policy':'Compatible raw-summary native floats; adsorbed=active+passive; degraded=Python sum(aqueous,active,passive); direct100*(changed-reference)/reference signed net supply. No separate quadrature reduction in these effect estimates.',
      'no_new_experiments_tolerances_or_physical_source_changes':True,'no_statistical_significance_or_absolute_error_bound':True}
