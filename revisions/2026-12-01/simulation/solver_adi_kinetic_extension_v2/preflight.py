"""Successor-only bounded one-step and explicitly nonphysical driver-unit tests.

No Model/Pressure construction, real grid or trajectory. Every numerical
fixture starts independently; no one-step output is reused as another input.
"""
from pathlib import Path
import argparse,copy,hashlib,json,os,sys,traceback
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;STAGE=HERE.parent
PROTO=STAGE/'verification/adi_extension_prototype_v1';FROZEN=STAGE/'solver_frozen_v1'
sys.path[:0]=[str(PROTO),str(FROZEN),str(FROZEN/'base/legacy')]
import numpy as np
from numba import get_num_threads
import adi_extension_transport as reference_operator
from test_extension import load_fixture,args,dense_reference
from floating_point import flush_subnormals
from worker_floating_point import worker_subnormals
from . import transport_control as op
from . import transaction as txn
from .execution_gate import verified_source,validate_preflight_launch,issue_preflight
from .campaign_ledger import CaseLedger
from .failure_evidence import HydraulicQueryContext,CaseCallContext,collect_failure,FLOW_ARRAY_NAMES,FLOW_ARRAY_POSITIONS
from .fast_artifacts import record_tree
from .case_schema import compatible_metadata,REFERENCE_CASES,CONTROL_CASES

FIXTURE_IDS=('eq_fixed','eq_matched','matched_return_postcheck_failure','transaction_postcheck_actual','gate_no_Model')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def reference(q,target=None,start_time=0.):
    state=q['state'].copy()
    metrics,cb,extra=reference_operator.advance_control(*args(q,state),outlet_c=float(q['outlet']),target_inlet_rate=target,start_time=start_time)
    return state,metrics,cb,extra
def identical(actual,expected):
    state,metrics,cb,extra=actual;s,m,c,e=expected
    checks={'state':same(state,s),'metrics':same(metrics,m),'cb':same(np.asarray(cb),np.asarray(c))}
    keys=('raw_intermediate_c','raw_intermediate_ca','raw_intermediate_cp','grouped_e_r',
        'thomas_pivots','parallel_completion','stage_gross_boundary','stage_events','extension_involved_event_support')
    checks.update({key:same(extra[key],e[key]) for key in keys})
    if not all(checks.values()):raise AssertionError(checks)
    return checks
def context(q,name='S'):
    meta=compatible_metadata(name,{'F1':1.23,'F2':4.56})
    return CaseCallContext(name,12.,2*float(q['delta']),float(q['inlet']),None,
        meta['hydraulic_mode'],meta['dispersion'],tuple(args(q,q['state'])[3:]))
def save_failure(output,key,exc,query,case):
    arrays,scope,metadata=collect_failure(exc,query,case)
    from .run_full15h import write_json
    np.savez_compressed(output/(key+'.npz'),**arrays)
    write_json(output/(key+'.json'),{'scope':scope,'metadata':record_tree(metadata,True)})
    return arrays,scope,metadata

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--launch',required=True);a=p.parse_args(argv)
    output=Path(a.output).resolve();launch=Path(a.launch).resolve();manifest,digest=verified_source()
    validate_preflight_launch(launch)
    if tuple(manifest['preflight_fixture_ids'])!=FIXTURE_IDS:raise ValueError('Fixture declaration differs')
    if not output.is_relative_to(STAGE/'verification/production_source_preparation/results') or output.exists():raise FileExistsError(output)
    if os.environ.get('NUMBA_NUM_THREADS')!='4' or os.environ.get('OPENBLAS_NUM_THREADS')!='2' or get_num_threads()!=4:raise ValueError('Reviewed4/2 backend required')
    output.mkdir(parents=True);checks=[]
    try:
        with worker_subnormals() as wfp,flush_subnormals() as mfp:
            write(output/'actual_FP_runtime.json',{'worker':wfp,'main':mfp,'numba_threads':4,'blas_threads':2})
            for key,matched in (('eq_fixed',False),('eq_matched',True)):
                q=load_fixture();d=dense_reference(q);target=d['J0']+.01*d['J1'] if matched else None
                expected=reference(q,target);state=q['state'].copy()
                met,cb,extra=op.advance_control(*args(q,state),outlet_c=float(q['outlet']),target_inlet_rate=target,execution=issue_preflight(launch,key))
                flags=identical((state,met,cb,extra),expected)
                np.savez_compressed(output/(key+'.npz'),reference_state=expected[0],state=state,reference_metrics=expected[1],metrics=met,
                    cX=extra['raw_intermediate_c'],aX=extra['raw_intermediate_ca'],bX=extra['raw_intermediate_cp'])
                checks.append({'check':key,'passed':True,'bitwise':flags})
            q=load_fixture();d=dense_reference(q);target=d['J0']+.01*d['J1'];expected=reference(q,target)
            original=op._matched_stages
            def corrupted_return(*values):
                result=list(original(*values));result[0]=result[0].copy();result[0][0,4]+=1.
                return tuple(result)
            state=q['state'].copy()
            with patch.object(op,'_matched_stages',corrupted_return):
                try:op.advance_control(*args(q,state),outlet_c=float(q['outlet']),target_inlet_rate=target,
                        execution=issue_preflight(launch,'matched_return_postcheck_failure'))
                except op.StepRejected as exc:
                    if not exc.core_completed or exc.partial_work or exc.raw_half_fields is None:raise AssertionError('Returned core mislabeled partial')
                    if not same(state,expected[0]):raise AssertionError('Metric return fault changed physical state')
                    for value,key in zip(exc.raw_half_fields,('raw_intermediate_c','raw_intermediate_ca','raw_intermediate_cp')):
                        if not same(value,expected[3][key]):raise AssertionError('Actual returned half field lost')
                    np.savez_compressed(output/'matched_postcheck_fields.npz',initial=exc.initial_state,state=state,
                        cX=exc.raw_half_fields[0],aX=exc.raw_half_fields[1],bX=exc.raw_half_fields[2])
                    checks.append({'check':'matched_postcheck_complete_actual_core_retained','passed':True,'returned_metric_fault_injected':True})
                else:raise AssertionError('Intentional matching fault accepted')
            q=load_fixture();q['outlet']=np.array(0.);expected=reference(q,start_time=12.);initial=q['state'].copy();state=initial.copy()
            vol=q['vx'][:,None]*q['vy'][None,:];M0=float(np.sum(vol*(q['B0']*state[0]+state[1]+state[2])))
            ledger=CaseLedger(initial_mass=M0);before=ledger.record(True)
            query=HydraulicQueryContext();query.begin(12.,2*float(q['delta']),np.full(q['B0'].shape,9.))
            def postfail(*unused):raise RuntimeError('Intentional bounded later postcheck')
            try:txn.advance_case(state,ledger,tuple(args(q,state)[3:]),name='B',start=12.,step=2*float(q['delta']),
                    execution=issue_preflight(launch,'transaction_postcheck_actual'),postcheck=postfail)
            except txn.CaseTransactionRejected as exc:
                if exc.operator_result is None or exc.operator_error is not None:raise AssertionError('Completed result missing')
                res=exc.operator_result;identical((exc.trial_state,res.metrics,res.inlet,res.extras),expected)
                if not same(state,initial) or ledger.record(True)!=before:raise AssertionError('Rejected trial committed')
                if exc.trial_ledger.accepted_steps!=1 or exc.boundary_context['completed_halfsteps']!=2:raise AssertionError('Trial ledger/boundary evidence missing')
                arrays,scope,metadata=save_failure(output,'actual_postcheck_rejection',exc,query,context(q,'B'))
                if not same(arrays['transaction_initial_state'],initial) or 'observed_aX' not in arrays:raise AssertionError('Actual initial/half fields missing')
                checks.append({'check':'actual_postcheck_retains_metrics_cb_extras_trial_ledger_initial_and_half_fields','passed':True})
            else:raise AssertionError('Intentional postcheck accepted')
            # NONPHYSICAL stubs below execute no operator or compiled kernel.
            q=load_fixture();base=q['state'].copy();extra={'raw_intermediate_c':np.full_like(base[0],7.),
                'raw_intermediate_ca':np.full_like(base[1],8.),'raw_intermediate_cp':np.full_like(base[2],9.),'note':'NONPHYSICAL driver-unit stub'}
            def stub(*unused,**kw):return np.full((2,26),3.),.123,extra
            for half in (1,2):
                state=base.copy();ledger=CaseLedger();before=ledger.record(True);calls=[0]
                def scalar(*unused):
                    calls[0]+=1
                    return (0.,0.,0.,0.,0,0.,0.,0.,7 if calls[0]==half else 0)
                with patch.object(txn,'advance_control',stub),patch.object(txn,'reaction_stable',scalar):
                    try:txn.advance_case(state,ledger,tuple(args(q,state)[3:]),name='S',start=12.,step=.2)
                    except txn.CaseTransactionRejected as exc:
                        if exc.operator_result is None or exc.boundary_context['completed_halfsteps']!=half-1:raise AssertionError('Partial boundary evidence lost')
                        arrays,scope,metadata=save_failure(output,'NONPHYSICAL_boundary_failure_'+str(half),exc,query,context(q))
                        if not same(arrays['observed_cX'],extra['raw_intermediate_c']):raise AssertionError('Complete returned stub half field lost')
                    else:raise AssertionError('Boundary failure accepted')
                if not same(state,base) or ledger.record(True)!=before:raise AssertionError('Boundary failure committed')
                checks.append({'check':'boundary_partial_failure_'+str(half),'passed':True,'NONPHYSICAL_unit_stub':True})
            class RejectLedger(CaseLedger):
                def clone(self):return copy.deepcopy(self)
                def apply(self,*unused):self.cumulative[0]=123.;raise RuntimeError('Intentional partial ledger failure')
            state=base.copy();ledger=RejectLedger();before=ledger.record(True)
            with patch.object(txn,'advance_control',stub),patch.object(txn,'reaction_stable',lambda *unused:(0.,0.,0.,0.,0,0.,0.,0.,0)):
                try:txn.advance_case(state,ledger,tuple(args(q,state)[3:]),name='SM',start=12.,step=.2)
                except txn.CaseTransactionRejected as exc:
                    arrays,scope,metadata=save_failure(output,'NONPHYSICAL_ledger_failure',exc,query,context(q,'SM'))
                    if metadata['trial_ledger']['cumulative'][0]!=123. or exc.operator_result is None:raise AssertionError('Actual partial ledger lost')
                else:raise AssertionError('Ledger failure accepted')
            if not same(state,base) or ledger.record(True)!=before:raise AssertionError('Ledger failure committed')
            checks.append({'check':'ledger_partial_failure_retains_complete_result','passed':True,'NONPHYSICAL_unit_stub':True})
            query=HydraulicQueryContext();query.begin(10.,2.,np.full((2,2),1.))
            query.observe('q_mid',np.full((2,2),22.),11.,'Previous midpoint');query.observe('q_end',np.full((2,2),33.),12.,'Previous endpoint')
            query.begin(12.,2.,np.full((2,2),44.));query.request('q_mid',13.)
            arrays,scope,metadata=collect_failure(RuntimeError('NONPHYSICAL midpoint failure'),query,None)
            if set(arrays)!={'background_q_start'} or metadata['hydraulic_query_context']['pending_query']['returned']:raise AssertionError('Stale query field reused')
            query.observe('q_mid',np.full((2,2),55.),13.,'Synthetic current midpoint');query.request('q_end',14.)
            arrays,scope,metadata=save_failure(output,'NONPHYSICAL_query_failure',RuntimeError('Endpoint failure'),query,None)
            if set(arrays)!={'background_q_start','background_q_mid'} or scope['background_q_mid']['time_s']!=13.:raise AssertionError('Availability/timestamp incorrect')
            checks.append({'check':'query_reset_and_actual_availability_timestamps','passed':True,'NONPHYSICAL_unit':True})
            for name in ('S','SM'):
                case=context(q,name);arrays,scope,metadata=collect_failure(RuntimeError('NONPHYSICAL case failure'),query,case)
                for key,pos in zip(FLOW_ARRAY_NAMES,FLOW_ARRAY_POSITIONS):
                    if arrays['case_input_'+key] is not case.flow_args[pos]:raise AssertionError('Selected case input replaced')
                if metadata['failed_case_call_context']['hydraulic_mode']!='steady':raise AssertionError('Steady role lost')
            checks.append({'check':'S_SM_exact_selected_arrays_cb_target_roles','passed':True,'NONPHYSICAL_unit':True})
            norms={'F1':1.2345678901234567,'F2':4.567890123456789}
            for name in REFERENCE_CASES+CONTROL_CASES:
                meta=compatible_metadata(name,norms)
                if meta['source']['shaped_flux_normalization']!=norms.get(name):raise AssertionError('Actual normalization lost')
                if not {'kind','matched_reference','phi_s_inv','shaped_flux_normalization','switch_time_s'}.issubset(meta['source']):raise AssertionError('Compatible metadata missing')
            checks.append({'check':'all15_compatible_metadata_with_actual_Fnorm','passed':True,'metadata_only':True})
            from .run_full15h import main as driver_main,_run_approved
            from .launch_full15h import main as launcher_main
            for fn in (driver_main,launcher_main):
                try:fn([])
                except PermissionError:pass
                else:raise AssertionError('Default actual execution gate open')
            try:_run_approved({},issue_preflight(launch,'gate_no_Model'),'not_a_real_invocation')
            except PermissionError:pass
            else:raise AssertionError('Preflight entered model producer')
            try:op.advance_control(*args(q,q['state'].copy()))
            except PermissionError:pass
            else:raise AssertionError('Default operator gate open')
            checks.append({'check':'default_driver_launcher_operator_and_actual_context_denial','passed':True})
        if verified_source()[1]!=digest:raise RuntimeError('Source changed during tests')
        receipt={'passed':True,'source_manifest_sha256':digest,'launch_sha256':sha(launch),'checks':checks,
            'scope':'Independent <=32x24 ONE-STEP fixtures and nonphysical driver-unit witnesses only',
            'Model_Pressure_or_large_grid_constructed':False,'trajectory_or_multistep_executed':False,
            'production_or_method_selected':False,'output_hashes':{f.name:sha(f) for f in output.iterdir() if f.suffix in ('.npz','.json')}}
        write(output/'preflight_receipt.json',receipt);print(json.dumps({'passed':True,'checks':len(checks),'output':str(output)}),flush=True)
    except BaseException as exc:
        write(output/'failure_receipt.json',{'passed':False,'exception':repr(exc),'traceback':traceback.format_exc(),
            'source_manifest_sha256':digest,'completed_checks':checks,'no_Model_or_Pressure':True})
        raise
if __name__=='__main__':main()
