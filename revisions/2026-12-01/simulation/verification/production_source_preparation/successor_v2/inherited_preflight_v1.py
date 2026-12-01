"""Frozen <=32x24 ONE-STEP and diagnostic algebra preflights only.

No Model/Pressure import/construction, trajectory or real-grid call occurs.
The approved prototype supplies the independent exact small Decimal oracle.
"""
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
import argparse,hashlib,json,os,sys,traceback,importlib.metadata as md
HERE=Path(__file__).resolve().parent;STAGE=HERE.parent
PROTO=STAGE/'verification/adi_extension_prototype_v1';FROZEN=STAGE/'solver_frozen_v1'
sys.path[:0]=[str(PROTO),str(FROZEN),str(FROZEN/'base/legacy')]
import numpy as np
from numba import njit,get_num_threads
import adi_extension_transport as reference_operator
import extension_diagnostics as reference_diagnostics
from test_extension import load_fixture,args,wide_fixture,tiny_fixture,dense_reference
from floating_point import flush_subnormals
from worker_floating_point import worker_subnormals
from .transport_control import advance_control,StepRejected
from .execution_gate import issue_preflight,verified_source,require_call,validate_preflight_launch
from .fast_artifacts import support,reaction_defect,boundary_ghost,exact,Interval,normalized_gate,refinement_gate,FastBoundAssumption,record_tree
from .campaign_ledger import CaseLedger
from .transaction import advance_case,CaseTransactionRejected

FIXTURE_IDS=('eq_baseline','eq_A0','eq_kd','eq_washout','eq_match0','eq_match_c0','eq_match_high','eq_wide',
    'eq_tiny_normal','eq_tiny_subnormal','eq_signed_zero','fault_status','fault_throw','txn_success','txn_post_failure',
    'txn_assumption_failure','reject_alias','reject_shape','reject_subnormal_BC','gate_reuse','gate_no_Model')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def same(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
def point(decimal_text):return Fraction(Decimal(decimal_text))
def contains(interval,value,label):
    if not interval.lower<=value<=interval.upper:raise AssertionError((label,str(interval.lower),str(value),str(interval.upper)))
def permit(launch,identity):return issue_preflight(launch,identity)

def compare(q,identity,output,launch,target=None):
    old=q['state'].copy();new=q['state'].copy()
    ma,ca,ea=reference_operator.advance_control(*args(q,old),outlet_c=float(q['outlet']),target_inlet_rate=target)
    mb,cb,eb=advance_control(*args(q,new),outlet_c=float(q['outlet']),target_inlet_rate=target,execution=permit(launch,identity))
    checks={'state_bitwise':same(old,new),'metrics_bitwise':same(ma,mb),'inlet_bitwise':same(np.asarray(ca),np.asarray(cb))}
    keys=('stage_gross_boundary','stage_events','extension_involved_event_support','raw_intermediate_c','raw_intermediate_ca','raw_intermediate_cp',
        'grouped_e_r','thomas_pivots','parallel_completion')
    checks.update({key+'_bitwise':same(ea[key],eb[key]) for key in keys})
    if not all(checks.values()):raise AssertionError((identity,checks))
    exacts=ea['extension_artifacts'];fast=eb['fast_artifact_bounds']
    for tag in ('input_c0','intermediate_cX','output_c1'):
        e=exacts['raw_states'][tag];s=fast['states'][tag];n=s['negative']
        contains(n['unweighted_measure'],point(e['negative_c_integral_decimal']),identity+'/'+tag+'/cminus')
        contains(n['inventory'],point(e['negative_mobile_inventory_decimal']),identity+'/'+tag+'/inventory')
        if s['raw_negative_count']!=e['negative_count'] or s['raw_negative_normal_count']!=e['normal_negative_count'] or s['raw_negative_subnormal_count']!=e['subnormal_negative_count'] or s['raw_negative_zero_count']!=e['negative_zero_count']:
            raise AssertionError('IEEE support classification differs')
        if f"{s['raw_min_bits']:016x}"!=e['minimum_bits_hex'] or f"{s['raw_max_bits']:016x}"!=e['maximum_bits_hex']:raise AssertionError('Raw range bits differ')
    for fkey,ekey in (('unweighted_input_exposure','unweighted_input_exposure_decimal'),('Bweighted_input_exposure','Bweighted_input_exposure_decimal'),
        ('direct_kinetic_input_perturbation','direct_kinetic_input_perturbation_decimal'),('negative_aqueous_degradation','negative_aqueous_degradation_decimal')):
        contains(fast[fkey],point(exacts[ekey]),identity+'/'+fkey)
    contains(fast['max_negative_mobile_inventory'],max(point(v['negative_mobile_inventory_decimal']) for v in exacts['raw_states'].values()),identity+'/maxinventory')
    contains(fast['boundary_ghost_input'],point(exacts['boundary_negativepart_artifact']['ghost_total_input_decimal']),identity+'/ghost')
    E=sum(point(v) for v in exacts['grouped_e_r_signed_weighted_by_stage_decimal'])
    EA=sum(point(v) for v in exacts['grouped_e_r_absolute_weighted_by_stage_decimal'])
    contains(fast['grouped_E_signed_interval'],E,identity+'/E');contains(fast['grouped_E_absolute_interval'],EA,identity+'/absE')
    if ea['raw_physical_mass_residual']!=eb['raw_physical_mass_residual']:raise AssertionError('Physical raw R changed')
    np.savez_compressed(output/(identity+'.npz'),initial=q['state'],reference_state=old,production_state=new,
        reference_metrics=ma,production_metrics=mb,X=eb['raw_intermediate_c'],aX=eb['raw_intermediate_ca'],bX=eb['raw_intermediate_cp'],
        er=eb['grouped_e_r'],pivots=eb['thomas_pivots'],completion=eb['parallel_completion'])
    return {'fixture':identity,'passed':True,'checks':checks,'bounds':record_tree(fast,True),
        'physical_R_unchanged':True,'all_exact_reference_quantities_enclosed':True}

def algebra_support(field,B,vx,vy,label):
    before=field.tobytes();result=support(field,B,vx,vy);oracle=reference_diagnostics.raw_report(field,B,vx,vy)
    contains(result['negative']['unweighted_measure'],point(oracle['negative_c_integral_decimal']),label+'/unweighted')
    contains(result['negative']['inventory'],point(oracle['negative_mobile_inventory_decimal']),label+'/Bweighted')
    if field.tobytes()!=before:raise AssertionError('Diagnostic modified raw input')
    return {'fixture':label,'passed':True,'scope':'Diagnostic algebra only, not an accepted physical method step','support':record_tree(result,True)}

def state_args(q):return args(q,q['state'])[3:]

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--launch',required=True);a=p.parse_args(argv)
    output=Path(a.output).resolve();launch=Path(a.launch).resolve()
    if not output.is_relative_to(STAGE/'verification/production_source_preparation/results') or output.exists():raise FileExistsError('New declared preflight output required')
    manifest,digest=verified_source()
    validate_preflight_launch(launch)
    if tuple(manifest['preflight_fixture_ids'])!=FIXTURE_IDS:raise ValueError('Preflight fixture declarations differ')
    if os.environ.get('NUMBA_NUM_THREADS')!='4' or os.environ.get('OPENBLAS_NUM_THREADS')!='2' or get_num_threads()!=4:raise ValueError('Actual4/BLAS2 backend required')
    output.mkdir(parents=True);results=[]
    try:
        with worker_subnormals() as worker_fp,flush_subnormals() as main_fp:
            write(output/'actual_FP_runtime.json',{'worker':worker_fp,'main':main_fp,'numba_threads':get_num_threads()})
            for key,control in (('eq_baseline','baseline'),('eq_A0','A0'),('eq_kd','kd'),('eq_washout','washout')):
                q=load_fixture()
                if control=='A0':q['r'][11:13]=0.
                if control=='kd':q['r'][13]=1/54000.
                if control=='washout':q['inlet']=np.array(0.)
                results.append(compare(q,key,output,launch))
            q=load_fixture();dense=dense_reference(q)
            for key,cb in (('eq_match0',0.),('eq_match_c0',.01),('eq_match_high',.025)):
                results.append(compare(q,key,output,launch,dense['J0']+cb*dense['J1']))
            results.append(compare(wide_fixture(),'eq_wide',output,launch))
            for key,u in (('eq_tiny_normal',int(np.asarray(-1e-303).view(np.uint64))),('eq_tiny_subnormal',0x8000000000000001),('eq_signed_zero',0x8000000000000000)):
                results.append(compare(tiny_fixture(u),key,output,launch))
            # Nonuniform mixed amplitude support, including normal/subnormal/-0,
            # is distinct from one lifetime amplitude multiplied by all area.
            raw=np.array([[0x8000000000000001,0x8000000000000000,0],
                [0x81156e1fc2f8f359,0x81856e1fc2f8f359,0]],dtype=np.uint64).view(np.float64)
            B=np.array([[.3,.4,.5],[.6,.7,.8]]);vx=np.array([.13,.37]);vy=np.array([.11,.29,.41])
            results.append(algebra_support(raw,B,vx,vy,'mixed_raw_amplitudes'))
            results.append(algebra_support(np.zeros((2,3)),B,vx,vy,'empty_support_exact_zero'))
            # E cancellation envelopes are absolute; native relative gamma on a
            # signed nearzero estimate is deliberately never used.
            for key,field,xv,yv in (
                ('E_cancellation',np.array([[1e-20,-1.0000000000000002e-20]]),np.array([.1]),np.array([.2,.2])),
                ('E_product_flush',np.array([[1e-303,-1e-303]]),np.array([1e-4]),np.array([1e-4,1e-4])),
                ('E_cancellation_flush',np.array([[.5,-np.nextafter(.5,1.)]]),
                    np.array([np.float64(2.)**-510]),np.array([np.float64(2.)**-511,np.float64(2.)**-511]))):
                actual=reaction_defect(field,xv,yv)
                signed,_=reference_diagnostics.decimal_sum_weighted(field,xv,yv)
                absolute,_=reference_diagnostics.decimal_sum_weighted(field,xv,yv,True)
                contains(actual['signed_interval'],Fraction(signed),key+'/signed');contains(actual['absolute_interval'],Fraction(absolute),key+'/absolute')
                results.append({'fixture':key,'passed':True,'diagnostic_only':True,'result':record_tree(actual,True)})
            # Checked assumptions STOP, never substitute native flushed zero.
            bads=[('area_product_flush',np.array([1e-200]),np.array([1e-200]),np.array([[.3]])),
                ('Barea_product_flush',np.array([1e-100]),np.array([1e-100]),np.array([[1e-200]])),
                ('area_product_overflow',np.array([1e200]),np.array([1e200]),np.array([[.3]])),
                ('running_sum_margin',np.array([1e150]),np.full(12,1e157),np.full((1,12),.3))]
            for key,xv,yv,b in bads:
                c=np.full(b.shape,-1e-303);before=c.tobytes()
                try:support(c,b,xv,yv)
                except FastBoundAssumption as exc:
                    if c.tobytes()!=before:raise AssertionError('Rejected bound changed input')
                    results.append({'fixture':key,'passed':True,'rejected_without_bound':True,'evidence':exc.evidence})
                else:raise AssertionError('Failed normal-weight assumption was accepted: '+key)
            xv=np.array([0x0000000000000001],dtype=np.uint64).view(np.float64)
            try:support(np.array([[-1e-303]]),np.array([[.3]]),xv,np.array([1e300]))
            except FastBoundAssumption:results.append({'fixture':'stored_subnormal_positive_factor_rejected','passed':True})
            else:raise AssertionError('Subnormal input factor admitted')
            try:boundary_ghost(np.array([[-1e-303]]),np.zeros((2,1)),np.full((2,1),1e-303),np.ones(2),np.array([1e-10]),np.ones(1),.3,.1)
            except FastBoundAssumption:results.append({'fixture':'boundary_weight_flush_rejected','passed':True})
            else:raise AssertionError('Lost boundary weight accepted')
            # Basic mathematical acceptance/refinement rules are independent of
            # any PDE outcome and use exact Fraction comparisons.
            zero=Interval(Fraction(0),Fraction(0));tiny=Interval(Fraction(1,10**330),Fraction(1,10**329))
            if not normalized_gate(zero,Fraction(0))['passed'] or normalized_gate(tiny,Fraction(0))['passed']:raise AssertionError('S0 rule failed')
            if not refinement_gate(Interval(Fraction(0),Fraction(4,10**13)),Interval(Fraction(0),Fraction(8,10**13)))['passed']:raise AssertionError('Subfloor rule imposed false trend')
            if refinement_gate(Interval(Fraction(2,10**12),Fraction(4,10**12)),Interval(Fraction(25,10**13),Fraction(3,10**12)))['passed']:raise AssertionError('Overlapping decreasing upper bound falsely passed')
            if not refinement_gate(Interval(Fraction(2,10**12),Fraction(4,10**12)),Interval(Fraction(1,10**12),Fraction(15,10**13)))['passed']:raise AssertionError('Separated intervals did not prove decline')
            results.append({'fixture':'zeroS_floor_separated_refinement_rules','passed':True})
            @njit(cache=False)
            def status_fault(c,a,b,d,r):return a,b,0.,0.,0,0.,0.,0.,7
            @njit(cache=False)
            def throw_fault(c,a,b,d,r):
                if c>=0.:raise ValueError('Intentional bounded callback fault')
                return a,b,0.,0.,0,0.,0.,0.,0
            for key,fn,expected in (('fault_status',status_fault,2.),('fault_throw',throw_fault,3.)):
                q=wide_fixture();s=q['state'].copy()
                try:advance_control(*args(q,s),outlet_c=float(q['outlet']),reaction_kernel=fn,execution=permit(launch,key))
                except StepRejected as exc:
                    if exc.observation[0,0]!=expected or exc.step_accepted:raise AssertionError('Fault/completion contract failed')
                    np.savez_compressed(output/(key+'.npz'),observation=exc.observation,completion=exc.parallel_completion,captured_partial=exc.captured_state)
                    results.append({'fixture':key,'passed':True,'captured_fields_partial':True})
                else:raise AssertionError('Failed callback accepted')
            # Successful and failing transactions start from independent fresh
            # fixtures. No output of one step feeds a later method step.
            for key,postfail in (('txn_success',False),('txn_post_failure',True)):
                q=load_fixture();q['outlet']=np.array(0.);original=q['state'].copy();state=original.copy()
                vol=q['vx'][:,None]*q['vy'][None,:];M0=float(np.sum(vol*(q['B0']*state[0]+state[1]+state[2])))
                ledger=CaseLedger(initial_mass=M0);before=ledger.record(True)
                def fail_after(*unused):raise RuntimeError('Intentional postprocessing rejection')
                try:
                    accepted=advance_case(state,ledger,state_args(q),name='B',start=0.,step=2*float(q['delta']),
                        execution=permit(launch,key),postcheck=fail_after if postfail else None)
                except CaseTransactionRejected as exc:
                    if not postfail or exc.committed:raise
                    results.append({'fixture':key,'passed':True,'posterror_not_committed':True})
                else:
                    if postfail or accepted.ledger.accepted_steps!=1:raise AssertionError('Transaction outcome wrong')
                    results.append({'fixture':key,'passed':True,'trial_only_before_explicit_caller_commit':True})
                if not same(state,original) or ledger.record(True)!=before:raise AssertionError('Caller state/ledger changed before commit')
            q=tiny_fixture(int(np.asarray(-1e-303).view(np.uint64)));q['Dx'][:]=0.;q['vx'][:]=1e-200;q['vy'][:]=1e-200
            original=q['state'].copy();ledger=CaseLedger();before=ledger.record(True)
            try:advance_case(q['state'],ledger,state_args(q),name='B',start=0.,step=.2,execution=permit(launch,'txn_assumption_failure'))
            except CaseTransactionRejected as exc:
                if not isinstance(exc.__cause__,StepRejected) or not exc.__cause__.core_completed:raise AssertionError('Expected post-core assumption rejection')
                if not same(q['state'],original) or ledger.record(True)!=before:raise AssertionError('Assumption failure committed state/ledger')
                results.append({'fixture':'txn_assumption_failure','passed':True,'postcore_fields_observed_and_uncommitted':True})
            else:raise AssertionError('Assumption-failed trial accepted')
            # Alias/shape/BC guards remain before compiled array scans.
            for key,mutation in (('reject_shape','shape'),('reject_subnormal_BC','BC')):
                q=load_fixture()
                if mutation=='shape':q['r']=q['r'][:-1].copy()
                else:q['inlet']=np.array(np.uint64(0x8000000000000001)).view(np.float64)
                try:advance_control(*args(q,q['state'].copy()),outlet_c=float(q['outlet']),execution=permit(launch,key))
                except ValueError:results.append({'fixture':key,'passed':True})
                else:raise AssertionError('Invalid preflight input admitted')
            q=load_fixture();state=q['state'].copy();bad_args=list(args(q,state));bad_args[1]=bad_args[0]
            try:advance_control(*bad_args,outlet_c=float(q['outlet']),execution=permit(launch,'reject_alias'))
            except ValueError:results.append({'fixture':'reject_alias','passed':True})
            else:raise AssertionError('Aliased states admitted')
            q=load_fixture()
            try:advance_control(*args(q,q['state'].copy()))
            except PermissionError:results.append({'fixture':'default_operator_gate','passed':True})
            else:raise AssertionError('Default source authorized an operator call')
            p0=permit(launch,'gate_reuse');require_call(p0,(1,1),True)
            try:require_call(p0,(1,1),True)
            except PermissionError:results.append({'fixture':'single_use_preflight_gate','passed':True})
            else:raise AssertionError('A preflight permit admitted a trajectory/retry')
            from .run_full15h import _run_approved
            try:_run_approved({},permit(launch,'gate_no_Model'),'not_a_real_invocation')
            except PermissionError:results.append({'fixture':'preflight_cannot_enter_Model_driver','passed':True})
            else:raise AssertionError('Preflight entered actual-model driver')
        if verified_source()[1]!=digest:raise RuntimeError('Prepared source changed during tests')
        report={'passed':True,'scope':'Frozen bounded <=32x24 ONE-STEP equivalence and diagnostic algebra only',
            'Model_or_Pressure_constructed':False,'large_grid_or_trajectory_executed':False,'method_selected':False,
            'source_manifest_sha256':digest,'launch_sha256':sha(launch),'checks':results,
            'runtime':{'executable':sys.executable,'numba_threads':4,'blas_threads':2,'packages':{k:md.version(k) for k in ('numpy','scipy','numba','llvmlite')}},
            'output_hashes':{f.name:sha(f) for f in output.glob('*.npz')}}
        write(output/'preflight_receipt.json',report);print(json.dumps({'passed':True,'checks':len(results),'output':str(output)}),flush=True)
    except BaseException as exc:
        write(output/'failure_receipt.json',{'passed':False,'exception':repr(exc),'traceback':traceback.format_exc(),
            'source_manifest_sha256':digest,'completed_checks':results,'no_Model_or_Pressure':True})
        raise

if __name__=='__main__':main()
