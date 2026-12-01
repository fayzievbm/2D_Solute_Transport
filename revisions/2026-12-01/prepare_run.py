"""Prepare a separate guarded reproduction job; never execute a PDE simulation.

Use the verified Windows numerical environment and run one reproduction job at
a time. The numerical kernels and all frozen verification inputs stay unchanged.
"""
from pathlib import Path
import argparse,hashlib,json,re,sys
ROOT=Path(__file__).resolve().parent
SIM=ROOT/'simulation'
PRIMARY_CONTROLS=['VM','S','SM','A0','P','E1','E2','F1','F2','UP']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(d,f,indent=2);f.write('\n')
def prepare(a):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,60}',a.name):raise ValueError('Use a short new name with letters, digits and underscores')
    if not a.one_job_at_a_time:raise ValueError('Explicit --one-job-at-a-time declaration is required')
    # Runtime/source checks import no Model, Pressure, transport operator or NumPy.
    sys.path.insert(0,str(SIM))
    from solver_adi_kinetic_extension_v2.execution_gate import verified_source,issue_job
    manifest,manifest_sha=verified_source()
    if a.phase=='controls' and a.level==3:raise ValueError('Only the archived finest reference comparison is specified at level 3')
    out=SIM/'runs/adi_kinetic_extension_v1'/a.name
    jobdir=SIM/'independent_audit/public_reproduction_jobs'/a.name
    if out.exists() or jobdir.exists():raise FileExistsError('Choose a new run name; no existing output is replaced')
    job={'job_id':a.name,'method_id':'adi_kinetic_extension_v1','phase':a.phase,
         'cases':['B','V','I'] if a.phase=='reference' else PRIMARY_CONTROLS,
         'level':a.level,'dt_s':a.dt,'pressure_horizon_s':54000.,'stop_time_s':54000.,
         'interior_shape':[253*2**a.level-1,122*2**a.level-1],
         'clock_profile':'candidate160','numba_threads':a.threads,'blas_threads':2,
         'output_relative_to_stage':out.relative_to(SIM).as_posix(),
         'minimum_available_ram_bytes':2*1024**3}
    sealed=json.loads((ROOT/'SOURCE_CONTEXT_SHA256.json').read_text())
    reference=None
    if a.phase=='controls':
        if not a.reference:raise ValueError('Controls require --reference to a completed new reference in this same environment')
        reference=(SIM/a.reference).resolve()
        if not reference.is_relative_to(SIM):raise ValueError('Reference must remain inside simulation/')
        data=json.loads((reference/'summary.json').read_text())
        if data.get('full15h_result') is not True or data.get('all_call_guards_passed') is not True or data.get('phase')!='reference':raise ValueError('Reference is not a completed guarded reference run')
        if data.get('source_manifest_sha256')!=manifest_sha or data.get('level')!=a.level or data['parameters']['dt']!=a.dt:raise ValueError('Reference source, mesh or step differs')
        if Path(data['runtime']['executable']).resolve()!=Path(sys.executable).resolve() or data['runtime']['threads']!=str(a.threads):raise ValueError('Run a fresh reference with this executable and worker count')
        job['reference_relative_to_stage']=reference.relative_to(SIM).as_posix()
        for n in ['summary.json','forcing.npz','flow_snapshots.npz']:sealed[(reference/n).relative_to(SIM).as_posix()]=sha(reference/n)
    elif a.reference:raise ValueError('--reference only applies to controls')
    review=SIM/'independent_audit/production_v2_combined_source_review_01.json'
    review_data=json.loads(review.read_text())
    if review_data.get('production_source_review_passed') is not True or review_data.get('source_manifest_sha256')!=manifest_sha:raise ValueError('The archived independent source review does not qualify this implementation')
    # This is a new reader-declared reproduction request using the existing
    # qualified implementation, not a claim of new independent source review.
    jobdir.mkdir(parents=True)
    resource=jobdir/'resource.json'
    write(resource,{'resource_slot_authorized':True,'numeric_groups_after_launch':1,
                    'numba_workers_after_launch':a.threads,'job_id':a.name,
                    'reader_declares_one_job_at_a_time':True})
    approval=jobdir/'execution_request.json';spec=jobdir/'job.json'
    write(approval,{'authorized':True,'role':'full_campaign','method_id':'adi_kinetic_extension_v1',
         'source_manifest_sha256':manifest_sha,'source_review':{'relative_to_stage':review.relative_to(SIM).as_posix(),'sha256':sha(review)},
         'job':job,'sealed_inputs':sealed,
         'resource_slot':{'relative_to_stage':resource.relative_to(SIM).as_posix(),'sha256':sha(resource)},
         'purpose':'Reader-declared reproduction with unchanged independently reviewed numerical source; no new source qualification is asserted'})
    write(spec,job)
    permit=issue_job(approval,job)
    assert permit.expected_shape==tuple(job['interior_shape'])
    base=jobdir.relative_to(SIM).as_posix()
    command=[sys.executable,'-m','solver_adi_kinetic_extension_v2.launch_full15h','--job-spec',base+'/job.json',
             '--execution-approval',base+'/execution_request.json','--launch-record',base+'/launch.json']
    result={'prepared':True,'PDE_simulations_run':False,'phase':a.phase,'cases':job['cases'],
            'working_directory':str(SIM),'command':command,'new_output':str(out),
            'source_manifest_sha256':manifest_sha,'native_source_files_unchanged':True}
    write(jobdir/'prepared.json',result)
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True);p.add_argument('--phase',choices=['reference','controls'],required=True)
    p.add_argument('--level',type=int,choices=[1,2,3],required=True)
    p.add_argument('--dt',type=float,choices=[2.,4.],required=True)
    p.add_argument('--threads',type=int,choices=[4,8],default=4)
    p.add_argument('--reference',help='Completed new reference directory relative to simulation/')
    p.add_argument('--one-job-at-a-time',action='store_true')
    a=p.parse_args();print(json.dumps(prepare(a),indent=2))
if __name__=='__main__':main()
