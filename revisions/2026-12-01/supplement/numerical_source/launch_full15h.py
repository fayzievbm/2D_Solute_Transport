"""SOURCE ONLY: actual jobs require a later independently sealed approval.

All source/job/resource checks precede launch-record creation and child
creation. This module never creates an execution approval or retries a job.
"""
from pathlib import Path
import argparse,ctypes,json,os,subprocess,sys
from .execution_gate import HERE,STAGE,issue_job,sha

def available_ram():
    if sys.platform!='win32':raise PermissionError('This production runtime is currently verified for Windowsx64 only')
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('total_physical','available_physical','total_pagefile','available_pagefile','total_virtual','available_virtual','extended')]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise ctypes.WinError()
    return int(s.available_physical)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema',action='store_true');p.add_argument('--job-spec');p.add_argument('--execution-approval');p.add_argument('--launch-record')
    a=p.parse_args(argv)
    if a.schema:
        print((HERE/'job_definition_schema.json').read_text());return 0
    if not(a.job_spec and a.execution_approval and a.launch_record):raise PermissionError('No actual production launch authorized by source preparation')
    spec=Path(a.job_spec).resolve();approval=Path(a.execution_approval).resolve();job=json.loads(spec.read_text())
    if not spec.is_relative_to(STAGE.resolve()):raise PermissionError('Job spec must remain project-relative within the isolated stage')
    permit=issue_job(approval,job)
    # Resource slot is a specific coordinator receipt; never infer ownership
    # by scanning or signalling other processes.
    definition=json.loads(approval.read_text());slot=definition['resource_slot']
    slot_path=(STAGE/slot['relative_to_stage']).resolve()
    if not slot_path.is_relative_to(STAGE.resolve()) or sha(slot_path)!=slot['sha256']:raise PermissionError('Resource slot pin differs')
    resource=json.loads(slot_path.read_text())
    if resource.get('resource_slot_authorized') is not True or not(1<=resource.get('numeric_groups_after_launch',99)<=3) or not(permit.numba_threads<=resource.get('numba_workers_after_launch',99)<=20):
        raise PermissionError('No valid <=3group/<=20worker launch slot')
    if resource.get('job_id')!=job['job_id']:raise PermissionError('Resource slot belongs to another job')
    ram=available_ram()
    if ram<max(2*1024**3,job.get('minimum_available_ram_bytes',0)):raise MemoryError('Insufficient actual RAM before child creation')
    output=(STAGE/job['output_relative_to_stage']).resolve()
    if not output.is_relative_to(STAGE.resolve()) or output.exists():raise FileExistsError('Existing/outside scientific output forbidden')
    record=Path(a.launch_record).resolve()
    if not record.is_relative_to(STAGE.resolve()) or record.is_relative_to(output) or record.exists():raise FileExistsError('New external launch record required')
    child_args=['--job-spec',str(spec),'--execution-approval',str(approval),'--invocation',str(record)]
    command=[sys.executable,'-m','solver_adi_kinetic_extension_v2.run_full15h',*child_args]
    consumer_argv=[str(HERE/'run_full15h.py'),*child_args]
    env=os.environ.copy();env['NUMBA_NUM_THREADS']=str(permit.numba_threads);env['OPENBLAS_NUM_THREADS']='2';env['OMP_NUM_THREADS']=str(permit.numba_threads)
    env.setdefault('NUMBA_CACHE_DIR',str(STAGE.parents[1]/'.pac_prod2'))
    receipt=dict(status='finalized_before_process_creation',job=job,source_manifest_sha256=permit.manifest_sha256,
        execution_approval_sha256=permit.approval_sha256,job_spec_sha256=sha(spec),resource_slot_sha256=sha(slot_path),
        executable=sys.executable,argv=consumer_argv,child_command=command,cwd=str(STAGE),available_ram_before_bytes=ram,
        numba_threads=permit.numba_threads,blas_threads=2,environment={k:env[k] for k in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_CACHE_DIR')},
        launcher_sha256=sha(Path(__file__)),automatic_retry=False)
    # FIRST filesystem output of this launcher, after independent execution,
    # physical/source/job/slot/RAM gates. Immutable after process creation.
    record.parent.mkdir(parents=True,exist_ok=True);record.write_text(json.dumps(receipt,indent=2)+'\n')
    child=subprocess.Popen(command,cwd=STAGE,env=env,creationflags=subprocess.CREATE_NO_WINDOW,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    controller=dict(status='running',owned_child_PID=child.pid,launcher_PID=os.getpid(),immutable_invocation_sha256=sha(record))
    start=record.with_name(record.stem+'_controller_start.json');start.write_text(json.dumps(controller,indent=2)+'\n')
    print(json.dumps(controller),flush=True)
    with record.with_name(record.stem+'_stdout_stderr.log').open('w',encoding='utf-8') as log:
        for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
    code=child.wait();record.with_name(record.stem+'_controller_closed.json').write_text(json.dumps(dict(controller,status='closed',exit_code=code),indent=2)+'\n')
    return code

if __name__=='__main__':sys.exit(main())
