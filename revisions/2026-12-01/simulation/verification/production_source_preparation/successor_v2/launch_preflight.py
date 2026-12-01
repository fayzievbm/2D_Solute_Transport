"""One owned bounded preflight group in the coordinator's reserved4worker slot."""
from pathlib import Path
import ctypes,hashlib,json,os,subprocess,sys
HERE=Path(__file__).resolve().parent;STAGE=HERE.parents[2]
sys.path.insert(0,str(STAGE))
from solver_adi_kinetic_extension_v2.execution_gate import verified_source,PREPARATION_SHA

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest,digest=verified_source()
class Status(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
        ('total_physical','available_physical','total_pagefile','available_pagefile','total_virtual','available_virtual','extended')]
s=Status();s.length=ctypes.sizeof(s)
if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise ctypes.WinError()
if s.available_physical<2*1024**3:raise MemoryError('Need at least2GiB actual RAM before the bounded child')
recorddir=HERE.parent/'launch_records/preflight_v2_02'
output=HERE.parent/'results/preflight_v2_02'
if recorddir.exists() or output.exists():raise FileExistsError('No preflight overwrite or automatic retry')
recorddir.mkdir(parents=True)
launch=recorddir/'immutable_launch.json'
args=['--output',str(output),'--launch',str(launch)]
command=[sys.executable,'-m','solver_adi_kinetic_extension_v2.preflight',*args]
consumer_argv=[str(STAGE/'solver_adi_kinetic_extension_v2/preflight.py'),*args]
env=os.environ.copy();env.update(NUMBA_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='4',
    NUMBA_CACHE_DIR=str(STAGE.parents[1]/'.p2'))
receipt={'status':'finalized_before_process_creation','role':'bounded_one_step_preflight',
    'source_manifest_sha256':digest,'preparation_authorization_sha256':PREPARATION_SHA,'fixture_ids':manifest['preflight_fixture_ids'],
    'executable':sys.executable,'argv':consumer_argv,'child_command':command,'cwd':str(STAGE),
    'numba_threads':4,'blas_threads':2,'available_ram_before_bytes':int(s.available_physical),
    'coordinator_resource_authority':'Root and auditor reserved one external4Numba group during two serial4worker benchmark groups; max3groups/20workers',
    'declared_groups_after_launch_max':3,'declared_numba_workers_after_launch_max':12,
    'environment':{k:env[k] for k in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_CACHE_DIR')},
    'launcher_sha256':sha(Path(__file__)),'Model_Pressure_large_grid_trajectory_authorized':False,'automatic_retry':False}
launch.write_text(json.dumps(receipt,indent=2)+'\n')
child=subprocess.Popen(command,cwd=STAGE,env=env,creationflags=subprocess.CREATE_NO_WINDOW,
    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
controller={'status':'running','owned_child_PID':child.pid,'launcher_PID':os.getpid(),'immutable_launch_sha256':sha(launch)}
(recorddir/'controller_start.json').write_text(json.dumps(controller,indent=2)+'\n');print(json.dumps(controller),flush=True)
with (recorddir/'stdout_stderr.log').open('w',encoding='utf-8') as log:
    for line in child.stdout:log.write(line);log.flush();print(line,end='',flush=True)
code=child.wait();(recorddir/'controller_closed.json').write_text(json.dumps(dict(controller,status='closed',exit_code=code),indent=2)+'\n')
sys.exit(code)
