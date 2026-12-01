"""Source/preflight gates; real Model/Pressure work needs a later approval.

No actual-model approval is supplied or created by this module. Gate checks
precede output creation and constructors; launchers must check before children.
"""
from dataclasses import dataclass,field
from pathlib import Path
import hashlib,json,os,sys,platform,struct,importlib.metadata as md

HERE=Path(__file__).resolve().parent;STAGE=HERE.parent
PREPARATION=STAGE/'verification/production_source_preparation/authorization_v1.json'
PREPARATION_SHA='f8d474a54c875700b1e89bf2c8f75ae0d056fc5f3ef3aa16dc1512923697a007'
METHOD_ID='adi_kinetic_extension_v1'
_ISSUER=object();_PREFLIGHT_ISSUED=set()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def verified_source():
    path=HERE/'production_source_manifest.json'
    manifest=json.loads(path.read_text())
    if sha(PREPARATION)!=PREPARATION_SHA:raise PermissionError('Written source-preparation authorization differs')
    for name,digest in manifest['source_files'].items():
        if sha(HERE/name)!=digest:raise PermissionError('Prepared source changed: '+name)
    for name,digest in manifest['immutable_inputs'].items():
        if sha(STAGE/name)!=digest:raise PermissionError('Pinned proof/config changed: '+name)
    runtime=json.loads((HERE/'runtime_policy.json').read_text())
    if sys.platform!=runtime['verified_platform'] or platform.machine().lower() not in ('amd64','x86_64') or struct.calcsize('P')!=8:
        raise PermissionError('Unreviewed platform/architecture for the c11a integer barrier and original FP contexts')
    if platform.python_version()!=runtime['python_version'] or {k:md.version(k) for k in runtime['packages']}!=runtime['packages']:
        raise PermissionError('Numerical/Python runtime differs from the frozen verification policy')
    return manifest,sha(path)

def _under_stage(value):
    path=(STAGE/value).resolve()
    if not path.is_relative_to(STAGE.resolve()):raise PermissionError('Approval input leaves the isolated stage')
    return path

@dataclass(frozen=True)
class ExecutionPermit:
    role:str
    manifest_sha256:str
    identity:str
    expected_shape:tuple|None
    cases:tuple
    numba_threads:int
    blas_threads:int
    approval_path:str
    approval_sha256:str
    _issuer:object=field(repr=False,compare=False)
    _uses:list=field(default_factory=lambda:[0],repr=False,compare=False)

    def check_call(self,shape,reaction_is_default):
        if self._issuer is not _ISSUER:raise PermissionError('Unissued execution permit')
        if os.environ.get('NUMBA_NUM_THREADS')!=str(self.numba_threads) or os.environ.get('OPENBLAS_NUM_THREADS')!=str(self.blas_threads):
            raise PermissionError('Actual backend differs from the sealed permit')
        from numba import get_num_threads
        if get_num_threads()!=self.numba_threads:raise PermissionError('Actual Numba worker count differs from the permit')
        if self.role=='bounded_one_step_preflight':
            if len(shape)!=2 or not(1<=shape[0]<=32 and 1<=shape[1]<=24):raise PermissionError('Preflight grid exceeds32x24')
            if self._uses[0]:raise PermissionError('Preflight permits are single-call; no trajectories or retries')
            self._uses[0]+=1
        elif self.role in ('actual_model_pilot','full_campaign'):
            if tuple(shape)!=self.expected_shape:raise PermissionError('Actual grid differs from the specific approval')
            if not reaction_is_default:raise PermissionError('Production permits require the exact reviewed default c11a callback')
        else:raise PermissionError('Unsupported runtime role')

def validate_preflight_launch(launch_path):
    manifest,digest=verified_source();launch_path=Path(launch_path).resolve()
    if not launch_path.is_relative_to(STAGE.resolve()):raise PermissionError('Preflight launch receipt outside stage')
    launch=json.loads(launch_path.read_text())
    if launch.get('status')!='finalized_before_process_creation' or launch.get('role')!='bounded_one_step_preflight':
        raise PermissionError('Immutable prechild preflight receipt required')
    if launch.get('source_manifest_sha256')!=digest or launch.get('preparation_authorization_sha256')!=PREPARATION_SHA:
        raise PermissionError('Preflight source/authorization pin differs')
    if launch.get('numba_threads')!=4 or launch.get('blas_threads')!=2 or launch.get('available_ram_before_bytes',0)<2*1024**3:
        raise PermissionError('Preflight backend/resource gate failed')
    if Path(launch['executable']).resolve()!=Path(sys.executable).resolve() or launch['argv']!=sys.argv:
        raise PermissionError('Actual preflight executable/argv differs')
    if tuple(launch.get('fixture_ids',()))!=tuple(manifest['preflight_fixture_ids']):raise PermissionError('Frozen fixture declaration differs')
    return manifest,digest,launch_path,launch

def issue_preflight(launch_path,fixture_id):
    manifest,digest,launch_path,launch=validate_preflight_launch(launch_path)
    if fixture_id not in manifest['preflight_fixture_ids'] or fixture_id not in launch['fixture_ids']:
        raise PermissionError('Undeclared one-step fixture')
    key=(sha(launch_path),fixture_id)
    if key in _PREFLIGHT_ISSUED:raise PermissionError('Fixture permit already issued; no silent replay')
    _PREFLIGHT_ISSUED.add(key)
    return ExecutionPermit('bounded_one_step_preflight',digest,fixture_id,None,(),4,2,
        str(launch_path),sha(launch_path),_ISSUER)

def issue_job(approval_path,requested):
    """Future independently approved specific job; no approval exists by default."""
    manifest,digest=verified_source();approval_path=Path(approval_path).resolve()
    if not approval_path.is_relative_to((STAGE/'independent_audit').resolve()):
        raise PermissionError('Actual-model approval must be independently sealed under independent_audit')
    approval=json.loads(approval_path.read_text())
    role=approval.get('role')
    if approval.get('authorized') is not True or role not in ('actual_model_pilot','full_campaign'):
        raise PermissionError('No specific actual-model/pilot/campaign execution authorization')
    if approval.get('method_id')!=METHOD_ID or approval.get('source_manifest_sha256')!=digest:
        raise PermissionError('Execution approval is for another source/method')
    review=approval['source_review'];review_path=_under_stage(review['relative_to_stage'])
    if not review_path.is_relative_to((STAGE/'independent_audit').resolve()) or sha(review_path)!=review['sha256']:
        raise PermissionError('Independent source review pin differs')
    reviewed=json.loads(review_path.read_text())
    if reviewed.get('production_source_review_passed') is not True or reviewed.get('source_manifest_sha256')!=digest:
        raise PermissionError('Independent production-source review is incomplete')
    job=approval['job']
    if requested!=job:raise PermissionError('Requested job differs from its specific immutable approval')
    required={'job_id','method_id','phase','cases','level','dt_s','pressure_horizon_s','stop_time_s','interior_shape','clock_profile','numba_threads','blas_threads','output_relative_to_stage'}
    allowed=required|{'reference_relative_to_stage','minimum_available_ram_bytes'}
    if not required.issubset(job) or set(job)-allowed:raise PermissionError('Missing/unknown specific-job fields; physical overrides are not accepted')
    if type(job['level']) is not int or job['level']<0:raise PermissionError('Nonnegative integer mesh level required')
    from .case_schema import validate_cases
    validate_cases(job.get('phase'),job.get('cases',[]))
    if job.get('pressure_horizon_s')!=54000. or job.get('method_id')!=METHOD_ID or job.get('clock_profile')!='candidate160':
        raise PermissionError('Physical horizon/method/shared160 clock differs')
    if job.get('numba_threads') not in (4,8) or job.get('blas_threads')!=2:raise PermissionError('Undeclared production backend')
    if not(0.<job.get('stop_time_s',0.)<=54000.) or role=='full_campaign' and job['stop_time_s']!=54000.:
        raise PermissionError('Incomplete/full-run role mismatch')
    dt=job.get('dt_s',0.)
    if type(dt) not in (float,int) or not(0.<dt<=4.):raise PermissionError('Approved finite positive timestep <=4s required')
    root=STAGE/('pilots' if role=='actual_model_pilot' else 'runs')/METHOD_ID
    output=_under_stage(job['output_relative_to_stage'])
    if not output.is_relative_to(root.resolve()):raise PermissionError('Actual outputs must stay in the isolated new-method role directory')
    for name,d in approval.get('sealed_inputs',{}).items():
        if sha(_under_stage(name))!=d:raise PermissionError('Execution input proof differs: '+name)
    if job.get('phase')=='controls':
        reference=job.get('reference_relative_to_stage')
        if not reference:raise PermissionError('Controls require a specific fresh BVI reference')
        for filename in ('summary.json','forcing.npz','flow_snapshots.npz'):
            key=Path(reference,filename).as_posix()
            if key not in approval.get('sealed_inputs',{}):raise PermissionError('Execution approval must pin the fresh reference '+filename)
    shape=tuple(job['interior_shape'])
    if len(shape)!=2 or min(shape)<1:raise PermissionError('Invalid approved grid')
    return ExecutionPermit(role,digest,job['job_id'],shape,tuple(job['cases']),job['numba_threads'],job['blas_threads'],
        str(approval_path),sha(approval_path),_ISSUER)

def require_call(permit,shape,reaction_is_default):
    if not isinstance(permit,ExecutionPermit):raise PermissionError('No operator execution permit; preparation alone never authorizes model runs')
    permit.check_call(shape,reaction_is_default)

def require_actual_context(permit,job):
    if not isinstance(permit,ExecutionPermit) or permit._issuer is not _ISSUER or permit.role not in ('actual_model_pilot','full_campaign'):
        raise PermissionError('Actual-model context was not independently issued')
    if sha(Path(permit.approval_path))!=permit.approval_sha256:raise PermissionError('Actual execution approval changed')
    approval=json.loads(Path(permit.approval_path).read_text())
    if approval.get('authorized') is not True or approval.get('role')!=permit.role or approval.get('job')!=job:
        raise PermissionError('Actual context/approval/job differs')
