"""Prepare NEW source files only; never import Model/Pressure or run kernels."""
from pathlib import Path
import ast,hashlib,json,shutil
HERE=Path(__file__).resolve().parent;STAGE=HERE.parents[1]
AUTH=HERE/'authorization_v1.json'
AUTH_SHA='f8d474a54c875700b1e89bf2c8f75ae0d056fc5f3ef3aa16dc1512923697a007'
PROTO=STAGE/'verification/adi_extension_prototype_v1';FROZEN=STAGE/'solver_frozen_v1'
DEST=STAGE/'solver_adi_kinetic_extension_v1'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def function(path,name):
    source=path.read_text(encoding='utf-8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)
def main():
    if sha(AUTH)!=AUTH_SHA:raise ValueError('Written source authorization differs')
    auth=json.loads(AUTH.read_text())
    for name,digest in auth['immutable_inputs'].items():
        if sha(STAGE/name)!=digest:raise ValueError('Immutable proof changed: '+name)
    m=json.loads((PROTO/'extension_source_manifest.json').read_text())
    for name,digest in m['sources'].items():
        if sha(PROTO/name)!=digest:raise ValueError('Approved prototype changed: '+name)
    if DEST.exists():raise FileExistsError(DEST)
    DEST.mkdir()
    origins={}
    libraries=['base/storage_transport.py','base/legacy/blocked_base.py','base/legacy/blocked_transport.py',
        'base/legacy/blocked_solver.py','base/legacy/reference_solver.py','base/legacy/pressure_implicit.py',
        'base/legacy/floating_point.py','base/legacy/worker_floating_point.py','steady_reference.py']
    for name in libraries:
        source=FROZEN/name;target=DEST/name;target.parent.mkdir(parents=True,exist_ok=True)
        body=source.read_bytes();change='Byte-identical library copy'
        if name=='base/legacy/blocked_solver.py':
            text=body.decode('utf-8');marker="if __name__=='__main__':"
            text=text[:text.index(marker)]+marker+"\n    raise PermissionError('Legacy standalone execution disabled; use the independently gated production driver')\n"
            body=text.encode('utf-8');change='All library definitions retained; old standalone CLI disabled in NEW copy only'
        target.write_bytes(body)
        origins[name]={'source_relative_to_stage':source.relative_to(STAGE).as_posix(),'source_sha256':sha(source),
            'copy_sha256':sha(target),'change':change}
    for name in ('reaction_stable.py',):
        shutil.copyfile(PROTO/name,DEST/name)
        origins[name]={'source_relative_to_stage':(PROTO/name).relative_to(STAGE).as_posix(),
            'source_sha256':sha(PROTO/name),'copy_sha256':sha(DEST/name),'change':'Exact approved c11a copy'}
    for parent in (DEST,DEST/'base',DEST/'base/legacy'):
        (parent/'__init__.py').write_text('"""Isolated production-source preparation; actual execution requires independent approval."""\n')
    guards=(PROTO/'extension_diagnostics.py').read_text(encoding='utf-8')
    guards=guards[:guards.index('\ndef bits(value):')]
    guards=guards.replace('from base.storage_transport import _finish as frozen_finish','from .base.storage_transport import _finish as frozen_finish')
    guards=guards.replace('from reaction_stable import negative_nonzero','from .reaction_stable import negative_nonzero')
    (DEST/'guard_support.py').write_text(guards,encoding='utf-8')
    origins['guard_support.py']={'source_relative_to_stage':(PROTO/'extension_diagnostics.py').relative_to(STAGE).as_posix(),
        'source_sha256':sha(PROTO/'extension_diagnostics.py'),'copy_sha256':sha(DEST/'guard_support.py'),
        'change':'Exact approved compiled guard definitions, package-relative imports; no Decimal reference loops'}
    parameter_source='import math\nimport numpy as np\n\n'+function(FROZEN/'reaction_controls.py','parameters_with_controls')+'\n'
    (DEST/'kinetic_parameters.py').write_text(parameter_source,encoding='utf-8')
    startup=function(FROZEN/'base/legacy/corrected_solver.py','startup_steps')
    clock=function(FROZEN/'run_mechanisms.py','make_schedule')
    clock=clock.replace('restart,_=startup_steps(dt,end=40.,initial=1e-4*(dt/4))',
        'restart,_=startup_steps(dt,end=160.,initial=.25*1e-4*(dt/4))')
    clock=clock.replace('t=switch;epoch=switch;ramp_end=40.;local_count=0',
        't=switch;epoch=switch;ramp_end=160.;local_count=0')
    source='''"""Shared predeclared160s clock; algebra only, no Model/Pressure import."""
import math
import numpy as np
FIXED_TIMES=(0.,1800.,3600.,7200.,18000.,18360.,21600.,36000.,54000.)
PROFILE={'name':'candidate160','initial_startup_s':800.,'restart_start_s':18000.,
    'restart_duration_s':160.,'restart_first_argument_scale':.25,'source_jump_smoothed':False}

'''+startup+'\n\n'+clock+'\n'
    (DEST/'clock.py').write_text(source,encoding='utf-8')
    config=json.loads((STAGE/'reference_config.json').read_text())
    prepared={'method_id':'adi_kinetic_extension_v1','source_preparation_only':True,
        'frozen_reference_config_relative_to_stage':'reference_config.json','frozen_reference_config_sha256':sha(STAGE/'reference_config.json'),
        'Dref_m2_s':config['Dref_m2_s'],'Dref_interpretation':'Prespecified historical scalar; no accepted historical baseline or new weighted-mean claim',
        'inlet_width_m':.04,'downstream_pressure':'ambient p0','computational_length_m':64.,
        'duration_s':54000.,'washout_switch_time_s':18000.,'candidate_clock':{'initial_s':800.,'restart_s':160.,'restart_argument_scale':.25},
        'passive_desorption_kd_s_inv':config['passive_desorption_kd_s_inv'],
        'full_campaign_authorized':False,'method_PDE_pilot_authorized':False}
    (DEST/'physical_policy.json').write_text(json.dumps(prepared,indent=2)+'\n')
    req=FROZEN/'base/legacy/requirements.txt'
    if req.exists():shutil.copyfile(req,DEST/'requirements.txt')
    (DEST/'source_origins.json').write_text(json.dumps({'authorization_sha256':AUTH_SHA,'origins':origins},indent=2)+'\n')
    print(json.dumps({'new_source_directory':str(DEST),'libraries_copied':len(libraries),'no_Model_or_Pressure_constructed':True}))
if __name__=='__main__':main()
