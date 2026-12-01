"""Freeze source/fixture/protocol provenance before bounded one-step tests."""
from pathlib import Path
import ast,hashlib,json,subprocess,sys
HERE=Path(__file__).resolve().parent;STAGE=HERE.parents[1];FROZEN=STAGE/'solver_frozen_v1'
PROTOCOLS={
 'independent_audit/transport_prototype_source_smalltest_protocol_v1.json':'572dcd0707d63deca595aa1b98e78be0a9698ef37da6f9259a544c031e4a39e8',
 'independent_audit/transport_prototype_methods_artifact_clock_addendum_01.json':'807061d1f29b8902d17dec1044d86952c406fd6a44d32d070573a7c948c26a3c',
 'independent_audit/transport_prototype_boundary_artifact_addendum_02.json':'f488853cd866b4e7c7d284c9d7a3cfcb384bb5809a509b5dc97b9e0543855cef',
 'independent_audit/shared_reaction_c11_review_02/shared_scalar_review.json':'b7eab691ddf4ce320d63c81145df149f76b393eab7c3a9de9c62f31f149d41f0'}
SCALAR_SHA='c11a2734a7391b3032742d3e0b6e487c51eecbe40e6683e885042a85ceaa2718'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    target=HERE/'extension_source_manifest.json'
    if target.exists():raise FileExistsError(target)
    for path,digest in PROTOCOLS.items():
        if sha(STAGE/path)!=digest:raise ValueError('Protocol/review differs: '+path)
    if sha(HERE/'reaction_stable.py')!=SCALAR_SHA:raise ValueError('Shared copied source is not approved c11a')
    for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    check=subprocess.run([sys.executable,str(HERE/'prepare_extension_source.py'),'--check'],capture_output=True,text=True)
    if check.returncode:raise ValueError(check.stdout+check.stderr)
    frozen={p.relative_to(FROZEN).as_posix():sha(p) for p in FROZEN.rglob('*.py')}
    if frozen!=json.loads((STAGE/'solver_frozen_v1_manifest.json').read_text())['frozen_sources']:raise ValueError('Historical frozen tree changed')
    source_files=list(HERE.glob('*.py'))+[HERE/'extension_api_template.txt',HERE/'fixtures_small.npz',HERE/'shared_scalar_provenance.json']
    result={'source_version':3,'status':'Frozen before bounded scalar/dense one-step tests; no outcome or efficacy claim',
        'sources':{p.name:sha(p) for p in source_files},'protocol_and_review_inputs':PROTOCOLS,
        'transitive_frozen_sources':frozen,'shared_frozen_copy_sha256':SCALAR_SHA,
        'operator_exact_generator_reconstruction_verified':True,'operator_diff_sha256':sha(HERE/'adi_extension_transport.diff'),
        'declared_changes':'Rate-only effective nonnegative argument, branch-integrated stable transfer, explicit scalar status/completion/domain/pivot guards and read-only diagnostics',
        'preserved_ADI_spatial_clock':'delta*(Xmid+Ystart),delta*(Xmid+Yend)',
        'new_candidate_clock':'160s post-switch startup, quarter first argument; original800s initial startup',
        'raw_aqueous_clipping':False,'exact_raw_aqueous_positivity_claimed':False,
        'max_authorized_synthetic_grid':[32,24],'authorized_steps_per_case':1,
        'method_PDE_execution_authorized':False,'full_campaign_authorized':False,'method_selected':False,
        'publication_outcomes':False,'no_original_files_changed':True,
        'previous_pre_execution_manifest_sha256':'a90eeafc7d62dd4e2c874f8d1bdcaf67c124076e89678c13bb86793e939781a5',
        'previous_source_archive_map_sha256':sha(HERE/'source_sealed_v2/sealed_source_path_map.json'),
        'previous_source_archive_map_relative_to_stage':'verification/adi_extension_prototype_v1/source_sealed_v2/sealed_source_path_map.json'}
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'manifest_sha256':sha(target),'source_count':len(source_files),'shared_scalar_sha256':SCALAR_SHA}))
if __name__=='__main__':main()
