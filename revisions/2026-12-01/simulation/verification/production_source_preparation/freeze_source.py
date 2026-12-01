"""Static production-source/fixture/proof freeze; no numerical imports."""
from pathlib import Path
import ast,copy,hashlib,json
HERE=Path(__file__).resolve().parent;STAGE=HERE.parents[1]
DEST=STAGE/'solver_adi_kinetic_extension_v1';PROTO=STAGE/'verification/adi_extension_prototype_v1';FROZEN=STAGE/'solver_frozen_v1'
INPUTS={
 'verification/production_source_preparation/authorization_v1.json':'f8d474a54c875700b1e89bf2c8f75ae0d056fc5f3ef3aa16dc1512923697a007',
 'verification/adi_extension_prototype_v1/extension_source_manifest.json':'7db4a5ed794ce6bb8ed8b359b17124c024e7da3f26d1fa8b62cb4352bab5f571',
 'independent_audit/ADI_extension_v3_source_smalltest_review.json':'bf6f168adb5382ab0d14a32bdf2b13b84798bdd9210e5acc8628f6a5956a1ffd',
 'independent_audit/shared_reaction_c11_review_02/shared_scalar_review.json':'b7eab691ddf4ce320d63c81145df149f76b393eab7c3a9de9c62f31f149d41f0',
 'independent_audit/transport_prototype_methods_artifact_clock_addendum_01.json':'807061d1f29b8902d17dec1044d86952c406fd6a44d32d070573a7c948c26a3c',
 'independent_audit/transport_prototype_boundary_artifact_addendum_02.json':'f488853cd866b4e7c7d284c9d7a3cfcb384bb5809a509b5dc97b9e0543855cef',
 'independent_audit/fast_artifact_bound_contract_v1.json':'335914d67af0a798cf655f6e4e4bed50d5fc8e267a10c7fc5e54b9cf6c4055c9',
 'independent_audit/fast_artifact_bound_safety_margin_addendum_01.json':'ca552eff6e7a19154f5301eb9e71686adcbf9abdef56096e311a75b480a7bd41'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def functions(p):return {n.name:n for n in ast.parse(p.read_text(encoding='utf-8')).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
def dump(n):return ast.dump(n,include_attributes=False)

class UndoClock(ast.NodeTransformer):
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        if any(isinstance(t,ast.Name) and t.id=='ramp_end' for t in node.targets) and isinstance(node.value,ast.Constant) and node.value.value==160.:
            node.value=ast.Constant(value=40.)
        return node
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if isinstance(node.func,ast.Name) and node.func.id=='startup_steps':
            for k in node.keywords:
                if k.arg=='end' and isinstance(k.value,ast.Constant) and k.value.value==160.:k.value=ast.Constant(value=40.)
                if k.arg=='initial' and isinstance(k.value,ast.BinOp) and isinstance(k.value.left,ast.BinOp) and isinstance(k.value.left.left,ast.Constant) and k.value.left.left.value==.25:
                    # .25*1e-4*(dt/4) -> 1e-4*(dt/4), preserving grouping.
                    k.value=ast.BinOp(left=k.value.left.right,op=ast.Mult(),right=k.value.right)
        return node

def main():
    target=DEST/'production_source_manifest.json'
    if target.exists():
        preserved=HERE/'archives/preflight_attempt1/solver_adi_kinetic_extension_v1/production_source_manifest.json'
        if sha(target)!=sha(preserved):raise ValueError('Only exact archived attempt1 manifest may be superseded')
    for name,digest in INPUTS.items():
        if sha(STAGE/name)!=digest:raise ValueError('Pinned written proof differs: '+name)
    proto_manifest=json.loads((PROTO/'extension_source_manifest.json').read_text())
    for name,digest in proto_manifest['sources'].items():
        if sha(PROTO/name)!=digest:raise ValueError('Approved prototype source changed: '+name)
        INPUTS[(PROTO/name).relative_to(STAGE).as_posix()]=digest
    actual_frozen={p.relative_to(FROZEN).as_posix():sha(p) for p in FROZEN.rglob('*.py')}
    declared=json.loads((STAGE/'solver_frozen_v1_manifest.json').read_text())['frozen_sources']
    if actual_frozen!=declared:raise ValueError('Original frozen scientific source changed')
    INPUTS['solver_frozen_v1_manifest.json']=sha(STAGE/'solver_frozen_v1_manifest.json')
    INPUTS['reference_config.json']=sha(STAGE/'reference_config.json')
    for name,digest in actual_frozen.items():INPUTS['solver_frozen_v1/'+name]=digest
    for path in HERE.glob('*.py'):INPUTS[path.relative_to(STAGE).as_posix()]=sha(path)
    INPUTS[(HERE/'production_api_template.txt').relative_to(STAGE).as_posix()]=sha(HERE/'production_api_template.txt')
    old=functions(PROTO/'adi_extension_transport.py');new=functions(DEST/'transport_control.py')
    proofs={name+'_AST_exact_approved':dump(old[name])==dump(new[name]) for name in ('_observe','_sum_events','_gross_boundaries','_fixed_stages','_matched_stages')}
    oldguards=functions(PROTO/'extension_diagnostics.py');newguards=functions(DEST/'guard_support.py')
    proofs.update({name+'_AST_exact_approved':dump(oldguards[name])==dump(newguards[name]) for name in newguards})
    proofs['default_scalar_byte_exact']=sha(DEST/'reaction_stable.py')=='c11a2734a7391b3032742d3e0b6e487c51eecbe40e6683e885042a85ceaa2718'
    before=functions(FROZEN/'base/legacy/blocked_solver.py');after=functions(DEST/'base/legacy/blocked_solver.py')
    proofs['all_geometry_Model_library_definitions_AST_exact']=set(before)==set(after) and all(dump(before[k])==dump(after[k]) for k in before)
    proofs['startup_steps_AST_exact']=dump(functions(FROZEN/'base/legacy/corrected_solver.py')['startup_steps'])==dump(functions(DEST/'clock.py')['startup_steps'])
    clock=copy.deepcopy(functions(DEST/'clock.py')['make_schedule']);clock=UndoClock().visit(clock)
    proofs['clock_only_declared160_quarter_changes']=dump(clock)==dump(functions(FROZEN/'run_mechanisms.py')['make_schedule'])
    proofs['kinetic_parameter_setup_AST_exact']=dump(functions(DEST/'kinetic_parameters.py')['parameters_with_controls'])==dump(functions(FROZEN/'reaction_controls.py')['parameters_with_controls'])
    scan=functions(DEST/'fast_artifacts.py')['_support_scan']
    proofs['support_scan_serial_no_parallel_merge']=not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='prange' for n in ast.walk(scan))
    expected={'area':'vx[i] * vy[j]','barea':'area * B[i, j]','anew':'sums[sign, 0] + area','bnew':'sums[sign, 1] + barea'}
    assignments={t.id:ast.unparse(n.value) for n in ast.walk(scan) if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
    proofs['source_product_and_positive_reduction_graph']=all(assignments.get(k)==v for k,v in expected.items())
    if not all(proofs.values()):raise ValueError(proofs)
    for path in DEST.rglob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    preflight_tree=ast.parse((DEST/'preflight.py').read_text())
    fixtures=next(ast.literal_eval(n.value) for n in preflight_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FIXTURE_IDS' for t in n.targets))
    paths=[p for p in DEST.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.txt','.md','.diff') and p.name!='production_source_manifest.json']
    result={'source_version':1,'status':'Frozen source preparation before bounded one-step preflights; not a selected/executed production method',
        'method_id':'adi_kinetic_extension_v1','source_files':{p.relative_to(DEST).as_posix():sha(p) for p in paths},
        'immutable_inputs':INPUTS,'proofs':proofs,'default_scalar_sha256':sha(DEST/'reaction_stable.py'),
        'preflight_fixture_ids':fixtures,'preflight_scope':'Each <=32x24 one-step synthetic fixture gets one issued single-call permit; no Model/Pressure/real grid or trajectory',
        'positive_weight_operation_count_proof':{'serial_selected_chain':'At most N selected additions plus at most2product nodes per path',
            'no_parallel_merges':True,'m_used':'4*Ncells+16','epsilon_exact':'2^-52',
            'factors_exponents':'1..2046','products_partial_final_sum_exponents':'2..2045; empty support only zero',
            'upper_exact':'s*(1-m*epsilon)/(1-2*m*epsilon)','lower_exact':'s*(1-m*epsilon)',
            'underflow_or_margin_failure':'Reject; no fallback or state repair'},
        'all_cell_Decimal_in_production':False,'actual_source_method_selected':False,'actual_Model_Pressure_or_large_grid_execution_authorized':False,
        'full_campaign_authorized':False,'original_files_unchanged':True}
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'manifest_sha256':sha(target),'source_files':len(paths),'immutable_inputs':len(INPUTS),'proofs':proofs}))
if __name__=='__main__':main()
