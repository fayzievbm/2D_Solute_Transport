"""Frozen-threshold early comparison of CLOSED, independently audited B/V/I."""
from pathlib import Path
import argparse,json
from comparison_json_scalar_v1 import scalar_json
from types import SimpleNamespace
from fresh_comparison_tools_v1 import FreshRun,compare_cases,compare_pressure,STAGE,sha,SOURCE_SHA

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=('spatial','temporal'),required=True)
    p.add_argument('--coarse-audit',required=True);p.add_argument('--fine-audit',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    path=Path(args.output).resolve();assert path.is_relative_to(STAGE/'independent_audit') and not path.exists()
    a,b=FreshRun(args.coarse_audit),FreshRun(args.fine_audit)
    assert set(a.summary['cases'])==set(b.summary['cases'])=={'B','V','I'}
    assert a.summary['phase']==b.summary['phase']=='reference'
    if args.kind=='spatial':assert a.level==1 and b.level==2 and a.p['dt']==b.p['dt']==2.
    else:assert a.level==b.level==2 and a.p['dt']==4. and b.p['dt']==2.
    assert {k:v for k,v in a.p.items() if k not in ('dx','dy','dt')}=={k:v for k,v in b.p.items() if k not in ('dx','dy','dt')}
    comparison=compare_cases(a,b,('B','V','I'),args.kind)
    pressure=compare_pressure(SimpleNamespace(reference=a.path,p=a.p),SimpleNamespace(reference=b.path,p=b.p))
    pressure_pass=pressure['maximum_relative_L2']<(.01 if args.kind=='spatial' else .002)
    good=comparison['passed'] and pressure_pass
    pins={**a.seals,**b.seals}
    for file in (Path(__file__),Path(__file__).with_name('fresh_comparison_tools_v1.py'),Path(__file__).with_name('comparison_tools.py'),Path(__file__).with_name('comparison_json_scalar_v1.py')):
        pins[file.relative_to(STAGE).as_posix()]=sha(file)
    assert all(sha(STAGE/name)==digest for name,digest in pins.items())
    value={'passed':bool(good),'accepted_complete_campaign':False,'kind':args.kind,'method_id':'adi_kinetic_extension_v1','source_manifest_sha256':SOURCE_SHA,
      'coarse_run':a.path.relative_to(STAGE).as_posix(),'fine_run':b.path.relative_to(STAGE).as_posix(),
      'cases':comparison['cases'],'gauge_pressure':pressure,'pressure_passed':bool(pressure_pass),
      'maximum_relative_L2':max(comparison['maximum_relative_L2'],pressure['maximum_relative_L2']),
      'maximum_integral_change':comparison['maximum_integral_change'],'maximum_point_difference_over_peak':comparison['maximum_point_difference_over_peak'],
      'maximum_primary_history_difference_over_peak':comparison['maximum_primary_history_difference_over_peak'],
      'initial_failed_reference_cases':[n for n,row in comparison['cases'].items() if not row['passed']],
      'scope':'Only three reference cases on fresh source; controls/steady/background/prefix/response/front criteria remain separate. Raw failures retained unrelaxed.',
      'separate_actual_finer_evidence_required_for_any_failed_case':True,'historical_coupled_outcomes_used':False,
      'physical_pressure_or_continuum_error_bound_claimed':False,'sealed_files':pins}
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False,default=scalar_json)+'\n')
    print(json.dumps({'passed':bool(good),'report':str(path),'sha256':sha(path),'kind':args.kind,
      'maximum_relative_L2':value['maximum_relative_L2'],'initial_failed_reference_cases':value['initial_failed_reference_cases']},default=scalar_json))
if __name__=='__main__':main()
