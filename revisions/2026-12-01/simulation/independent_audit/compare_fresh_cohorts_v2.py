"""Unrelaxed initial all-case comparison of closed, audited fresh cohorts.

This screen preserves every failing case and requires its own finer numerical
evidence before production acceptance. It never starts an additional run.
"""
from pathlib import Path
import argparse,json
from comparison_json_scalar_v1 import scalar_json
from fresh_comparison_tools_v1 import (FreshRun,FreshDataset,compare_cases,
    compare_pressure,compare_steady,STAGE,sha,SOURCE_SHA,REFERENCE,CONTROLS)
from fresh_artifact_refinement_tools_v1 import compare_case_sets

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('spatial','temporal'),required=True)
    for prefix in ('coarse','fine'):
        p.add_argument('--'+prefix+'-reference-audit',required=True)
        p.add_argument('--'+prefix+'-controls-audit',required=True)
    p.add_argument('--output',required=True);args=p.parse_args()
    output=Path(args.output).resolve()
    assert output.is_relative_to(STAGE/'independent_audit') and not output.exists()
    a=FreshDataset(FreshRun(args.coarse_reference_audit),FreshRun(args.coarse_controls_audit))
    b=FreshDataset(FreshRun(args.fine_reference_audit),FreshRun(args.fine_controls_audit))
    physical=lambda ds:{k:v for k,v in ds.p.items() if k not in ('dx','dy','dt')}
    assert physical(a)==physical(b)
    if args.kind=='spatial':assert a.level==1 and b.level==2 and a.p['dt']==b.p['dt']==2.
    else:assert a.level==b.level==2 and a.p['dt']==4. and b.p['dt']==2.
    cases=sorted(REFERENCE|CONTROLS)
    fields=compare_cases(a,b,cases,args.kind)
    pressure=compare_pressure(a,b);steady=compare_steady(a,b)
    artifacts=compare_case_sets(a,b,cases)
    pressure_pass=pressure['maximum_relative_L2']<(.01 if args.kind=='spatial' else .002)
    steady_pass=(steady['q_ss_regional']['relative_L2']<.01 and steady['maximum_discharge_relative_change']<.02)
    if args.kind=='temporal':steady_pass=steady_pass and steady['all_fields_bitwise_equal']
    criteria={'all15_case_initial_field_integral_point_or_time_checks':fields['passed'],
        'transient_gauge_pressure':bool(pressure_pass),'steady_gauge_pressure_and_discharge':bool(steady_pass),
        'artifact_caps_and_refinement':artifacts['passed']}
    pins={**a.seals,**b.seals}
    for name in ('compare_fresh_cohorts_v2.py','fresh_comparison_tools_v1.py','comparison_tools.py',
            'fresh_artifact_refinement_tools_v1.py','comparison_json_scalar_v1.py'):
        f=Path(__file__).with_name(name);pins[f.relative_to(STAGE).as_posix()]=sha(f)
    assert all(sha(STAGE/name)==digest for name,digest in pins.items())
    report={'passed':all(criteria.values()),'accepted_complete_campaign':False,
        'kind':args.kind,'method_id':'adi_kinetic_extension_v1','source_manifest_sha256':SOURCE_SHA,
        'coarse_reference_run':a.reference.relative_to(STAGE).as_posix(),
        'coarse_controls_run':a.controls.relative_to(STAGE).as_posix(),
        'fine_reference_run':b.reference.relative_to(STAGE).as_posix(),
        'fine_controls_run':b.controls.relative_to(STAGE).as_posix(),
        'criteria':criteria,'cases':fields['cases'],'gauge_pressure':pressure,
        'steady_pressure':steady,'artifact_refinement':artifacts,
        'initial_failed_cases':[n for n,row in fields['cases'].items() if not row['passed']],
        'initial_failed_artifact_cases':[n for n,row in artifacts['cases'].items() if not row['passed']],
        'maximum_relative_L2':fields['maximum_relative_L2'],
        'maximum_integral_change':fields['maximum_integral_change'],
        'maximum_point_difference_over_peak':fields['maximum_point_difference_over_peak'],
        'maximum_primary_history_difference_over_peak':fields['maximum_primary_history_difference_over_peak'],
        'failed_criterion_or_case_cannot_be_replaced_by_other_case_evidence':True,
        'no_new_tolerance_or_automatic_extra_run':True,
        'scope':'Initial fresh production-cohort numerical screen only. Any finer qualification, targeted front check, common-prefix proof, controlled accounting and all-available paired interpretation remain separately required. Failure flags are retained unrelaxed.',
        'sealed_files':pins}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False,default=scalar_json)+'\n',encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'report':str(output),'sha256':sha(output),
        'initial_failed_cases':report['initial_failed_cases'],'criteria':criteria},default=scalar_json))

if __name__=='__main__':main()
