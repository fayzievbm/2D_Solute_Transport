"""Same-configuration fresh source prefixes from closed, independently audited data.

This checks the complete saved 5 h state/ledger and all archived compact call
certificates. Production does not archive every full field, 2x26 metrics or
applied inlet scalar: those per-step checks remain enforced by reviewed source.
No simulator, Model, Pressure or numerical kernel is called here.
"""
from pathlib import Path
from itertools import zip_longest
import gzip,json,math,struct
import numpy as np
from fresh_comparison_tools_v1 import identical,sha,read,STAGE

SUFFIXES=('state','cumulative','gross','boundary','event_totals','event_quadrature')

def json_exact(a,b):
    """NaN-aware equality; every finite floating value retains its exact bits."""
    if type(a) is not type(b):return False
    if isinstance(a,dict):return set(a)==set(b) and all(json_exact(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(json_exact(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return (math.isnan(a) and math.isnan(b)) or struct.pack('>d',a)==struct.pack('>d',b)
    return a==b

def array_exact(a,b,allow_nan=False):
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if allow_nan and np.issubdtype(a.dtype,np.floating):
        na,nb=np.isnan(a),np.isnan(b)
        return identical(na,nb) and identical(a[~na],b[~nb])
    return identical(a,b)

def prefix_rows(path,case):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['case']!=case:continue
            if row['start_time_s']+row['step_s']>18000.:break
            row.pop('case')
            yield row

def pair_prefix(dataset,changed,reference):
    cr,rr=dataset.runmap[changed],dataset.runmap[reference]
    assert cr.summary['source_manifest_sha256']==rr.summary['source_manifest_sha256']
    assert cr.summary['temporal_schedule']==rr.summary['temporal_schedule']
    assert cr.p==rr.p and cr.level==rr.level
    for key in ('threads','blas_threads','executable','packages'):
        assert cr.summary['runtime'][key]==rr.summary['runtime'][key],key
    cj,rj=read(cr.path/'checkpoint_18000.json'),read(rr.path/'checkpoint_18000.json')
    assert cj['time_s']==rj['time_s']==18000.
    assert cj['steps']==rj['steps'] and cj['source_manifest_sha256']==rj['source_manifest_sha256']
    assert cj['resume_authorized'] is False and rj['resume_authorized'] is False
    n=int(cj['steps']);checks={};maxdiff={}
    with np.load(cr.path/'checkpoint_18000.npz') as c,np.load(rr.path/'checkpoint_18000.npz') as r:
        for key in ('time_s','completed_steps','pressure_q'):
            checks['checkpoint/'+key]=array_exact(c[key],r[key])
        for suffix in SUFFIXES:
            av,bv=c[changed+'_'+suffix],r[reference+'_'+suffix]
            assert np.isfinite(av).all() and np.isfinite(bv).all()
            checks['checkpoint/'+suffix]=array_exact(av,bv)
            maxdiff[suffix]=float(np.max(np.abs(av-bv)))
    checks['checkpoint/complete_case_JSON_ledger']=json_exact(cj['cases'][changed],rj['cases'][reference])
    checks['checkpoint/accepted_steps']=cj['cases'][changed]['accepted_steps']==rj['cases'][reference]['accepted_steps']==n
    checks['checkpoint/accepted_end_time']=cj['cases'][changed]['accepted_end_time']==rj['cases'][reference]['accepted_end_time']==18000.
    with np.load(cr.path/'case_accepted_clocks.npz') as c,np.load(rr.path/'case_accepted_clocks.npz') as r:
        for suffix in ('start_s','step_s'):
            checks['actual_case_clock/'+suffix]=array_exact(c[changed+'_'+suffix][:n],r[reference+'_'+suffix][:n])
        assert (c[changed+'_start_s']+c[changed+'_step_s'])[n-1]==18000.
        assert (r[reference+'_start_s']+r[reference+'_step_s'])[n-1]==18000.
    with cr.snapshot(changed) as c,rr.snapshot(reference) as r:
        keys={k for k in c.files if k.split('_',1)[0].isdigit() and int(k.split('_',1)[0])<=18000}
        rkeys={k for k in r.files if k.split('_',1)[0].isdigit() and int(k.split('_',1)[0])<=18000}
        # The side labels explicitly differ only at the same physical left limit.
        assert keys==rkeys
        for key in sorted(keys):
            if key=='18000_side':
                checks['snapshot/pre_switch_side']=str(c[key])=='pre_switch' and str(r[key])=='regular'
            else:checks['snapshot/'+key]=array_exact(c[key],r[key])
    ch,rh=cr.history(changed),rr.history(reference)
    cm,rm=ch['time_s']<=18000.,rh['time_s']<=18000.
    assert ch.dtype.names==rh.dtype.names
    for key in ch.dtype.names:
        checks['saved_history/'+key]=array_exact(ch[key][cm],rh[key][rm],allow_nan=True)
    c0=dataset.p['c_inlet']
    for label,row in (('changed',cj['cases'][changed]),('reference',rj['cases'][reference])):
        for key in ('last_cb','cb_min','cb_max'):
            checks[label+'/source_'+key]=json_exact(row['maxima'][key],float(c0))
    # Both streams are closed and pinned by FreshRun. Compare each archived
    # compact proof row, without implying unavailable per-step full-field replay.
    count=0;first_failure=None
    for index,(c,r) in enumerate(zip_longest(prefix_rows(cr.path/'all_call_checks.jsonl.gz',changed),
            prefix_rows(rr.path/'all_call_checks.jsonl.gz',reference))):
        same=c is not None and r is not None and json_exact(c,r)
        if not same and first_failure is None:first_failure=index
        count+=1
    checks['all_archived_compact_prefix_call_certificates']=count==n and first_failure is None
    checks['same_source_clock_backend']=True
    pins={}
    for run in (cr,rr):pins.update(run.seals)
    return {'passed':all(checks.values()),'changed_case':changed,'reference_case':reference,
        'reference_run':rr.path.relative_to(STAGE).as_posix(),'control_run':cr.path.relative_to(STAGE).as_posix(),
        'same_source_clock_backend':True,'prefix_time_s':18000.,'prefix_steps':n,
        'checks':checks,'maximum_checkpoint_absolute_differences':maxdiff,
        'archived_compact_call_rows_compared':count,'first_compact_call_mismatch_index':first_failure,
        'source_hashes':pins,
        'scope':'Complete saved pre-switch state/cumulative/gross/boundary/event/interval ledgers, all saved prefix fields/histories, actual clocks and every archived compact proof row. Every-step full fields, 2x26 metrics and applied CBC are not archived; their domain/source/matching checks remain enforced by reviewed source.',
        'physical_source_jump':'At exactly5h snapshots use the left limit c0; subsequent actual inlet is clean water cb=0.'}

def dataset_prefixes(dataset):
    rows={changed+'_equals_'+reference+'_at5h':pair_prefix(dataset,changed,reference)
        for changed,reference in (('U','B'),('UP','P')) if {changed,reference}<=set(dataset.runmap)}
    assert rows,'No available complete washout prefix pair'
    return {'passed':all(row['passed'] for row in rows.values()),'pairs':rows,
        'checker_source':{Path(__file__).relative_to(STAGE).as_posix():sha(Path(__file__))}}
