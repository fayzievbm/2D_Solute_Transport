"""Verify this revision and its complete frozen source context without a PDE run."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def verify():
    entries=json.loads((ROOT/'REVISION_SHA256.json').read_text())
    for rel,h in entries.items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p)!=h:raise ValueError('Revision integrity failure: '+rel)
    sim=ROOT/'simulation';source=sim/'solver_adi_kinetic_extension_v2'
    manifest=source/'production_source_manifest.json'
    if sha(manifest)!='0261ea9ac9025875a4f7cc73babd4c6c6d3cdc007af76d67f136601c5a7a49af':raise ValueError('Numerical source manifest differs')
    m=json.loads(manifest.read_text())
    for rel,h in m['source_files'].items():
        if sha(source/rel)!=h:raise ValueError('Frozen numerical file differs: '+rel)
    for rel,h in m['immutable_inputs'].items():
        if sha(sim/rel)!=h:raise ValueError('Frozen verification input differs: '+rel)
    return {'passed':True,'revision_files':len(entries),'frozen_numerical_files':len(m['source_files']),
            'verification_context_inputs':len(m['immutable_inputs']),'PDE_simulations_run':False}
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(verify()))
