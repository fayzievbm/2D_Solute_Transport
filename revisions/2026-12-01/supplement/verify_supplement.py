"""Read-only verification of the distributed source/data payload."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def verify():
    entries=json.loads((ROOT/'SHA256SUMS.json').read_text())
    for relative,digest in entries.items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha(path)!=digest:raise ValueError('Integrity failure: '+relative)
    return len(entries)
if __name__=='__main__':print(json.dumps({'passed':True,'verified_files':verify()}))
