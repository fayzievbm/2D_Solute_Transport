"""Download and verify selected versioned native-result archives."""
from pathlib import Path,PurePosixPath
from zipfile import ZipFile
import argparse,hashlib,json,shutil,urllib.request
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def records():return json.loads((ROOT/'RELEASE_ASSETS.json').read_text())['assets']
def verify_archive(path,record):
    if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:raise ValueError('Archive size/hash differs: '+path.name)
    expected={k:v for k,v in json.loads((ROOT/'RAW_DATA_FILE_MANIFEST.json').read_text()).items() if k.startswith(record['group']+'/')}
    with ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!={'FILE_MANIFEST.json'}|{'raw_results/'+k for k in expected}:raise ValueError('Archive member set differs')
        if json.loads(z.read('FILE_MANIFEST.json'))!=expected:raise ValueError('Native manifest differs from the committed index')
        for rel,info in expected.items():
            h=hashlib.sha256()
            with z.open('raw_results/'+rel) as f:
                for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
            if z.getinfo('raw_results/'+rel).file_size!=info['bytes'] or h.hexdigest()!=info['sha256']:raise ValueError('Native data hash differs: '+rel)
    return expected
def extract(path,expected,directory):
    directory=directory.resolve()
    with ZipFile(path) as z:
        for rel,info in expected.items():
            member='raw_results/'+rel
            pure=PurePosixPath(member)
            target=(directory/member).resolve()
            if pure.is_absolute() or '..' in pure.parts or not target.is_relative_to(directory):raise ValueError('Unsafe archive path')
            if target.exists():
                if target.is_file() and sha(target)==info['sha256']:continue
                raise FileExistsError('Refusing to replace a different existing file: '+str(target))
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,8*1024**2)
            if sha(target)!=info['sha256']:raise ValueError('Extracted file hash differs')
def main():
    assets=[a for a in records() if 'group' in a]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=['all']+[a['group'] for a in assets],default='all')
    p.add_argument('--directory',type=Path,default=ROOT)
    p.add_argument('--verify-archive',type=Path,help='Check a local ZIP without downloading or extracting')
    a=p.parse_args()
    if a.verify_archive:
        record=next((x for x in assets if x['name']==a.verify_archive.name),None)
        if record is None:raise ValueError('Archive name is not in this committed release index')
        files=verify_archive(a.verify_archive,record)
        print(json.dumps({'passed':True,'native_files':len(files),'archive':record['name']}));return
    downloads=a.directory/'local_reproductions/downloads';downloads.mkdir(parents=True,exist_ok=True)
    for record in assets:
        if a.group not in ('all',record['group']):continue
        path=downloads/record['name']
        if not path.exists():
            partial=path.with_suffix(path.suffix+'.part')
            if partial.exists():raise FileExistsError('Inspect the previous incomplete download first: '+str(partial))
            request=urllib.request.Request(record['url'],headers={'User-Agent':'2D-Solute-Transport-data-reproduction'})
            print('Downloading '+record['name'],flush=True)
            with urllib.request.urlopen(request,timeout=60) as src,partial.open('xb') as dst:shutil.copyfileobj(src,dst,8*1024**2)
            if sha(partial)!=record['sha256']:raise ValueError('Downloaded archive hash differs')
            partial.rename(path)
        expected=verify_archive(path,record);extract(path,expected,a.directory)
        print(json.dumps({'passed':True,'group':record['group'],'native_files':len(expected)}),flush=True)
if __name__=='__main__':main()
