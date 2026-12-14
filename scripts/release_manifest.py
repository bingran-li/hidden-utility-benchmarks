"""Validate/generate release provenance. Run before executing new real-data runs.
Changing source creates a new manifest and requires a NEW output directory;
never overwrite original result provenance or change source beneath a live run.
"""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def manifest(paths):
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');a=parser.parse_args()
    src=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ['.py','.cpp'] and not any(x in p.parts for x in ['.venv','.git','__pycache__','build'])]
    res=[p for p in (ROOT/'results').rglob('*') if p.is_file() and p.suffix in ['.json','.csv']]
    for name,files in [('SOURCE-MANIFEST.json',src),('RESULTS-MANIFEST.json',res)]:
        current=manifest(files);path=ROOT/name
        if a.check:
            assert json.loads(path.read_text())==current,name+' does not match; do not reuse old output logs'
            print('verified',name,len(files))
        else:path.write_text(json.dumps(current,indent=2)+'\n',newline='\n');print('wrote',name,len(files))
if __name__=='__main__':main()
