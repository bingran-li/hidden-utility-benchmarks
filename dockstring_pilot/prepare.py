"""Evaluator-only AFS preparation. Never import from algorithm modules."""
import argparse,csv,hashlib,json,time
from . import evaluator_spec as spec
from pathlib import Path
import numpy as np

RAW_SHA='470da2f341a8be3ef384612a3aa8f993447a8b39d75918fb09d2189e46fa6843'

def prepare(data,out):
    from rdkit import Chem,DataStructs,rdBase
    from rdkit.Chem import rdFingerprintGenerator
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=time.time()
    sha=hashlib.sha256(Path(data).read_bytes()).hexdigest();assert sha==RAW_SHA
    Y=spec.load(data);source=np.array(spec.LOAD_INFO['source_row_ids']);U=spec.utility(Y)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=256)
    X=np.empty((len(Y),256),dtype=np.float32);p=0;invalid=[];eligible=set(source.tolist())
    with open(data,newline='') as f:
        r=csv.DictReader(f,delimiter='\t');smiles_key=next((k for k in r.fieldnames if k.lower()=='smiles'),None)
        if smiles_key is None:raise ValueError('SMILES column missing')
        for i,row in enumerate(r):
            if i not in eligible:continue
            mol=Chem.MolFromSmiles(row[smiles_key])
            if mol is None:invalid.append(i);continue
            a=np.zeros(256,dtype=np.uint8);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),a)
            norm=np.linalg.norm(a);assert norm>0
            X[p]=a/norm;p+=1
            if p%25000==0:print(json.dumps({'features_complete':p}),flush=True)
    if invalid:raise ValueError(f'invalid SMILES count={len(invalid)}; no silent filtering allowed')
    assert p==len(Y)
    np.save(out/'features.npy',X);np.savez(out/'private.npz',Y=Y,U=U,source_rows=source)
    meta={'label':'pilot','raw_sha256':sha,'n':len(Y),'k':9,'attrs':spec.ATTRS,'directions':spec.DIRECTIONS,'calibration':spec.CALIBRATION,'rdkit':rdBase.rdkitVersion,'features':'Morgan radius2/256bit/L2normalized','invalid_smiles':len(invalid),'excluded_scores':spec.LOAD_INFO['excluded_nonfinite'],'seconds':time.time()-t}
    for name in ['features.npy','private.npz']:meta[name+'_sha256']=hashlib.sha256((out/name).read_bytes()).hexdigest()
    (out/'READY.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();prepare(a.data,a.out)
