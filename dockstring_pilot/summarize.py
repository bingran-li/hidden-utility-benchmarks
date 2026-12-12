"""Aggregate independently replayed pilot results; no raw rows exported."""
import argparse,csv,itertools,json,hashlib
from pathlib import Path
import numpy as np
from .verify import verify,verify_private
from .provenance import source_manifest_sha256

def summarize(prepared,out,seeds=None):
    out=Path(out);d=np.load(Path(prepared)/'private.npz');Y,U=d['Y'],d['U']
    private_verification=verify_private(Y,U)
    source_sha=source_manifest_sha256(prepared)
    rows=[];incomplete=[]
    for p in sorted(out.glob('*.jsonl')):
        expected_header={'source_manifest_sha256':source_sha}
        ready=Path(prepared)/'READY.json'
        if ready.exists():expected_header['prepared_sha']=hashlib.sha256(ready.read_bytes()).hexdigest()
        if seeds is not None:
            expected_header.update(budget=60,per_stage=20)
        v=verify(p,Y,U,expected_header)
        if seeds is not None:
            trace=[json.loads(line) for line in p.read_text().splitlines()]
            evals=[r['action']['design'] for r in trace[1:] if r.get('kind')=='action' and r['action']['type']=='evaluate']
            init=np.random.default_rng(np.random.SeedSequence([trace[0]['seed'],1,0])).permutation(len(Y))[:8].tolist()
            assert evals[:min(8,len(evals))]==init[:min(8,len(evals))],'initial8 seeded pairing violated'
        if v['complete']:rows.append(v)
        else:incomplete.append(p.name)
    if seeds is not None:
        expected={(m,p,s) for m in ['eiuu-on','eiuu-off','parego','random'] for p in ['alternating','multistage'] for s in seeds}
        got={(r['method'],r['protocol'],r['seed']) for r in rows}
        assert got==expected, {'missing':sorted(expected-got),'unexpected':sorted(got-expected)}
    if rows:
        signatures={(r['budget'],r['per_stage'],r['prepared_sha'],r['source_manifest_sha256']) for r in rows}
        assert len(signatures)==1,'mixed budgets/preparation/source versions'
        if seeds is not None:assert next(iter(signatures))[:2]==(60,20)
    assert not incomplete, incomplete
    assert len({(r['method'],r['protocol'],r['seed']) for r in rows})==len(rows),'duplicate episodes'
    # Do not export molecule IDs, raw scores or structural features.
    export=[{k:v for k,v in r.items() if k!='recommendations'} for r in rows]
    groups={}
    for protocol in ['alternating','multistage']:
        for method in ['eiuu-on','eiuu-off','parego','random']:
            rr=[r for r in rows if r['protocol']==protocol and r['method']==method]
            if rr:groups[f'{method}/{protocol}']={'n':len(rr),'seeds':[r['seed'] for r in rr],'mean_regret':float(np.mean([r['regret'] for r in rr])),'mean_search_loss':float(np.mean([r.get('search_loss',r['regret']) for r in rr])),'mean_selection_loss':float(np.mean([r.get('selection_loss',0) for r in rr])),'mean_M1_regret':float(np.mean([r.get('m1_regret',r['regret']) for r in rr])),'failures':sum(r['status']!='completed' for r in rr),'seconds':sum(r.get('seconds',0) for r in rr)}
    contrasts=[]
    for protocol in ['alternating','multistage']:
        for a,b in [('eiuu-on','eiuu-off'),('eiuu-on','parego'),('eiuu-on','random'),('eiuu-off','parego')]:
            aa={r['seed']:r['regret'] for r in rows if r['protocol']==protocol and r['method']==a};bb={r['seed']:r['regret'] for r in rows if r['protocol']==protocol and r['method']==b}
            ss=sorted(aa.keys()&bb.keys())
            if not ss:continue
            delta=np.array([aa[s]-bb[s] for s in ss]);rng=np.random.default_rng(20261209);boot=delta[rng.integers(0,len(ss),(10000,len(ss)))].mean(1)
            contrasts.append({'protocol':protocol,'a':a,'b':b,'seeds':ss,'n':len(ss),'mean_difference':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()})
    result={'label':'exploratory diagnostic pilot','private_verification':private_verification,'verified':len(rows),'failed':sum(r['status']!='completed' for r in rows),'groups':groups,'paired_contrasts':contrasts,'replicates':export,'incomplete':incomplete,'bootstrap':'percentile10000 seed20261209; uncorrected; incomplete smoke not confirmatory'}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    keys=['method','protocol','seed','status','regret','search_loss','selection_loss','m1_regret','evals','utils','seconds']
    with (out/'replicates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(export)
    (out/'verify.json').write_text(json.dumps({'verified':len(rows),'failed':result['failed'],'incomplete':incomplete,'checks':'independent action legality/state/observed cost truth/U truth/score replay'},indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='replicates'},indent=2),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);p.add_argument('--seeds',default=None);a=p.parse_args();seeds=None
    if a.seeds:
        lo,hi=map(int,a.seeds.split('-'));seeds=list(range(lo,hi+1))
    summarize(a.prepared,a.out,seeds)
