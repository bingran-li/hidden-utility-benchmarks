"""Recompute probe9 paired statistics using only published repetition metrics."""
import csv,json
from pathlib import Path
import numpy as np

def main():
    root=Path(__file__).resolve().parents[1]
    folder=root/'results/dockstring-probe9'
    rows=list(csv.DictReader((folder/'replicates.csv').open()))
    saved=json.loads((folder/'summary.json').read_text())
    assert len(rows)==160 and sum(r['status']!='completed' for r in rows)==3
    for c in saved['paired_contrasts']:
        a={int(r['seed']):float(r['regret']) for r in rows if (r['method'],r['protocol'])==(c['a'],c['protocol'])}
        b={int(r['seed']):float(r['regret']) for r in rows if (r['method'],r['protocol'])==(c['b'],c['protocol'])}
        assert set(a)==set(b)==set(range(20))
        delta=np.array([a[i]-b[i] for i in range(20)])
        rng=np.random.default_rng(20261209)
        ci=np.quantile(delta[rng.integers(0,20,(10000,20))].mean(1),[.025,.975])
        assert abs(delta.mean()-c['mean_difference'])<1e-12
        assert np.allclose(ci,c['ci95'],atol=1e-12,rtol=0)
        print(json.dumps({'protocol':c['protocol'],'contrast':c['a']+' - '+c['b'],'n':20,'mean_difference':float(delta.mean()),'ci95':ci.tolist()}))
    print('PASS: all eight published probe9 paired comparisons, including failures')
if __name__=='__main__':main()
