"""Exact Pareto + known-f HV diagnostic for large tables on approved storage.
Uses shared u_landscape helpers; do not publish raw intermediate arrays.
"""
import argparse,hashlib,json,struct,subprocess,time
from pathlib import Path
import numpy as np
import u_landscape as ul


def exact_front(Y,directions,out,exe):
    Z=Y*np.array([1 if d=='min' else -1 for d in directions])
    buf=out/'oriented.bin';wfile=out/'witness.bin'
    fingerprint=hashlib.sha256(np.ascontiguousarray(Z,dtype='<f8').tobytes()).hexdigest()
    meta=out/'witness-input.sha256'
    if wfile.exists():
        if not meta.exists() or meta.read_text().strip()!=fingerprint:
            raise ValueError('Pareto cache input differs; use a new output directory')
    else:
        with buf.open('wb') as f:
            f.write(struct.pack('QQ',*Z.shape));f.write(Z.astype('<f8').tobytes())
        subprocess.run([str(Path(exe).resolve()),str(buf),str(wfile)],check=True)
        meta.write_text(fingerprint+'\n')
    parent=np.fromfile(wfile,dtype='<i8');assert len(parent)==len(Y)
    pf=parent<0;idx=np.flatnonzero(~pf)
    for start in range(0,len(idx),10000):
        ids=idx[start:start+10000];A=Z[parent[ids]];B=Z[ids]
        assert np.all(np.all(A<=B,axis=1)&np.any(A<B,axis=1))
        assert np.all(pf[parent[ids]])
    # independent NumPy blockwise nondominance audit of the survivors.
    F=Z[pf]
    for start in range(0,len(F),64):
        B=F[start:start+64]
        dominated=(np.all(F[None,:,:]<=B[:,None,:],axis=2)&np.any(F[None,:,:]<B[:,None,:],axis=2)).any(axis=1)
        assert not dominated.any()
    return pf,Z


def hv_greedy(Z,ids,k=3):
    if not 1<=k<=3:raise ValueError('exact greedy inclusion-exclusion supports shortlist sizes 1..3')
    # Standardization scales fixed over ALL eligible observations, not just front.
    sd=Z.std(axis=0,ddof=1);sd=np.where(sd>0,sd,1)
    A=(Z-Z.mean(axis=0))/sd;ref=A.max(axis=0)+.1
    lengths=ref-A[ids];single=lengths.prod(axis=1);chosen=[];cur=0.
    for _ in range(min(k,len(ids))):
        values=single.copy()
        # Inclusion-exclusion volume of candidate box plus chosen boxes.
        if len(chosen)>=1:
            b=ref-A[chosen[0]]
            values+=np.prod(b)-np.minimum(lengths,b).prod(axis=1)
        if len(chosen)>=2:
            b1,b2=ref-A[chosen[0]],ref-A[chosen[1]]
            values+=np.prod(b2)-np.prod(np.minimum(b1,b2))-np.minimum(lengths,b2).prod(axis=1)+np.minimum(np.minimum(lengths,b1),b2).prod(axis=1)
        for x in chosen:values[ids==x]=-np.inf
        best=values.max();candidates=ids[values==best];pick=int(candidates.min());chosen.append(pick);cur=float(best)
    return chosen,ref.tolist()


def figure(spec,Y,u,pf,out,chosen=()):
    # All front membership computed in 9D; sample marks only, not computation.
    rng=np.random.default_rng(20261209);back=np.flatnonzero(~pf);front=np.flatnonzero(pf)
    back=rng.choice(back,min(6000,len(back)),replace=False)
    shown=front if len(front)<=6000 else rng.choice(front,6000,replace=False)
    i,j=spec.PANEL_A;xx=Y[:,i];yy=Y[:,j]
    xlim=(xx.min()-.03*np.ptp(xx),xx.max()+.03*np.ptp(xx));ylim=(yy.min()-.03*np.ptp(yy),yy.max()+.03*np.ptp(yy))
    X=lambda a:78+(a-xlim[0])/(xlim[1]-xlim[0])*500
    V=lambda a:375-(a-ylim[0])/(ylim[1]-ylim[0])*285
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="490" viewBox="0 0 1120 490" font-family="Arial,sans-serif" font-size="12">','<rect width="1120" height="490" fill="white"/>','<title>DOCKSTRING nine-score Pareto landscape, diagnostic pilot</title>', '<desc>Exact nine-dimensional front, projected to JAK2 and LCK. Utility is a constructed relative screening preference, not validated affinity or probe quality.</desc>', '<text x="40" y="25" font-size="17" font-weight="bold">DOCKSTRING: nine-score Pareto landscape — diagnostic pilot</text>', '<text x="40" y="45">9D front: JAK2 min; eight counter-screens max. U uses median/IQR calibration (modeling assumption).</text>']
    parts+=['<text x="78" y="72" font-weight="bold">a  JAK2–LCK projection; outlined dots = 9D front</text>']
    for q in back:parts.append(f'<circle cx="{X(xx[q]):.1f}" cy="{V(yy[q]):.1f}" r="1.3" fill="#aaa" opacity=".2"/>')
    for q in shown:parts.append(f'<circle cx="{X(xx[q]):.1f}" cy="{V(yy[q]):.1f}" r="2.8" fill="{ul.cmap(u[q])}" stroke="#222" stroke-width=".5"><title>9D Pareto design; constructed U={u[q]:.3f}</title></circle>')
    gx,gy=np.meshgrid(np.linspace(*xlim,180),np.linspace(*ylim,180));G=np.tile(np.array(spec.CALIBRATION['median']),(gx.size,1));G[:,i]=gx.ravel();G[:,j]=gy.ravel();val=spec.utility(G).reshape(gx.shape)
    for c in spec.LEVELS:
        seg=ul.contour_segments(gx[0],gy[:,0],val,c)
        for a,b in seg:parts.append(f'<line x1="{X(a[0]):.1f}" y1="{V(a[1]):.1f}" x2="{X(b[0]):.1f}" y2="{V(b[1]):.1f}" stroke="#8b1a1a" stroke-width="1" stroke-dasharray="4,3"/>')
        if seg:
            a=seg[len(seg)//2][0];parts.append(f'<text x="{X(a[0])+3:.1f}" y="{V(a[1])-4:.1f}" fill="#191919">{c:.1f}</text>')
    for q in np.argsort(-u,kind='stable')[:3]:parts.append(ul.star(X(xx[q]),V(yy[q]),8))
    for h,q in enumerate(chosen,1):
        x,y=X(xx[q]),V(yy[q])
        parts.append(f'<rect x="{x-6:.1f}" y="{y-6:.1f}" width="12" height="12" fill="white" stroke="#257de0" stroke-width="2"><title>Greedy HV pick {h}; constructed U={u[q]:.6f}</title></rect>')
        parts.append(f'<text x="{x+9:.1f}" y="{y-8:.1f}" fill="#191919" stroke="white" stroke-width="3" paint-order="stroke">HV{h}</text>')
    parts+=['<path d="M78 90V375H578" fill="none" stroke="#777"/>']
    for t in ul.nice_ticks(*xlim)[0]:parts.append(f'<text x="{X(t):.1f}" y="395" text-anchor="middle">{t:g}</text>')
    for t in ul.nice_ticks(*ylim)[0]:parts.append(f'<text x="68" y="{V(t)+4:.1f}" text-anchor="end">{t:g}</text>')
    parts+=['<text x="328" y="417" text-anchor="middle">JAK2 docking score (kcal/mol; lower preferred)</text>','<text transform="translate(20,230) rotate(-90)" text-anchor="middle">LCK docking score (higher preferred)</text>']
    up=np.sort(u[pf])[::-1];m=len(up);ranks=np.unique(np.linspace(0,m-1,min(m,2500)).astype(int));P=lambda r:735+345*r/max(1,m-1);Q=lambda v:375-285*v
    pts=' '.join(f'{P(r):.1f},{Q(up[r]):.1f}' for r in ranks)
    parts+=[f'<text x="735" y="72" font-weight="bold">b  U on full front (n={m:,})</text>', '<path d="M735 90V375H1080" fill="none" stroke="#777"/>',f'<polyline points="{pts}" fill="none" stroke="#8b1a1a" stroke-width="2"/>',f'<line x1="735" x2="1080" y1="{Q(u.max()):.1f}" y2="{Q(u.max()):.1f}" stroke="#666" stroke-dasharray="4,3"/>']
    front_order=front[np.argsort(-u[front],kind='stable')];rank_of={int(q):r for r,q in enumerate(front_order)}
    for h,q in enumerate(chosen,1):
        x,y=P(rank_of[q]),Q(u[q])
        parts.append(f'<rect x="{x-6:.1f}" y="{y-6:.1f}" width="12" height="12" fill="white" stroke="#257de0" stroke-width="2"><title>HV{h}; front U rank {rank_of[q]+1}; U={u[q]:.6f}</title></rect>')
        dx,dy=(-12,-12) if h!=3 else (-12,22)
        parts.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="end" fill="#191919" stroke="white" stroke-width="3" paint-order="stroke">HV{h}: U={u[q]:.3f}</text>')
    for v in [0,.25,.5,.75,1]:parts.append(f'<text x="725" y="{Q(v)+4:.1f}" text-anchor="end">{v:g}</text>')
    for r in [0,(m-1)//2,m-1]:parts.append(f'<text x="{P(r):.1f}" y="395" text-anchor="middle">{r+1:,}</text>')
    parts+=['<text x="905" y="417" text-anchor="middle">Pareto rank by constructed U</text>', '<text x="690" y="230" transform="rotate(-90 690 230)" text-anchor="middle">Constructed U (0–1)</text>']
    for c in range(100):parts.append(f'<rect x="610" y="{375-(c+1)*2.85:.1f}" width="12" height="3.3" fill="{ul.cmap((c+.5)/100)}"/>')
    for v in [0,.5,1]:parts.append(f'<text x="627" y="{375-285*v+4:.1f}">{v:g}</text>')
    parts+=['<text x="608" y="82">U</text>',f'<text x="40" y="443">Gray: {len(back):,} dominated marks; dots: all {m:,} front points; gold stars: top 3 U; blue squares: greedy HV1–HV3 (full f known).</text>','<text x="40" y="464">Dashed contours hold seven other scores at medians, not projected-point U. Full-table statistics; no experimental efficacy claim.</text>','</svg>']
    (out/'u-landscape.svg').write_text('\n'.join(parts))


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--exe',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True);t=time.time();spec=ul.load_spec(a.spec);Y=spec.load(a.data)
    assert np.isfinite(Y).all();u=spec.utility(Y);assert np.isfinite(u).all() and np.all((u>=0)&(u<=1))
    pf,Z=exact_front(Y,spec.DIRECTIONS,out,Path(a.exe));top=np.argsort(-u,kind='stable')[:3]
    res=ul.summary(spec,Y,u,pf,top);res.update({'label':'diagnostic pilot','calibration':spec.CALIBRATION,'excluded_nonfinite':spec.LOAD_INFO['excluded_nonfinite'],'total_rows':spec.LOAD_INFO['total_rows'],'data_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'pareto_verification':'all excluded rows have directly validated front dominance witness; survivors checked pairwise independently with NumPy'})
    chosen,ref=hv_greedy(Z,np.flatnonzero(pf));res['hv_greedy_source_rows']=[spec.LOAD_INFO['source_row_ids'][i] for i in chosen];res['hv_standardization']='full eligible table sample std; reference=max+0.1';res['utility_family']={}
    for alpha in [1/3,.5,2/3]:
        uu=spec.utility_alpha(Y,alpha);star=uu.max()
        res['utility_family'][str(alpha)]={'u_star':float(star),'M1_regret':float(star-uu[chosen[:1]].max()),'M3_regret':float(star-uu[chosen].max()),'M1_u':float(uu[chosen[0]]),'M3_u':float(uu[chosen].max())}
    res['wall_seconds']=time.time()-t
    order=np.flatnonzero(pf)[np.argsort(-u[pf],kind='stable')];rank_of={int(q):r+1 for r,q in enumerate(order)}
    res['hv_markers']=[{'pick':h,'source_row':int(spec.LOAD_INFO['source_row_ids'][q]),'utility':float(u[q]),'front_utility_rank':rank_of[q]} for h,q in enumerate(chosen,1)]
    figure(spec,Y,u,pf,out,chosen)
    (out/'u-landscape.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)

if __name__=='__main__':main()
