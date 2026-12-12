"""Independent strict action-log verifier. No algorithm/evaluator imports."""
import json
import numpy as np
NAMES=['JAK2','IGF1R','KIT','LCK','MAPK14','MAPKAPK2','MET','PTK2','SRC']

def verify_private(Y,U):
    assert Y.shape==(len(U),9) and np.isfinite(Y).all() and np.isfinite(U).all()
    med=np.median(Y,axis=0);q=np.quantile(Y,[.25,.75],axis=0);half=(q[1]-q[0])/2
    assert np.all(half>0)
    good=(Y-med)/half;good[:,0]*=-1;desirability=1/(1+np.exp(-good))
    expected=desirability[:,0]**.5*np.prod(desirability[:,1:]**(.5/8),axis=1)
    assert np.allclose(U,expected,rtol=1e-13,atol=1e-14)
    return {'utility_recomputed':True,'n':len(U),'u_star':float(expected.max())}

def verify(path,Y,U,expected=None):
    rows=[json.loads(s) for s in open(path) if s.strip()]
    if not rows:return {'complete':False,'accepted_actions':0}
    head=rows[0];assert head['kind']=='header'
    assert sum(r.get('kind')=='end' for r in rows)<=1 and not any(r.get('kind')=='end' for r in rows[:-1])
    prot,enabled=head['protocol'],head['feedback'];budget=head.get('budget',60);per=head.get('per_stage',20)
    assert prot in ['alternating','multistage'] and type(enabled) is bool and type(budget) is int and budget>=8
    assert type(head['seed']) is int and head['method'] in ['eiuu-on','eiuu-off','random','parego']
    assert enabled==(head['method']!='eiuu-off')
    if prot=='multistage':assert budget==3*per
    if expected:
        for k,v in expected.items():assert head.get(k)==v,(k,head.get(k),v)
    evaluated=[];queries=[];slots=0;recs=[];done=False;end=None
    for r in rows[1:]:
        if r['kind']=='end':end=r;continue
        assert r['kind']=='action' and not done
        a,f=r['action'],r['response'];assert type(a) is dict and set(f)=={'accepted','error','result','state'} and f['accepted'] is True and f['error'] is None
        t=a['type'];result=f['result'];assert type(result) is dict
        if t in ['evaluate','utility']:
            assert set(a)=={'type','design'};i=a['design'];assert type(i) is int and 0<=i<len(Y)
        if t=='evaluate':
            assert i not in evaluated and len(evaluated)<budget
            if prot=='multistage':assert len(evaluated)<(len(recs)+1)*per
            truth={'design':i,'y':dict(zip(NAMES,(Y[i]*np.array([1]+[-1]*8)).tolist()))}
            assert result==truth and type(result['design']) is int
            evaluated.append(i)
        elif t=='utility':
            assert prot=='alternating' and enabled and i in evaluated and i not in queries and slots<6
            assert result=={'design':i,'utility':float(U[i])} and type(result['design']) is int
            queries.append(i);slots+=1
        else:
            assert t=='recommend' and set(a)=={'type','designs'}
            ids=a['designs'];assert type(ids) is list and len(ids)==3 and len(set(ids))==3 and all(type(i) is int and i in evaluated for i in ids)
            if prot=='multistage':assert len(evaluated)==(len(recs)+1)*per
            if prot=='multistage' and len(recs)<2 and head['method'].startswith('eiuu'):assert not(set(ids)&set(queries))
            recs.append(ids);done=prot=='alternating' or len(recs)==3;truth={'designs':ids}
            if done:truth['episode_finished']=True
            elif enabled:
                truth['utilities']=[{'design':i,'utility':float(U[i])} for i in ids];slots+=3;queries.extend(i for i in ids if i not in queries)
            assert result==truth
        if prot=='alternating':
            state={'protocol':prot,'done':done,'evaluations_used':len(evaluated),'evaluations_remaining':budget-len(evaluated),'utility_used':slots,'utility_remaining':(6 if enabled else 0)-slots}
        else:
            stage=min(3,len(recs)+1);remaining=stage*per-len(evaluated)
            state={'protocol':prot,'done':done,'stage':stage,'phase':'finished' if done else 'evaluate' if remaining>0 else 'recommend','stage_evaluations_remaining':remaining,'evaluations_used':len(evaluated),'utility_used':slots}
        assert f['state']==state and type(f['state']['done']) is bool
    if end is None:return {'complete':False,'accepted_actions':len(rows)-1}
    status=end.get('status');assert status in ['completed','algorithm_error']
    star,lo=float(U.max()),float(U.min());best=float(U[evaluated].max()) if evaluated else lo
    if status=='completed':
        assert done and len(evaluated)==budget
        rec=float(U[recs[-1]].max());m1=float(U[recs[-1][0]])
    else:rec=m1=lo
    scores={'regret':star-rec,'search_loss':star-best,'selection_loss':best-rec,'m1_regret':star-m1,'best_evaluated_u':best,'recommended_u':rec,'u_star':star}
    if status=='completed':
        for k,v in scores.items():assert abs(end['scores'][k]-v)<1e-12
    return {'complete':True,'valid':True,'status':status,'seed':head['seed'],'method':head['method'],'protocol':prot,'feedback':enabled,'budget':budget,'per_stage':per,'prepared_sha':head.get('prepared_sha'),'source_manifest_sha256':head.get('source_manifest_sha256'),'evals':len(evaluated),'utils':slots,'unique_utility_designs':len(queries),'regret':scores['regret'],'search_loss':scores['search_loss'],'selection_loss':scores['selection_loss'],'m1_regret':scores['m1_regret'],'seconds':float(end.get('seconds',0)),'recommendations':recs[-1] if recs else []}
