"""Synthetic-only tests of evaluator, independent verifier, and recovery bookkeeping."""
import json
import numpy as np
import pytest
from .evaluator import Session,public
from .verify import verify

def test_both_protocols(tmp_path):
    rng=np.random.default_rng(3);Y=rng.normal(size=(80,9));U=rng.uniform(size=80)
    for protocol in ['alternating','multistage']:
        for enabled in [True,False]:
            s=Session(Y,U,protocol,enabled);p=tmp_path/f'{protocol}-{enabled}.jsonl'
            rows=[{'kind':'header','method':'eiuu-on' if enabled else 'eiuu-off','protocol':protocol,'feedback':enabled,'seed':0}]
            i=0
            while not s.done:
                st=s.state()
                if protocol=='alternating':
                    if len(s.evaluated)<60:a={'type':'evaluate','design':i};i+=1
                    elif enabled and len(s.queried)<6:a={'type':'utility','design':len(s.queried)}
                    else:a={'type':'recommend','designs':[57,58,59]}
                elif st['phase']=='evaluate':a={'type':'evaluate','design':i};i+=1
                else:a={'type':'recommend','designs':s.evaluated[-3:]}
                rows.append({'kind':'action','action':a,'response':s.step(a)})
            rows.append({'kind':'end','status':'completed','scores':s.scores(),'seconds':1})
            p.write_text('\n'.join(map(json.dumps,rows))+'\n');v=verify(p,Y,U)
            assert v['valid'] and v['evals']==60 and v['utils']==(6 if enabled else 0)
            rows[1]['response']['result']['y']['JAK2']+=1
            p.write_text('\n'.join(map(json.dumps,rows))+'\n')
            with pytest.raises(AssertionError):verify(p,Y,U)

def test_public_boundary_and_rejections():
    Y=np.zeros((80,9));U=np.ones(80);s=Session(Y,U,'alternating',False);p=public(np.ones((80,4)),s)
    assert set(p)=={'schema','feature_matrix','design_ids','properties','rules','feature_description'}
    assert not any(k in p for k in ['Y','U','calibration'])
    from .verify import verify_private
    rng=np.random.default_rng(10);yy=rng.normal(size=(100,9));q=np.quantile(yy,[.25,.75],axis=0);z=(yy-np.median(yy,axis=0))/((q[1]-q[0])/2);z[:,0]*=-1
    uu=np.exp(.5*(-np.logaddexp(0,-z[:,0]))+.5*(-np.logaddexp(0,-z[:,1:])).mean(1));assert verify_private(yy,uu)['utility_recomputed']
    with pytest.raises(AssertionError):verify_private(yy,uu+.001)
    with pytest.raises(AssertionError):s.step({'type':'utility','design':0})
    with pytest.raises(AssertionError):s.step({'type':'recommend','designs':[0,1,2]})
