"""Regression tests from independent review; synthetic only."""
import copy,json
import numpy as np
import pytest
from .evaluator import Session
from .verify import verify

def make_log(tmp_path,method='parego',protocol='multistage'):
    Y=np.random.default_rng(1).normal(size=(80,9));U=np.linspace(0,1,80);s=Session(Y,U,protocol,True);rows=[{'kind':'header','method':method,'protocol':protocol,'feedback':True,'seed':0}]
    i=0
    while not s.done:
        if protocol=='multistage' and s.state()['phase']=='recommend':a={'type':'recommend','designs':([0,1,2] if method=='parego' else s.evaluated[-3:])}
        elif len(s.evaluated)<60:a={'type':'evaluate','design':i};i+=1
        else:a={'type':'recommend','designs':[0,1,2]}
        rows.append({'kind':'action','action':a,'response':s.step(a)})
    rows.append({'kind':'end','status':'completed','scores':s.scores(),'seconds':12.3});p=tmp_path/'log.jsonl'
    return p,rows,Y,U

def dump(p,rows):p.write_text('\n'.join(map(json.dumps,rows))+'\n')

def test_repeated_stage_recommendation_counts_slots(tmp_path):
    p,rows,Y,U=make_log(tmp_path);dump(p,rows);r=verify(p,Y,U)
    assert r['utils']==6 and r['unique_utility_designs']==3 and r['seconds']==12.3
    assert rows[-2]['response']['state']['utility_used']==6

@pytest.mark.parametrize('mutation',['extra_action','bool_rec','leak','extra_property','extra_state'])
def test_independent_schema_rejects_bad_payloads(tmp_path,mutation):
    p,rows,Y,U=make_log(tmp_path)
    if mutation=='extra_action':rows[1]['action']['private']='bad'
    elif mutation=='bool_rec':
        r=next(r for r in rows if r.get('action',{}).get('type')=='recommend');r['action']['designs'][1]=True
    elif mutation=='leak':rows[1]['response']['result']['unobserved_utility']=.7
    elif mutation=='extra_property':rows[1]['response']['result']['y']['hidden']=1
    else:rows[1]['response']['state']['private']=1
    dump(p,rows)
    with pytest.raises(AssertionError):verify(p,Y,U)

def test_failure_penalty_decomposition_and_empty(tmp_path):
    p,rows,Y,U=make_log(tmp_path,protocol='alternating');rows=rows[:11]+[{'kind':'end','status':'algorithm_error','seconds':9.5}];dump(p,rows);r=verify(p,Y,U)
    best=U[:10].max();assert r['regret']==1 and r['search_loss']==1-best and r['selection_loss']==best and r['evals']==10 and r['seconds']==9.5 and r['feedback']
    p.write_text('');assert not verify(p,Y,U)['complete']

def test_summary_rejects_missing_matrix(tmp_path):
    from .summarize import summarize
    prepared=tmp_path/'prepared';prepared.mkdir();Y=np.random.default_rng(0).normal(size=(80,9));q=np.quantile(Y,[.25,.75],axis=0);z=(Y-np.median(Y,axis=0))/((q[1]-q[0])/2);z[:,0]*=-1;U=np.exp(.5*(-np.logaddexp(0,-z[:,0]))+.5*(-np.logaddexp(0,-z[:,1:])).mean(1));np.savez(prepared/'private.npz',Y=Y,U=U)
    (prepared/'READY.json').write_text('{"synthetic":true}')
    out=tmp_path/'empty';out.mkdir()
    with pytest.raises(AssertionError,match='missing'):summarize(prepared,out,seeds=[0,1,2])
