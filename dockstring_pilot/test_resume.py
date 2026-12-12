import json,pickle
import numpy as np
from .evaluator import Session,public
from .verify import verify

def test_checkpoint_replay(tmp_path,monkeypatch):
    # Real method scaffolding + deterministic synthetic acquisition, no raw data.
    from .algorithm import PilotEIUU
    from .run import atomic_pickle
    Y=np.random.default_rng(1).normal(size=(80,9));U=np.random.default_rng(2).random(80);X=np.eye(80,8)
    s=Session(Y,U,'multistage',True);a=PilotEIUU(0);a.start(public(X,s));fb=None;trace=[]
    for _ in range(8):
        action=a.act(fb);fb=s.step(action);trace.append((action,fb))
    feat=a.X;a.X=None;p=tmp_path/'checkpoint';atomic_pickle(p,{'algo':a,'feedback':fb});a.X=feat
    obj=pickle.loads(p.read_bytes());b=obj['algo'];b.X=X
    assert np.array_equal(a.mc_normals(),b.mc_normals())
    assert a.recommend_ids()==b.recommend_ids()
    s2=Session(Y,U,'multistage',True)
    for action,response in trace:assert s2.step(action)==response
    assert s2.state()==s.state()
