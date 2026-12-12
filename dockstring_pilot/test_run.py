import json
import numpy as np
from .evaluator import ATTRS

def test_run_resume_and_summary(tmp_path,monkeypatch):
    from . import algorithm as A
    from .run import one
    from .summarize import summarize
    prepared=tmp_path/'prepared';prepared.mkdir();rng=np.random.default_rng(2)
    Y=rng.normal(size=(80,9));med=np.median(Y,axis=0);q=np.quantile(Y,[.25,.75],axis=0);z=(Y-med)/((q[1]-q[0])/2);z[:,0]*=-1
    U=np.exp(.5*(-np.logaddexp(0,-z[:,0]))+.5*(-np.logaddexp(0,-z[:,1:])).mean(1))
    np.savez(prepared/'private.npz',Y=Y,U=U);np.save(prepared/'features.npy',rng.random((80,16)).astype('f'));(prepared/'READY.json').write_text('{"synthetic":true}')
    def fake_acq(a):
        cand=a.unevaluated_positions();return cand,np.arange(len(cand),dtype=float)
    monkeypatch.setattr(A.PilotEIUU,'_ei_uu_values',fake_acq)
    # Real end-to-end runner and independent U/score replay. No real table.
    out=tmp_path/'result';v=one(prepared,out,'eiuu-off','alternating',0,budget=9)
    assert v['status']=='completed' and v['evals']==9
    assert one(prepared,out,'eiuu-off','alternating',0,budget=9)==v
    s=summarize(prepared,out);assert s['verified']==1 and s['private_verification']['utility_recomputed']
