"""Synthetic fault-injection tests: no cloud or real table access."""
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from . import run as R


@pytest.fixture
def episode(tmp_path):
    prepared=tmp_path/'prepared';prepared.mkdir()
    rng=np.random.default_rng(49)
    Y=rng.normal(size=(80,9))
    q=np.quantile(Y,[.25,.75],axis=0)
    z=(Y-np.median(Y,axis=0))/((q[1]-q[0])/2);z[:,0]*=-1
    U=np.exp(.5*(-np.logaddexp(0,-z[:,0]))+.5*(-np.logaddexp(0,-z[:,1:])).mean(1))
    np.savez(prepared/'private.npz',Y=Y,U=U)
    np.save(prepared/'features.npy',rng.random((80,8)).astype('f'))
    (prepared/'READY.json').write_text('{"synthetic":true}')
    out=tmp_path/'results';out.mkdir()
    path=out/'random-alternating-s0.jsonl'
    def invoke():return R.one(prepared,out,'random','alternating',0,budget=8)
    return invoke,path


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def fail_second_checkpoint(monkeypatch,invoke):
    original=R.atomic_pickle
    calls=0
    def injected(path,value):
        nonlocal calls
        calls+=1
        if calls==2:raise OSError('transient checkpoint failure')
        return original(path,value)
    with monkeypatch.context() as m:
        m.setattr(R,'atomic_pickle',injected)
        with pytest.raises(OSError,match='transient checkpoint failure'):invoke()


def test_checkpoint_oserror_remains_resumable(episode,monkeypatch):
    invoke,path=episode
    fail_second_checkpoint(monkeypatch,invoke)
    assert not any(r['kind']=='end' for r in rows(path))
    assert len(rows(path))==3  # header + one committed and one uncommitted action
    assert pickle.loads(path.with_suffix('.checkpoint').read_bytes())['n']==1
    result=invoke()
    assert result['status']=='completed' and result['evals']==8
    assert len([r for r in rows(path) if r['kind']=='end'])==1


def test_interruption_during_prefix_repair_preserves_original(episode,monkeypatch):
    invoke,path=episode
    fail_second_checkpoint(monkeypatch,invoke)
    original_bytes=path.read_bytes();replace=R.os.replace
    def interrupted_replace(src,dst):
        if Path(dst)==path and str(src).endswith('.tmp'):
            raise KeyboardInterrupt('interrupted atomic prefix replacement')
        return replace(src,dst)
    with monkeypatch.context() as m:
        m.setattr(R.os,'replace',interrupted_replace)
        with pytest.raises(KeyboardInterrupt):invoke()
    assert path.read_bytes()==original_bytes
    assert pickle.loads(path.with_suffix('.checkpoint').read_bytes())['n']==1
    assert invoke()['status']=='completed'


@pytest.mark.parametrize('fragment',[b'',b'{"kind":"head'])
def test_empty_or_partial_initial_header_restarts(episode,fragment):
    invoke,path=episode
    path.write_bytes(fragment)
    assert invoke()['status']=='completed'
    assert rows(path)[0]['kind']=='header'
    if fragment:
        assert any(p.read_bytes()==fragment for p in path.parent.glob('*.partial-*'))


def test_partial_tail_repair_is_atomic(episode,monkeypatch):
    invoke,path=episode
    fail_second_checkpoint(monkeypatch,invoke)
    with path.open('ab') as f:f.write(b'{"kind":"action"')
    before=path.read_bytes();replace=R.os.replace
    def stop(src,dst):
        if Path(dst)==path:raise OSError('repair unavailable')
        return replace(src,dst)
    with monkeypatch.context() as m:
        m.setattr(R.os,'replace',stop)
        with pytest.raises(OSError,match='repair unavailable'):invoke()
    assert path.read_bytes()==before
    assert invoke()['status']=='completed'


def test_terminal_checkpoint_resumes_finalization_without_act(episode,monkeypatch):
    invoke,path=episode
    original=R.append
    def interrupted_end(path,row):
        if row['kind']=='end':raise OSError('terminal append unavailable')
        return original(path,row)
    with monkeypatch.context() as m:
        m.setattr(R,'append',interrupted_end)
        with pytest.raises(OSError,match='terminal append unavailable'):invoke()
    assert not any(r['kind']=='end' for r in rows(path))
    checkpoint=pickle.loads(path.with_suffix('.checkpoint').read_bytes())
    assert checkpoint['feedback']['state']['done']
    from .algorithm import PilotRandom
    with monkeypatch.context() as m:
        def forbidden(*args):raise AssertionError('terminal checkpoint called act')
        m.setattr(PilotRandom,'act',forbidden)
        assert invoke()['status']=='completed'


def test_method_error_returns_verified_failure_and_is_reused(episode,monkeypatch):
    invoke,path=episode
    from .algorithm import PilotRandom
    def broken(*args):raise RuntimeError('method bug')
    with monkeypatch.context() as m:
        m.setattr(PilotRandom,'act',broken)
        result=invoke()
    assert result['status']=='algorithm_error' and result['valid']
    assert rows(path)[-1]['error']=="RuntimeError('method bug')"
    assert invoke()==result


def test_illegal_method_action_returns_verified_failure(episode,monkeypatch):
    invoke,path=episode
    from .algorithm import PilotRandom
    with monkeypatch.context() as m:
        m.setattr(PilotRandom,'act',lambda *args:{'type':'evaluate','design':True})
        result=invoke()
    assert result['status']=='algorithm_error' and result['valid']
    assert len(rows(path))==2  # rejected action is not logged as accepted


def test_start_error_is_recorded_after_header(episode,monkeypatch):
    invoke,path=episode
    from .algorithm import PilotRandom
    with monkeypatch.context() as m:
        def broken_start(*args):raise ValueError('start failed')
        m.setattr(PilotRandom,'start',broken_start)
        result=invoke()
    assert result['status']=='algorithm_error' and result['valid']
    assert [r['kind'] for r in rows(path)]==['header','end']


def test_reuse_still_pins_budget_preparation_and_source(episode):
    invoke,path=episode
    invoke();original=rows(path)
    for key,value in [('budget',9),('prepared_sha','different'),('source_manifest_sha256','different')]:
        altered=[dict(r) for r in original];altered[0][key]=value
        path.write_text('\n'.join(json.dumps(r) for r in altered)+'\n')
        with pytest.raises(AssertionError):invoke()
    path.write_text('\n'.join(json.dumps(r) for r in original)+'\n')
    assert invoke()['status']=='completed'


def test_method_oserror_does_not_become_algorithm_failure(episode,monkeypatch):
    invoke,path=episode
    from .algorithm import PilotRandom
    with monkeypatch.context() as m:
        def unavailable(*args):raise OSError('method infrastructure')
        m.setattr(PilotRandom,'act',unavailable)
        with pytest.raises(OSError,match='method infrastructure'):invoke()
    assert not any(r['kind']=='end' for r in rows(path))
    assert invoke()['status']=='completed'


def test_scoring_failure_leaves_terminal_checkpoint_resumable(episode,monkeypatch):
    invoke,path=episode
    with monkeypatch.context() as m:
        def bad_scores(*args):raise RuntimeError('score computation failed')
        m.setattr(R.Session,'scores',bad_scores)
        with pytest.raises(RuntimeError,match='score computation failed'):invoke()
    assert not any(r['kind']=='end' for r in rows(path))
    assert invoke()['status']=='completed'


def test_print_failure_is_not_an_algorithm_failure(episode,monkeypatch):
    invoke,path=episode
    with monkeypatch.context() as m:
        def bad_print(*args,**kwargs):raise BrokenPipeError('progress pipe closed')
        m.setattr(R,'print',bad_print,raising=False)
        with pytest.raises(BrokenPipeError):invoke()
    assert not any(r['kind']=='end' for r in rows(path))
    assert invoke()['status']=='completed'


def test_verification_failure_does_not_append_second_end(episode,monkeypatch):
    invoke,path=episode
    with monkeypatch.context() as m:
        def bad_verify(*args):raise AssertionError('independent verification failed')
        m.setattr(R,'verify',bad_verify)
        with pytest.raises(AssertionError,match='independent verification failed'):invoke()
    ends=[r for r in rows(path) if r['kind']=='end']
    assert len(ends)==1 and ends[0]['status']=='completed'
    assert invoke()['status']=='completed'


def test_atomic_pickle_fsyncs_before_replace_and_preserves_old_on_failure(tmp_path,monkeypatch):
    path=tmp_path/'algorithm.checkpoint';R.atomic_pickle(path,{'n':1})
    original=path.read_bytes();events=[]
    fsync,replace=R.os.fsync,R.os.replace
    def track_sync(fd):events.append('fsync');return fsync(fd)
    def track_replace(src,dst):events.append('replace');return replace(src,dst)
    with monkeypatch.context() as m:
        m.setattr(R.os,'fsync',track_sync);m.setattr(R.os,'replace',track_replace)
        R.atomic_pickle(path,{'n':2})
    assert events[:2]==['fsync','replace'] and events[-1]=='fsync'
    assert pickle.loads(path.read_bytes())=={'n':2}
    stable=path.read_bytes()
    with monkeypatch.context() as m:
        def failed_sync(fd):raise OSError('file sync failed')
        m.setattr(R.os,'fsync',failed_sync)
        with pytest.raises(OSError,match='file sync failed'):R.atomic_pickle(path,{'n':3})
    assert path.read_bytes()==stable and stable!=original
    assert not list(tmp_path.glob('*.tmp'))


def test_parent_directory_sync_is_best_effort(tmp_path,monkeypatch):
    path=tmp_path/'state.checkpoint'
    original=R.os.fsync;calls=0
    def unsupported_directory(fd):
        nonlocal calls
        calls+=1
        if calls==2:raise OSError('directory fsync unsupported')
        return original(fd)
    monkeypatch.setattr(R.os,'fsync',unsupported_directory)
    R.atomic_pickle(path,{'n':1})
    assert pickle.loads(path.read_bytes())=={'n':1}


def test_elapsed_seconds_include_checkpoint_io(episode,monkeypatch):
    invoke,path=episode
    now=[0.];original=R.atomic_pickle
    def slow_checkpoint(path,value):
        original(path,value);now[0]+=2.
    monkeypatch.setattr(R.time,'perf_counter',lambda:now[0])
    monkeypatch.setattr(R,'atomic_pickle',slow_checkpoint)
    result=invoke()
    assert result['seconds']==18.  # 8 evaluations + terminal recommendation checkpoints
    assert rows(path)[-1]['seconds']==18.
