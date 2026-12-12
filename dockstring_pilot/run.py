"""AFS runner, action-by-action durable algorithm checkpoint and JSONL replay."""
import argparse,hashlib,json,os,pickle,tempfile,time,traceback
from pathlib import Path
import numpy as np
from .evaluator import Session,public
from .verify import verify
from .provenance import source_manifest_sha256


def sync_parent(path):
    """Directory fsync is unsupported on some AFS mounts; try it best-effort."""
    fd=None
    try:
        fd=os.open(path.parent,os.O_RDONLY)
        os.fsync(fd)
    except OSError:
        pass
    finally:
        if fd is not None:
            try:os.close(fd)
            except OSError:pass


def atomic_bytes(path,value):
    """Never truncate the live file before its replacement is durable."""
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    tmp=Path(name)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(value);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        sync_parent(path)
    finally:
        tmp.unlink(missing_ok=True)


def append(path,row):
    with path.open('a') as f:
        f.write(json.dumps(row,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())


def atomic_pickle(path,value):
    atomic_bytes(path,pickle.dumps(value))


def one(prepared,out,method,protocol,seed,budget=60,per_stage=20):
    started=time.perf_counter();elapsed_base=0.
    def seconds():return elapsed_base+time.perf_counter()-started
    import torch
    torch.set_num_threads(1)
    from .algorithm import PilotEIUU,PilotParEGO,PilotRandom
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with np.load(Path(prepared)/'private.npz') as data:Y,U=data['Y'],data['U']
    X=np.load(Path(prepared)/'features.npy',mmap_mode='r')
    feedback=method!='eiuu-off';path=out/f'{method}-{protocol}-s{seed}.jsonl';ck=path.with_suffix('.checkpoint')
    prepared_sha=hashlib.sha256((Path(prepared)/'READY.json').read_bytes()).hexdigest()
    source_sha=source_manifest_sha256(prepared)
    if path.exists():
        # Preserve a crash fragment, then atomically repair only the incomplete tail.
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            atomic_bytes(path.with_suffix(f'.partial-{time.time_ns()}'),raw)
            raw=raw[:raw.rfind(b'\n')+1]
            atomic_bytes(path,raw)
        if raw.strip():
            v=verify(path,Y,U)
            head=json.loads(raw.splitlines()[0])
            assert head['method']==method and head['protocol']==protocol and head['seed']==seed and head['feedback']==feedback
            assert head.get('budget',60)==budget and head.get('per_stage',20)==per_stage
            assert head['prepared_sha']==prepared_sha
            assert head.get('source_manifest_sha256')==source_sha, 'source changed; use a separate output directory'
            if v['complete']:print(json.dumps(v),flush=True);return v
        else:
            assert not ck.exists(), 'empty action log with committed checkpoint; recover the log backup'
    sess=Session(Y,U,protocol,feedback,budget,per_stage)
    cls={'eiuu-on':PilotEIUU,'eiuu-off':PilotEIUU,'parego':PilotParEGO,'random':PilotRandom}[method]

    def algorithm_failure(exc):
        # Persistence, printing and independent verification deliberately remain
        # outside the method/action exception boundary. They must be resumable.
        append(path,{'kind':'end','status':'algorithm_error','error':repr(exc),'traceback':traceback.format_exc(),'seconds':seconds()})
        result=verify(path,Y,U)
        print(json.dumps(result),flush=True)
        return result

    if ck.exists():
        obj=pickle.loads(ck.read_bytes());algo=obj['algo'];n=obj['n'];elapsed_base=obj['elapsed'];fb=obj['feedback']
        # Features excluded from durable algorithm pickle; they contain structure only.
        algo.X=X
        lines=[json.loads(s) for s in path.read_text().splitlines()]
        actions=[r for r in lines if r['kind']=='action'];assert len(actions)>=n
        # Keep time already spent on a logged but not checkpointed action, even
        # though its algorithm state must be rolled back and the work repeated.
        elapsed_base=max([elapsed_base]+[r.get('elapsed_seconds',0.) for r in actions])
        if len(actions)>n:
            atomic_bytes(path.with_suffix(f'.replay-tail-{time.time_ns()}'),('\n'.join(json.dumps(r) for r in lines[n+1:])+'\n').encode())
            atomic_bytes(path,('\n'.join(json.dumps(r) for r in lines[:n+1])+'\n').encode())
        for r in actions[:n]:assert sess.step(r['action'])==r['response']
    else:
        if path.exists():
            # No committed checkpoint: preserve accepted trace and deterministically restart.
            old=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
            elapsed_base=max((r.get('elapsed_seconds',0.) for r in old),default=0.)
            os.replace(path,path.with_suffix(f'.interrupted-{time.time_ns()}'));sync_parent(path)
        header={'kind':'header','pilot':True,'source_manifest_sha256':source_sha,'method':method,'protocol':protocol,'feedback':feedback,'seed':seed,'budget':budget,'per_stage':per_stage,'prepared_sha':prepared_sha,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_bytes(path,(json.dumps(header,separators=(',',':'))+'\n').encode())
        n=0;fb=None
        try:
            algo=cls(seed);algo.start(public(X,sess))
        except OSError:
            raise
        except Exception as exc:
            return algorithm_failure(exc)
    while not sess.done:
        try:
            action=algo.act(fb)
            fb=sess.step(action)
        except OSError:
            # I/O failures even inside a method are infrastructure, not a result.
            raise
        except Exception as exc:
            return algorithm_failure(exc)
        n+=1
        append(path,{'kind':'action','action':action,'response':fb,'elapsed_seconds':seconds()})
        # Avoid duplicating ~500MB public structural features in each checkpoint.
        features=algo.X;algo.X=None
        try:atomic_pickle(ck,{'algo':algo,'n':n,'elapsed':seconds(),'feedback':fb})
        finally:algo.X=features
        print(json.dumps({'progress':path.name,'evals':len(sess.evaluated),'utils':len(sess.queried),'seconds':round(seconds(),2)}),flush=True)
    # A terminal checkpoint is sufficient to retry finalization without calling act.
    scores=sess.scores()
    append(path,{'kind':'end','status':'completed','scores':scores,'seconds':seconds(),'diagnostics':algo.diagnostics})
    v=verify(path,Y,U);print(json.dumps(v),flush=True);return v


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);p.add_argument('--method',choices=['eiuu-on','eiuu-off','parego','random'],required=True);p.add_argument('--protocol',choices=['alternating','multistage'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--budget',type=int,default=60);p.add_argument('--per-stage',type=int,default=20);a=p.parse_args();one(a.prepared,a.out,a.method,a.protocol,a.seed,a.budget,a.per_stage)
