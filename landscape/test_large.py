import importlib.util
import itertools
import struct
import subprocess
from pathlib import Path
import numpy as np
import pytest
import u_landscape as ul
from analyze_large import exact_front, hv_greedy


@pytest.fixture(scope='module')
def executable(tmp_path_factory):
    p=tmp_path_factory.mktemp('exe')/'pareto'
    subprocess.run(['g++','-O3','-std=c++17',str(Path(__file__).with_name('pareto_exact.cpp')),'-o',str(p)],check=True)
    return p


@pytest.mark.parametrize('k',[2,3,9])
def test_exact_front_and_hv(tmp_path,executable,k):
    Y=np.round(np.random.default_rng(k).random((400,k)),2)
    Y=np.vstack([Y,Y[0]])
    dirs=['min' if i%2==0 else 'max' for i in range(k)]
    pf,Z=exact_front(Y,dirs,tmp_path,executable)
    assert np.array_equal(pf,ul.pareto_mask(Y,dirs))
    ids=np.flatnonzero(pf);chosen,ref=hv_greedy(Z,ids)
    A=(Z-Z.mean(0))/Z.std(0,ddof=1);ref=np.array(ref)
    def volume(s):
        return sum((-1)**(len(c)+1)*np.prod(ref-A[list(c)].max(0))
                   for r in range(1,len(s)+1) for c in itertools.combinations(s,r))
    prev=[]
    for x in chosen:
        vals=[volume(prev+[i]) for i in ids if i not in prev]
        assert volume(prev+[x])==pytest.approx(max(vals),abs=1e-9)
        prev.append(x)


def test_one_point_front(tmp_path,executable):
    Y=np.arange(15).reshape(5,3).astype(float)
    pf,Z=exact_front(Y,['min']*3,tmp_path,executable)
    chosen,_=hv_greedy(Z,np.flatnonzero(pf))
    assert chosen==[0]


def test_cache_is_bound_to_input(tmp_path,executable):
    Y=np.random.default_rng(8).normal(size=(30,3))
    exact_front(Y,['min']*3,tmp_path,executable)
    exact_front(Y,['min']*3,tmp_path,executable)
    with pytest.raises(ValueError,match='cache input differs'):
        exact_front(Y+1,['min']*3,tmp_path,executable)


def test_spec_utility_directions_and_bounds():
    spec=ul.load_spec(Path(__file__).parent/'specs/dockstring_probe9.py')
    spec.CALIBRATION={'median':[0]*9,'scale_half_iqr':[1]*9}
    Y=np.random.default_rng(3).normal(size=(100,9))
    u=spec.utility(Y);assert np.all((u>=0)&(u<=1))
    for j in range(9):
        B=Y.copy();B[:,j]+=(-.1 if j==0 else .1)
        assert np.all(spec.utility(B)>u)
