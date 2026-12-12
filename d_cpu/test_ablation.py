import json
from pathlib import Path
import numpy as np
import pytest
from bench.instance import load_instance
from bench.protocol import STANDARD_CONFIGS
from bench.runner import public_info
from d_cpu.ablate_method import DiagnosticEIUU
from d_cpu.run_ablation import run_seed
from pilot.synth_task import write_structured_table


def test_schedule_validation():
    with pytest.raises(ValueError):
        DiagnosticEIUU(0, True, True, [8, 9])


def test_rng_index_does_not_depend_on_query_calls(tmp_path):
    data=write_structured_table(tmp_path/'data')
    inst=load_instance(str(data))
    from bench.protocol import Switches
    a=DiagnosticEIUU(1,True,True,[8,8,15,20,30,40])
    a.start(public_info(inst, STANDARD_CONFIGS['alternating'], Switches()))
    a.evaluated=list(range(8))
    one=a.mc_normals(); a._calls['mc']=999; a._calls['tie']=999
    assert np.array_equal(one,a.mc_normals())
    a.evaluated.append(8)
    assert not np.array_equal(one,a.mc_normals())


def test_four_arms_synthetic_verify_and_replay(tmp_path):
    data=write_structured_table(tmp_path/'data')
    inst=load_instance(str(data))
    ctx=tmp_path/'ctx.txt';ctx.write_text('synthetic diagnostic context')
    # Use no context for both loader and verifier in this synthetic test.
    out=tmp_path/'runs';out.mkdir()
    run_seed(inst,0,[8,8,15,20,30,40],out,data,None)
    for s in (0,1):
        logs=[]
        for r in (0,1):
            p=out/f's0-S{s}R{r}.jsonl'
            rows=[json.loads(l) for l in p.read_text().splitlines()]
            end=rows[-1]
            assert end['status']=='completed'
            assert end['counts']['property_evaluations']==60
            assert end['counts']['utility_observations']==6
            assert end['counts']['rejected']==0
            schedule=[];n=0
            for rec in rows[1:-1]:
                if rec['action']['type']=='evaluate':n+=1
                elif rec['action']['type']=='utility':schedule.append(n)
            assert schedule==[8,8,15,20,30,40]
            logs.append(end)
        assert logs[0]['evaluated']==logs[1]['evaluated']
        assert logs[0]['utility_observed']==logs[1]['utility_observed']
