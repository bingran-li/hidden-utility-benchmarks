"""Selection rules: argmax of the acquisition, EI-UU's alternating rule (forced utility observation)."""
import json

import numpy as np
import pytest

from bench.protocol import STANDARD_CONFIGS, Switches, make_session, public_info
from methods.registry import METHODS
from pilot.run_methods import make_method


def drive(inst, algo, protocol, stop_after_evals=None, switches=Switches()):
    """Minimal stand-in for the runner loop; returns the list of (action, response)."""
    cfg = STANDARD_CONFIGS[protocol]
    session = make_session(inst, cfg, switches)
    algo.start(json.loads(json.dumps(public_info(inst, cfg, switches))))
    fb, trace = None, []
    while not session.done:
        if stop_after_evals is not None and len(algo.evaluated) >= stop_after_evals and fb is not None \
                and fb["result"] and "y" in fb["result"]:
            break
        action = algo.act(json.loads(json.dumps(fb)) if fb is not None else None)
        fb = session.step(json.loads(json.dumps(action)))
        trace.append((action, fb))
    return trace


@pytest.mark.parametrize("name", ["ehvi", "parego", "eiuu", "oracle"])
def test_select_next_is_a_maximiser_of_the_acquisition(small_inst, name):
    algo = make_method(name, 0, small_inst)
    drive(small_inst, algo, "alternating", stop_after_evals=14)
    saved = dict(algo._calls)
    cand, vals = algo.acquisition_values()
    algo._calls = dict(saved)                                  # replay the same MC points / tie stream
    chosen = algo.select_next()
    best = {algo.ids[int(cand[j])] for j in np.flatnonzero(vals == vals.max())}
    assert chosen in best
    assert chosen not in algo.evaluated
    assert np.isfinite(vals).all() and (vals >= 0).all() or name == "parego"   # log-EI may be negative


def test_eiuu_forced_utility_observation_rule(small_inst):
    """With KG forced to look worthless, utility observations occur only when remaining evaluations
    <= remaining utility observations (rule (ii)); the first one is a pair (rule (i))."""
    algo = make_method("eiuu", 0, small_inst)
    orig = algo._kg_candidates

    def worthless_kg():
        out = orig()
        return None if out is None else (-1.0, out[1])
    algo._kg_candidates = worthless_kg
    trace = drive(small_inst, algo, "alternating")
    n_eval, kinds = 0, []
    first_util_after = None
    for action, fb in trace:
        assert fb["accepted"]
        if action["type"] == "evaluate":
            n_eval += 1
        elif action["type"] == "utility" and first_util_after is None:
            first_util_after = n_eval
        kinds.append(action["type"])
    assert first_util_after == 54                              # 60 - 54 = 6 remaining evaluations = 6 remaining observations
    i = kinds.index("utility")
    assert kinds[i:i + 2] == ["utility", "utility"]            # rule (i): the first observation is a consecutive pair
    assert kinds.count("utility") == 6 and kinds.count("evaluate") == 60
    forced = [d for d in algo.diagnostics["decisions"] if d["reason"] == "forced"]
    assert forced and all(d["choice"] == "utility" for d in forced)
    # after the pair, remaining utility = 4 < remaining evaluations = 6: back to evaluations until 4 <= 4
    util_positions = [j for j, k in enumerate(kinds) if k == "utility"]
    evals_before = [kinds[:j].count("evaluate") for j in util_positions]
    assert evals_before[:2] == [54, 54]
    for before, nth in zip(evals_before, range(6)):
        if nth != 1:                                           # the 2nd of the opening pair is queued by rule (i)
            assert (60 - before) <= (6 - nth)                  # rule (ii) holds at every other observation


def test_eiuu_kg_dominates_gives_utilities_early(small_inst):
    algo = make_method("eiuu", 0, small_inst)
    orig = algo._kg_candidates

    def huge_kg():
        out = orig()
        return None if out is None else (1e9, out[1])
    algo._kg_candidates = huge_kg
    trace = drive(small_inst, algo, "alternating")
    kinds = [a["type"] for a, _ in trace]
    assert kinds[:8] == ["evaluate"] * 8 and kinds[8:14] == ["utility"] * 6      # budget spent as soon as the initial design exists
    assert kinds.count("evaluate") == 60


def test_eiuu_no_utility_when_feedback_off_in_alternating(small_inst):
    algo = make_method("eiuu", 0, small_inst)
    trace = drive(small_inst, algo, "alternating", switches=Switches(utility_feedback=False))
    assert all(a["type"] != "utility" for a, _ in trace)
    assert algo.diagnostics["decisions"] == []


def test_random_recommendations_are_uniform_looking_distinct_and_evaluated(small_inst):
    seen = set()
    for seed in range(12):
        algo = make_method("random", seed, small_inst)
        trace = drive(small_inst, algo, "multistage")
        recs = [a["designs"] for a, _ in trace if a["type"] == "recommend"]
        assert len(recs) == 3
        for r in recs:
            assert len(set(r)) == 3 and set(r) <= set(algo.evaluated)
            seen.update(r)
        assert recs[0] != recs[1] or recs[1] != recs[2]
    assert len(seen) > 40                                          # not a fixed prefix of the evaluation order


def test_eiuu_kg_lookahead_uses_the_current_lambda(small_inst, monkeypatch):
    from methods import preference as pref
    algo = make_method("eiuu", 0, small_inst)
    drive(small_inst, algo, "alternating", stop_after_evals=20)
    algo.state = {"utility_remaining": 6}
    seen = []
    real = pref.kg_comparisons
    monkeypatch.setattr(pref, "kg_comparisons", lambda pi, W, lam, *a: (seen.append(lam), real(pi, W, lam, *a))[1])
    algo._kg_candidates()
    assert seen and set(seen) == {algo._posterior()["lam"]}


@pytest.mark.parametrize("seed", range(10))
def test_eiuu_multistage_intermediate_recommendations_avoid_observed_designs(small_inst, seed):
    algo = make_method("eiuu", seed, small_inst)
    trace = drive(small_inst, algo, "multistage")
    recs = [a["designs"] for a, _ in trace if a["type"] == "recommend"]
    d = algo.diagnostics["recommendations"]
    assert [x["intermediate"] for x in d] == [True, True, False]
    assert d[0]["already_observed"] == 0 and d[1]["already_observed"] == 0
    assert not set(recs[1]) & set(recs[0])                              # S2 shares nothing with S1
    assert not any(x["shortfall"] for x in d)
    assert len(algo.util) == 6                                          # six utility slots -> six different designs
    util_actions = [u for a, fb in trace if a["type"] == "recommend" and fb["result"]["utilities"]
                    for u in fb["result"]["utilities"]]
    assert len({u["design"] for u in util_actions}) == 6


def test_eiuu_terminal_and_alternating_recommendations_are_unrestricted(small_inst):
    # S3 may contain designs with observed utility (rule unchanged, no restriction)
    hits = 0
    for seed in range(10):
        algo = make_method("eiuu", seed, small_inst)
        drive(small_inst, algo, "multistage")
        hits += algo.diagnostics["recommendations"][2]["already_observed"] > 0
    assert hits > 0
    algo = make_method("eiuu", 0, small_inst)
    drive(small_inst, algo, "alternating")
    assert [x["intermediate"] for x in algo.diagnostics["recommendations"]] == [False]


def test_eiuu_shortfall_is_filled_and_recorded(small_inst):
    algo = make_method("eiuu", 0, small_inst)
    trace = drive(small_inst, algo, "multistage", stop_after_evals=19)  # `drive` stops one response early ...
    algo._ingest(json.loads(json.dumps(trace[-1][1])))                  # ... so feed the 20th evaluation by hand
    assert len(algo.evaluated) == 20
    assert algo.state["stage"] == 1 and algo.state["phase"] == "recommend"
    free = algo.evaluated[:2]
    algo.util = {i: 0.01 * (n + 1) for n, i in enumerate(algo.evaluated[2:])}
    rec = algo.recommend_ids()
    assert set(free) <= set(rec) and len(set(rec)) == 3
    assert algo.diagnostics["recommendations"][-1]["shortfall"] is True


def test_eiuu_feedback_off_multistage_unaffected_by_restriction(small_inst):
    algo = make_method("eiuu", 0, small_inst)
    trace = drive(small_inst, algo, "multistage", switches=Switches(utility_feedback=False))
    assert algo.util == {} and all(not x["shortfall"] for x in algo.diagnostics["recommendations"])
