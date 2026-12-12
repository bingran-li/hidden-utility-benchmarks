"""Layer 2: budgets, timing, illegal actions and switches (docs/human/TASKS.md)."""
import pytest

from bench.protocol import (AlternatingConfig, MultiStageConfig, Switches, is_standard,
                            make_session, public_info)

ALT, MS = AlternatingConfig(), MultiStageConfig()
OFF_U = Switches(utility_feedback=False)


def ev(i):
    return {"type": "evaluate", "design": i}


def ut(i):
    return {"type": "utility", "design": i}


def rec(*ids):
    return {"type": "recommend", "designs": list(ids)}


def ok(s, a):
    r = s.step(a)
    assert r["accepted"], r["error"]
    return r


def bad(s, a, code):
    before = (s.state(), s.record())
    r = s.step(a)
    assert not r["accepted"] and r["error"]["code"] == code, r
    assert r["result"] is None and (s.state(), s.record()) == before   # no budget consumed
    return r


def test_standard_configs_are_section_7_4():
    assert (ALT.property_budget, ALT.utility_budget, ALT.recommend_size) == (60, 6, 3)
    assert (MS.stages, MS.evals_per_stage, MS.recommend_size, MS.feedback_stages) == (3, 20, 3, (1, 2))
    assert is_standard(ALT) and is_standard(MS) and not is_standard(AlternatingConfig(property_budget=5))


# ---- Alternating ---------------------------------------------------------------
def test_alternating_budgets_and_free_order(inst):
    s = make_session(inst, ALT)
    ok(s, ev(0))
    r = ok(s, ut(0))
    assert r["result"] == {"design": 0, "utility": inst.u(0)}
    for i in range(1, 60):
        r = ok(s, ev(i))
        assert r["result"]["y"] == dict(zip("dEG", inst.f(i)))
    assert r["state"]["evaluations_remaining"] == 0
    bad(s, ev(60), "property_budget_exhausted")
    for i in range(1, 6):
        ok(s, ut(i))
    assert s.state()["utility_remaining"] == 0
    bad(s, ut(10), "utility_budget_exhausted")
    r = ok(s, rec(0, 5, 59))
    assert s.done and r["result"]["episode_finished"] and s.final_recommendation == [0, 5, 59]
    with pytest.raises(RuntimeError):
        s.step(ev(61))


def test_alternating_early_termination_unused_budget(inst):
    s = make_session(inst, ALT)
    for i in (10, 20, 30):
        ok(s, ev(i))
    ok(s, rec(30, 10, 20))
    assert s.done and len(s.evaluated) == 3 and s.utility_observed == []


def test_alternating_illegal_actions(inst):
    s = make_session(inst, ALT)
    bad(s, ut(0), "not_evaluated")
    bad(s, rec(0, 1, 2), "not_evaluated")
    ok(s, ev(0))
    bad(s, ev(0), "already_evaluated")
    ok(s, ut(0))
    bad(s, ut(0), "utility_already_observed")
    for a, code in [
        (ev(-1), "bad_design"), (ev(1408), "bad_design"), (ev(True), "bad_design"),
        (ev(1.0), "bad_design"), (ev("3"), "bad_design"), ({"type": "evaluate"}, "bad_design"),
        ({"type": "evaluate", "design": 1, "x": 1}, "bad_action"), ({"type": "peek"}, "bad_action_type"),
        ([1, 2], "bad_action"), (None, "bad_action"), ("evaluate 3", "bad_action"),
    ]:
        bad(s, a, code)
    ok(s, ev(1))
    ok(s, ev(2))
    bad(s, rec(0, 1), "bad_recommendation")
    bad(s, rec(0, 1, 2, 3), "bad_recommendation")
    bad(s, rec(0, 1, 1), "bad_recommendation")
    bad(s, {"type": "recommend", "designs": "0,1,2"}, "bad_recommendation")
    bad(s, rec(0, 1, 7), "not_evaluated")
    assert s.n_rejected == 20 and not s.done
    ok(s, rec(2, 1, 0))


def test_alternating_utility_switch_off(inst):
    s = make_session(inst, ALT, OFF_U)
    ok(s, ev(0))
    bad(s, ut(0), "utility_disabled")
    assert s.state()["utility_remaining"] == 0


# ---- Multi-stage ---------------------------------------------------------------
def run_stage(s, ids):
    for i in ids:
        ok(s, ev(i))


def test_multistage_timing_and_feedback(inst):
    s = make_session(inst, MS)
    assert s.state()["phase"] == "evaluate" and s.state()["stage"] == 1
    bad(s, rec(0, 1, 2), "stage_quota_not_reached")
    run_stage(s, range(19))
    bad(s, rec(0, 1, 2), "stage_quota_not_reached")
    ok(s, ev(19))
    assert s.state()["phase"] == "recommend" and len(s.evaluated) == 20
    bad(s, ev(20), "stage_quota_reached")
    bad(s, ut(0), "utility_not_an_action")
    bad(s, rec(0, 1, 20), "not_evaluated")
    r = ok(s, rec(0, 1, 2))
    assert r["result"]["utilities"] == [{"design": i, "utility": inst.u(i)} for i in (0, 1, 2)]
    assert r["state"]["stage"] == 2 and r["state"]["phase"] == "evaluate"
    run_stage(s, range(20, 40))
    assert len(s.evaluated) == 40
    r = ok(s, rec(25, 0, 39))
    assert [u["design"] for u in r["result"]["utilities"]] == [25, 0, 39]
    run_stage(s, range(40, 60))
    r = ok(s, rec(0, 25, 59))                      # final may reuse earlier recommendations
    assert r["result"]["utilities"] is None and r["result"]["episode_finished"] and s.done
    assert s.stage_recommendations == [[0, 1, 2], [25, 0, 39], [0, 25, 59]]
    assert len(s.utility_observed) == 6 and len(s.evaluated) == 60


def test_multistage_stage_sets_are_subsets_of_D_r(inst):
    s = make_session(inst, MS)
    run_stage(s, range(20))
    ok(s, rec(0, 1, 2))
    run_stage(s, range(20, 39))
    bad(s, rec(20, 21, 22), "stage_quota_not_reached")
    ok(s, ev(39))
    bad(s, rec(0, 1, 40), "not_evaluated")


def test_multistage_utility_switch_off(inst):
    s = make_session(inst, MS, OFF_U)
    for stage in range(3):
        run_stage(s, range(20 * stage, 20 * stage + 20))
        r = ok(s, rec(0, 1, 2))
        assert r["result"]["utilities"] is None
    assert s.done and s.utility_observed == []


def test_multistage_needs_enough_designs(small):
    with pytest.raises(ValueError):
        make_session(small, MultiStageConfig(stages=3, evals_per_stage=30))


# ---- switches in public info ----------------------------------------------------
@pytest.mark.parametrize("cfg", [ALT, MS])
def test_context_switch(inst, cfg):
    on = public_info(inst, cfg, Switches(context=True))
    off = public_info(inst, cfg, Switches(context=False))
    assert on["context"] == inst.context and "2.04 V" in on["context"]
    assert off["context"] is None
    assert off["properties"] == on["properties"]
    assert off["properties"] == [
        {"name": "d", "definition": "Absolute deviation of the absorption peak wavelength from 375 nm", "unit": "nm", "direction": "minimize"},
        {"name": "E", "definition": "Reduction potential relative to Li/Li+", "unit": "V", "direction": "minimize"},
        {"name": "G", "definition": "Solvation free energy of the neutral molecule in acetonitrile", "unit": "eV", "direction": "minimize"}]
    assert off["representations"] == on["representations"]


def test_utility_switch_in_public_rules(inst):
    assert public_info(inst, ALT, OFF_U)["rules"]["utility_budget"] == 0
    assert public_info(inst, ALT, Switches())["rules"]["utility_budget"] == 6
    assert public_info(inst, MS, OFF_U)["rules"]["feedback_stages"] == []
    assert public_info(inst, MS, Switches())["rules"]["feedback_stages"] == [1, 2]


def test_decision1_only_recommend_after_both_budgets(inst):
    """Decision 2026-12-06 item 1: only a recommendation ends the episode."""
    s = make_session(inst, ALT)
    for i in range(60):
        ok(s, ev(i))
    for i in range(6):
        ok(s, ut(i))
    assert not s.done
    bad(s, ev(60), "property_budget_exhausted")
    bad(s, ut(7), "utility_budget_exhausted")
    assert not s.done
    ok(s, rec(0, 1, 2))
    assert s.done


def test_decision3_repeated_design_counts_against_utility_budget(inst):
    """Decision 2026-12-06 item 3: N_u is counted per recommendation slot."""
    s = make_session(inst, MS)
    run_stage(s, range(20))
    ok(s, rec(0, 1, 2))
    run_stage(s, range(20, 40))
    r = ok(s, rec(0, 1, 2))
    assert [u["design"] for u in r["result"]["utilities"]] == [0, 1, 2]
    assert s.utility_observed == [0, 1, 2, 0, 1, 2] and r["state"]["utility_used"] == 6
