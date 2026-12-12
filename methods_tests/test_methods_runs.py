"""Integration: every method on a synthetic task under both protocols (runner + independent verifier)."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench.instance import load_instance
from bench.protocol import STANDARD_CONFIGS, Switches
from bench.runner import run_episode
from methods.base import N_INIT
from methods.registry import METHODS
from methods_tests.conftest import CONTEXT
from pilot.run_methods import make_method, run_one

V2 = Path(__file__).resolve().parents[1]
PROTOCOLS = ["alternating", "multistage"]
NAMES = list(METHODS)


def actions_of(log: Path):
    return [json.loads(l)["action"] for l in log.read_text().splitlines() if json.loads(l)["kind"] == "step"]


def run_logged(inst, name, protocol, seed, tmp, switches=Switches(), tag=""):
    log = tmp / f"{name}-{protocol}-{seed}{tag}.jsonl"
    algo = make_method(name, seed, inst)
    end = run_episode(inst, STANDARD_CONFIGS[protocol], algo, switches, log,
                      {"seed": seed, "method": name, "privileged": bool(algo.PRIVILEGED)})
    return end, log, algo


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("name", NAMES)
def test_runs_clean_and_reproducibly_and_verifies(small_inst, small_dir, tmp_path, name, protocol):
    end1, log1, _ = run_logged(small_inst, name, protocol, 4, tmp_path, tag="a")
    end2, log2, _ = run_logged(small_inst, name, protocol, 4, tmp_path, tag="b")
    assert end1["status"] == "completed" and end1["scores"]["failed"] is False
    assert end1["counts"]["rejected"] == 0                                  # no illegal action
    assert end1["counts"]["property_evaluations"] == 60
    assert actions_of(log1) == actions_of(log2)                              # same seed, same run
    assert end1["scores"]["regret"] == end2["scores"]["regret"]
    other, log3, _ = run_logged(small_inst, name, protocol, 5, tmp_path, tag="c")
    assert actions_of(log3) != actions_of(log1)                              # different seed, different run
    proc = subprocess.run([sys.executable, "-I", str(V2 / "verifier" / "verify.py"), "--data-dir", str(small_dir),
                           "--context", str(CONTEXT), "--log", str(log1), "--require-standard"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_same_seed_gives_same_initial_design_across_methods(small_inst, tmp_path):
    firsts = {}
    for name in NAMES:
        _, log, _ = run_logged(small_inst, name, "alternating", 2, tmp_path)
        evals = [a for a in actions_of(log) if a["type"] == "evaluate"][:N_INIT]
        firsts[name] = [a["design"] for a in evals]
    assert len({tuple(v) for v in firsts.values()}) == 1 and len(set(firsts["random"])) == N_INIT


def test_random_matches_the_window_a_example_algorithm_statistically_not_by_stream(small_inst, tmp_path):
    # both are uniform random-search implementations; only legality is compared here
    from algorithms.random_example import RandomAlgorithm
    end = run_episode(small_inst, STANDARD_CONFIGS["alternating"], RandomAlgorithm(0), Switches(), None, {})
    assert end["counts"]["rejected"] == 0


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_eiuu_switches_and_no_illegal_actions(small_inst, tmp_path, protocol):
    for sw in (Switches(context=False), Switches(utility_feedback=False), Switches(False, False)):
        end, _, algo = run_logged(small_inst, "eiuu", protocol, 1, tmp_path, sw, tag=f"-{sw.context}{sw.utility_feedback}")
        assert end["status"] == "completed" and end["counts"]["rejected"] == 0
        if not sw.utility_feedback:
            assert end["counts"]["utility_observations"] == 0 or protocol == "multistage"
            assert all(p["n_util"] == 0 for p in algo.diagnostics["posterior"])
    # C does not change EI-UU at all (it never reads C)
    a = run_logged(small_inst, "eiuu", protocol, 1, tmp_path, Switches(context=True), tag="-c1")[1]
    b = run_logged(small_inst, "eiuu", protocol, 1, tmp_path, Switches(context=False), tag="-c0")[1]
    assert actions_of(a) == actions_of(b)


def test_eiuu_alternating_uses_utility_budget_with_forced_rule(small_inst, tmp_path):
    end, log, algo = run_logged(small_inst, "eiuu", "alternating", 3, tmp_path)
    assert end["counts"]["utility_observations"] == 6                        # rule (ii) guarantees the budget is used
    dec = algo.diagnostics["decisions"]
    assert dec[0]["n_util"] == 0 and dec[0]["reason"] in ("kg", "ei")
    assert all(d["reason"] in ("kg", "ei", "forced") for d in dec)
    util_steps = [a for a in actions_of(log) if a["type"] == "utility"]
    assert len({a["design"] for a in util_steps}) == 6                       # each design observed once
    # the first utility observation, if any, is immediately followed by a second one (rule (i))
    acts = [a["type"] for a in actions_of(log)]
    if "utility" in acts:
        i = acts.index("utility")
        assert acts[i + 1] == "utility"
    for d in dec:
        if d["reason"] == "forced":
            assert d["choice"] == "utility"
    assert sum(a["type"] == "evaluate" for a in actions_of(log)) == 60


def test_eiuu_multistage_updates_posterior_after_feedback(small_inst, tmp_path):
    end, log, algo = run_logged(small_inst, "eiuu", "multistage", 3, tmp_path)
    posts = algo.diagnostics["posterior"]
    assert posts[0]["n_util"] == 0                                           # stage-1 recommendation: prior only
    assert any(p["n_util"] >= 3 and p["n_pairs"] >= 3 for p in posts)        # stage-1 feedback entered the posterior
    assert len(algo.diagnostics["recommendations"]) == 3


def test_oracle_requires_explicit_privileged_utility_and_ranks_by_it(small_inst):
    cls = METHODS["oracle"]
    with pytest.raises(TypeError):
        cls(0)                                                               # no default access to U*
    with pytest.raises(TypeError):
        cls(0, privileged_utility=3)
    algo = make_method("oracle", 0, small_inst)
    assert algo.PRIVILEGED and all(not METHODS[n].PRIVILEGED for n in NAMES if n != "oracle")
    end = run_episode(small_inst, STANDARD_CONFIGS["multistage"], algo, Switches(), None, {})
    # final recommendation = top-3 by U* among everything evaluated
    ev = end["evaluated"]
    top = sorted(ev, key=lambda i: (-small_inst.u(i), i))[:3]
    assert sorted(end["final_recommendation"]) == sorted(top)


def test_dependency_and_privilege_boundaries():
    banned = {"bench", "verifier", "pilot", "tests", "methods_tests", "algorithms"}
    texts = {}
    for f in (V2 / "methods").glob("*.py"):
        tree = ast.parse(f.read_text())
        texts[f.name] = f.read_text()
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            for n in names:
                assert n.split(".")[0] not in banned, f"{f.name} imports {n}"
    # the benchmark does not import the methods either
    for f in (V2 / "bench").glob("*.py"):
        assert "methods" not in {n.split(".")[0] for node in ast.walk(ast.parse(f.read_text()))
                                 for n in ([a.name for a in node.names] if isinstance(node, ast.Import)
                                           else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])}
    # U* enters `methods/` only through oracle.py
    for name, text in texts.items():
        if name != "oracle.py":
            assert "privileged_utility" not in text, name


def test_every_method_declares_items_a_to_f():
    for name, cls in METHODS.items():
        assert set(cls.SPEC) >= {"name", "a", "b", "c", "d", "e", "f"}, name
        assert all(isinstance(cls.SPEC[k], str) and len(cls.SPEC[k]) > 10 for k in "abcdef"), name


def test_seed_must_be_an_int():
    for cls in (METHODS["random"], METHODS["ehvi"], METHODS["parego"], METHODS["eiuu"]):
        with pytest.raises(TypeError):
            cls(True)
        with pytest.raises(TypeError):
            cls("0")
