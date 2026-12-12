"""Runner, JSONL logs, independent verifier, information boundary, replay consistency."""
import ast
import json
from pathlib import Path

import pytest

from algorithms.random_example import RandomAlgorithm
from bench import runner as R
from bench.protocol import AlternatingConfig, MultiStageConfig, Switches
from bench.runner import run_episode
from tests.synth import CONTEXT_V3
from verifier import verify as V

ALT, MS = AlternatingConfig(), MultiStageConfig()
V2 = Path(__file__).resolve().parents[1]
SWITCHES = [Switches(c, u) for c in (True, False) for u in (True, False)]


def ev(i):
    return {"type": "evaluate", "design": i}


def rec(*ids):
    return {"type": "recommend", "designs": list(ids)}


class Scripted:
    def __init__(self, actions, crash_at=None):
        self.actions, self.crash_at, self.n = list(actions), crash_at, 0

    def start(self, public):
        pass

    def act(self, feedback):
        self.n += 1
        if self.n == self.crash_at:
            raise RuntimeError("boom")
        return self.actions.pop(0) if self.actions else ev(-1)


class Spy:
    """Wraps an algorithm, keeps every message it receives (canonical JSON text)."""
    def __init__(self, inner):
        self.inner, self.messages = inner, []

    def start(self, public):
        self.messages.append(("start", public, json.dumps(public)))
        self.inner.start(public)
        public["representations"]["designs"].clear()        # mutation must not reach the benchmark

    def act(self, feedback):
        self.messages.append(("act", feedback, json.dumps(feedback)))
        return self.inner.act(feedback)


ALT_SCRIPT = [{"type": "utility", "design": 0}, ev(0), ev(0), {"type": "utility", "design": 0},
              {"type": "utility", "design": 0}, {"type": "peek"}, {1, 2}, ev(1), ev(2),
              rec(0, 1, 1), rec(0, 1, 9), rec(2, 0, 1)]
MS_SCRIPT = ([rec(0, 1, 2)] + [ev(i) for i in range(20)] + [ev(20), {"type": "utility", "design": 0},
             rec(0, 1, 2)] + [ev(i) for i in range(20, 40)] + [rec(39, 1, 2)]
             + [ev(i) for i in range(40, 60)] + [rec(0, 39, 59)])


def run(inst, cfg, algo, path, switches=Switches(), **kw):
    return run_episode(inst, cfg, algo, switches, path, {"seed": getattr(algo, "seed", None)}, **kw)


def records(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def strip_times(recs):
    out = []
    for r in recs:
        r = dict(r)
        r.pop("t", None)
        r.pop("wall_seconds", None)
        out.append(r)
    return out


# ---- verifier passes on genuine logs --------------------------------------------
@pytest.mark.parametrize("cfg", [ALT, MS])
@pytest.mark.parametrize("switches", SWITCHES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_runs_verify(inst, table_dir, tmp_path, cfg, switches, seed):
    log = tmp_path / "ep.jsonl"
    end = run(inst, cfg, RandomAlgorithm(seed), log, switches)
    assert end["status"] == "completed" and end["label"] == "pilot"
    assert end["counts"]["property_evaluations"] == 60 and end["counts"]["rejected"] == 0
    rep = V.verify(log, table_dir, CONTEXT_V3, require_standard=True)
    assert rep["ok"], rep["errors"]
    assert rep["recomputed_scores"]["regret"] == pytest.approx(end["scores"]["regret"], abs=1e-12)
    if cfg is MS:
        assert len(end["scores"]["intermediate_set_utilities"]) == 2
        assert end["counts"]["utility_observations"] == (6 if switches.utility_feedback else 0)


@pytest.mark.parametrize("cfg,script", [(ALT, ALT_SCRIPT), (MS, MS_SCRIPT)])
def test_scripted_illegal_actions_verify(inst, table_dir, tmp_path, cfg, script):
    log = tmp_path / "ep.jsonl"
    end = run(inst, cfg, Scripted(script), log)
    assert end["status"] == "completed"
    assert end["counts"]["rejected"] == (7 if cfg is ALT else 3)
    steps = [r for r in records(log) if r["kind"] == "step"]
    unser = [s for s in steps if "__unserializable__" in s["action"]]
    assert cfg is MS or (len(unser) == 1 and unser[0]["response"]["error"]["code"] == "bad_action")
    rep = V.verify(log, table_dir, CONTEXT_V3)
    assert rep["ok"], rep["errors"]


def test_harness_abort_and_algorithm_error_verify(inst, table_dir, tmp_path):
    """Decision 2026-12-06 item 2: failures count as no recommendation, regret = u* - min U*."""
    end = run(inst, ALT, Scripted([ev(0)]), tmp_path / "a.jsonl", max_rejected=25)
    sc = end["scores"]
    assert end["status"] == "aborted" and end["counts"]["rejected"] == 25 and sc["failed"]
    assert sc["u_min"] == min(inst.u(i) for i in range(inst.n_designs))
    assert sc["u_final"] == sc["u_min"] and sc["regret"] == inst.u_star() - sc["u_min"]
    assert sc["best_evaluated_utility"] == inst.u(0)
    assert sc["search_loss"] + sc["select_loss"] == pytest.approx(sc["regret"], abs=1e-15)
    assert V.verify(tmp_path / "a.jsonl", table_dir, CONTEXT_V3)["ok"]

    end = run(inst, MS, Scripted([ev(i) for i in range(20)] + [rec(0, 1, 2)] + [ev(i) for i in range(20, 30)], crash_at=24), tmp_path / "b.jsonl")
    sc = end["scores"]
    assert end["status"] == "algorithm_error" and "boom" in end["reason"] and sc["failed"]
    assert end["evaluated"] == list(range(20)) + [20, 21] and end["stage_recommendations"] == [[0, 1, 2]]
    assert sc["intermediate_set_utilities"] == [max(inst.u(i) for i in (0, 1, 2)), None]
    assert sc["regret"] == inst.u_star() - inst.u_min()
    assert V.verify(tmp_path / "b.jsonl", table_dir, CONTEXT_V3)["ok"]

    end = run(inst, ALT, Scripted([], crash_at=1), tmp_path / "c.jsonl")   # nothing evaluated
    sc = end["scores"]
    assert sc["best_evaluated_utility"] is None and sc["select_loss"] == 0.0
    assert sc["search_loss"] == sc["regret"] == inst.u_star() - inst.u_min()
    assert V.verify(tmp_path / "c.jsonl", table_dir, CONTEXT_V3)["ok"]


def test_failure_rate_summary_keeps_failures(inst, table_dir, tmp_path):
    ends = [run(inst, ALT, RandomAlgorithm(0), tmp_path / "ok.jsonl"),
            run(inst, ALT, Scripted([ev(0)]), tmp_path / "ab.jsonl", max_rejected=5),
            run(inst, ALT, Scripted([], crash_at=1), tmp_path / "er.jsonl")]
    summ = R.summarize(ends)
    assert summ["episodes"] == 3 and summ["failed"] == 2 and summ["failure_rate"] == pytest.approx(2 / 3)
    assert summ["failed_by_status"] == {"aborted": 1, "algorithm_error": 1}
    assert summ["mean_regret_all"] == pytest.approx(sum(e["scores"]["regret"] for e in ends) / 3)
    logs = [str(tmp_path / n) for n in ("ok.jsonl", "ab.jsonl", "er.jsonl")]
    assert V.main(["--log", *logs, "--data-dir", str(table_dir), "--context", str(CONTEXT_V3)]) == 0


def test_require_standard_flags_nonstandard_protocol(small, small_dir, tmp_path):
    cfg = AlternatingConfig(property_budget=10, utility_budget=2)
    log = tmp_path / "ep.jsonl"
    run(small, cfg, RandomAlgorithm(0), log)
    assert V.verify(log, small_dir, CONTEXT_V3)["ok"]
    rep = V.verify(log, small_dir, CONTEXT_V3, require_standard=True)
    assert not rep["ok"] and any("frozen" in e for e in rep["errors"])


def test_log_never_overwritten(inst, tmp_path):
    log = tmp_path / "ep.jsonl"
    run(inst, ALT, RandomAlgorithm(0), log)
    with pytest.raises(FileExistsError):
        run(inst, ALT, RandomAlgorithm(0), log)


# ---- tampering is detected --------------------------------------------------------
def _tamper(src, dst, fn):
    recs = records(src)
    fn(recs)
    dst.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return dst


def _first_step(recs, pred):
    return next(r for r in recs if r["kind"] == "step" and pred(r))


TAMPERS = {
    "y_value": lambda rs: _first_step(rs, lambda r: r["response"]["accepted"]
                                      and "y" in r["response"]["result"])["response"]["result"]["y"].__setitem__("d", 0.0),
    "accept_flip": lambda rs: _first_step(rs, lambda r: not r["response"]["accepted"])["response"].__setitem__("accepted", True),
    "utility_value": lambda rs: _first_step(rs, lambda r: r["action"].get("type") == "utility"
                                            and r["response"]["accepted"])["response"]["result"].__setitem__("utility", 1.0),
    "regret": lambda rs: rs[-1]["scores"].__setitem__("regret", 0.0),
    "failed_flag": lambda rs: rs[-1]["scores"].__setitem__("failed", True),
    "final_rec": lambda rs: rs[-1].__setitem__("final_recommendation", [0, 1, 3]),
    "drop_step": lambda rs: rs.pop(3),
    "context_leak": lambda rs: rs[0]["public_info"].__setitem__("hint", 0.9463),
    "budget_edit": lambda rs: rs[0]["protocol"].__setitem__("utility_budget", 7),
    "data_sha": lambda rs: rs[0]["instance"].__setitem__("data_sha256", "0" * 64),
    "label": lambda rs: rs[-1].__setitem__("label", "final"),
    "u_constant": lambda rs: rs[0]["instance"]["utility"].__setitem__("e_mid", 2.2),
}


@pytest.mark.parametrize("name", sorted(TAMPERS))
def test_verifier_detects_tampering(inst, table_dir, tmp_path, name):
    log = tmp_path / "ep.jsonl"
    run(inst, ALT, Scripted(ALT_SCRIPT), log)
    assert V.verify(log, table_dir, CONTEXT_V3)["ok"]
    bad = _tamper(log, tmp_path / "bad.jsonl", TAMPERS[name])
    rep = V.verify(bad, table_dir, CONTEXT_V3)
    assert not rep["ok"], name


def test_verifier_detects_wrong_table(inst, small_dir, table_dir, tmp_path):
    from tests.synth import write_table
    log = tmp_path / "ep.jsonl"
    run(inst, MS, RandomAlgorithm(3), log)
    other = write_table(tmp_path / "other", seed=999)
    assert not V.verify(log, other, CONTEXT_V3)["ok"]


# ---- information boundary ----------------------------------------------------------
@pytest.mark.parametrize("cfg", [ALT, MS])
def test_information_boundary(inst, tmp_path, cfg):
    spy = Spy(RandomAlgorithm(5))
    run(inst, cfg, spy, None)
    plain = (dict, list, str, int, float, bool, type(None))

    def walk(v):
        assert isinstance(v, plain)
        if isinstance(v, dict):
            assert all(isinstance(k, str) for k in v)
            [walk(x) for x in v.values()]
        elif isinstance(v, list):
            [walk(x) for x in v]

    def floats(v):
        if isinstance(v, float):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from floats(x)
        elif isinstance(v, list):
            for x in v:
                yield from floats(x)

    seen_eval, seen_util = set(), set()
    hidden_words = ("u_star", "g_min", "g_max", "e_mid", "argmax", "utility_spec")
    for kind, msg, text in spy.messages:
        walk(msg)
        assert not any(w in text for w in hidden_words)
        if kind == "act" and msg and msg["accepted"]:     # what this very message legitimately reveals
            res = msg["result"]
            if "y" in res:
                seen_eval.add(res["design"])
            if "utility" in res:
                seen_util.add(res["design"])
            for u in res.get("utilities") or []:
                seen_util.add(u["design"])
        values = set(floats(msg))               # every number the algorithm can read here
        for i in range(inst.n_designs):
            if i not in seen_eval:
                assert not values & set(inst.f(i)), f"f({i}) leaked before evaluation"
            if i not in seen_util:
                assert inst.u(i) not in values, f"U*({i}) leaked before observation"
    assert len(seen_eval) == 60
    # nothing about the score is sent after the episode either: the last message is pre-final
    assert spy.messages[-1][1]["state"]["done"] is False


def test_public_info_has_no_floats_without_descriptors(inst):
    from bench.protocol import public_info
    def floats(v):
        if isinstance(v, float):
            yield v
        elif isinstance(v, dict):
            for x in v.values():
                yield from floats(x)
        elif isinstance(v, list):
            for x in v:
                yield from floats(x)
    for cfg in (ALT, MS):
        assert list(floats(public_info(inst, cfg, Switches()))) == []


def _imports(path):
    tree = ast.parse(Path(path).read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add("." if node.level else (node.module or "").split(".")[0])
    return names


def test_code_dependency_boundaries():
    for p in (V2 / "bench").glob("*.py"):
        assert not _imports(p) & {"algorithms", "tests", "verifier"}, p
    for p in (V2 / "algorithms").glob("*.py"):
        assert not _imports(p) & {"bench", "verifier", "tests", "."}, p
    assert not _imports(V2 / "verifier" / "verify.py") & {"bench", "algorithms", "tests", "."}


# ---- replay consistency ------------------------------------------------------------
@pytest.mark.parametrize("cfg", [ALT, MS])
def test_same_seed_same_log(inst, tmp_path, cfg):
    a, b, c = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    run(inst, cfg, RandomAlgorithm(7), a)
    run(inst, cfg, RandomAlgorithm(7), b)
    run(inst, cfg, RandomAlgorithm(8), c)
    assert strip_times(records(a)) == strip_times(records(b))
    assert strip_times(records(a))[1:] != strip_times(records(c))[1:]


def test_logged_actions_replay_to_same_log(inst, tmp_path):
    """Feeding the logged actions back through a fresh session reproduces every response."""
    a = tmp_path / "a.jsonl"
    run(inst, MS, RandomAlgorithm(11), a)
    actions = [r["action"] for r in records(a) if r["kind"] == "step"]
    b = tmp_path / "b.jsonl"
    run(inst, MS, Scripted(actions), b)
    ra, rb = strip_times(records(a)), strip_times(records(b))
    assert ra[1:] == rb[1:]
    assert ra[0]["public_info_sha256"] == rb[0]["public_info_sha256"]


def test_cli_end_to_end(table_dir, tmp_path, capsys):
    out = tmp_path / "runs"
    assert R.main(["--data-dir", str(table_dir), "--context", str(CONTEXT_V3), "--protocol", "multistage",
                   "--algorithm", "algorithms.random_example:RandomAlgorithm", "--seeds", "0-2",
                   "--out", str(out)]) == 0
    logs = sorted(str(p) for p in out.glob("*.jsonl"))
    assert len(logs) == 3
    assert V.main(["--log", *logs, "--data-dir", str(table_dir), "--context", str(CONTEXT_V3),
                   "--require-standard"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert all((x.get("summary") or x)["label"] == "pilot" for x in lines)
    assert [x["summary"]["failure_rate"] for x in lines if "summary" in x] == [0.0, 0.0]
