#!/usr/bin/env python3
"""Independent verifier for redoxmers v2 JSONL episode logs (PILOT).

Deliberately imports NOTHING from the benchmark package: it re-parses the
table, re-implements U* (docs/human/TASKS.md) with a different code path, re-implements
the §7.4 state machines, replays every logged action, recomputes every
response the algorithm should have received, and recomputes all scores.

usage: python verify.py --data-dir DIR --log episode.jsonl [--context context-v3.txt]
                        [--require-standard] [--json]
Exit code 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

CANON_DATA = "89465c7710966da17296026575fd907b98cf93cfb81d3351efbf642b811abbb5"
CANON_G = (-1.18847838, -0.29354148)
STANDARD = {
    "alternating": {"property_budget": 60, "utility_budget": 6, "recommend_size": 3, "name": "alternating"},
    "multistage": {"stages": 3, "evals_per_stage": 20, "recommend_size": 3,
                   "feedback_stages": [1, 2], "name": "multistage"},
}
PROPS = [{"name": "d", "definition": "Absolute deviation of the absorption peak wavelength from 375 nm", "unit": "nm", "direction": "minimize"},
         {"name": "E", "definition": "Reduction potential relative to Li/Li+", "unit": "V", "direction": "minimize"},
         {"name": "G", "definition": "Solvation free energy of the neutral molecule in acetonitrile", "unit": "eV", "direction": "minimize"}]
TOL = 1e-12


class Fail(Exception):
    pass


# ---- table & utility (independent implementation) ---------------------------
def read_table(data_dir: Path):
    cfg = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
    params = cfg["parameters"]
    if isinstance(params, dict):
        params = [dict(v, name=k) for k, v in params.items()]
    options = [[str(o) for o in p["options"]] for p in params]
    raw = (data_dir / "data.csv").read_bytes()
    lines = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    lines = [ln for ln in lines if ln]
    try:
        [float(v) for v in lines[0][-3:]]
    except ValueError:
        lines = lines[1:]
    lookup = [{o: n for n, o in enumerate(opts)} for opts in options]
    cats, ys = [], []
    for ln in lines:
        k = len(options)
        cats.append([lookup[j][ln[j].strip()] for j in range(k)])
        ys.append([float(v) for v in ln[k:k + 3]])
    return options, cats, ys, hashlib.sha256(raw).hexdigest()


def make_utility(ys, data_sha):
    gs = [y[2] for y in ys]
    lo, hi = min(gs), max(gs)
    if data_sha == CANON_DATA:
        if (lo, hi) != CANON_G:
            raise Fail("canonical table G range differs from §7.3 constants")
        lo, hi = CANON_G

    def u(y):
        d, e, g = y
        dl = math.exp(-((max(0.0, d - 25.0) / 25.0) ** 2) / 2.0)
        de = 0.5 * (1.0 - math.tanh((e - 2.04) / 0.10 / 2.0))
        dg = (hi - g) / (hi - lo)
        return math.cbrt(dl * de * dg)
    return u, (lo, hi)


def scenario_utility(ys, spec):
    """Independent replay of the frozen landscapes/1 definitions on table rows."""
    low = list(map(min, zip(*ys)))
    high = list(map(max, zip(*ys)))
    name = spec.get("scenario")
    if spec != {"version": "redoxmers-landscapes/1", "scenario": name,
                "low": low, "high": high} or any(a >= b for a, b in zip(low, high)):
        raise Fail("scenario version or calibration differs")
    targets = {"near": (.07, .18, .35), "shallow": (.10, .20, .34),
               "transition": (.16, .25, .45), "central": (.32, .42, .60),
               "deep": (.50, .60, .72)}
    scales = {"localized-e": (.08, .11, .38), "localized-g": (.17, .20, .12)}
    if name not in ("aligned", *scales, *targets, "bimodal", "diffuse", "interaction"):
        raise Fail("unknown scenario")

    def normalize(y):
        return tuple((y[j] - low[j]) / (high[j] - low[j]) for j in range(3))

    # Check the simultaneous improvement against every row, without a skyline routine.
    rows = [normalize(y) for y in ys] if name == "aligned" else []

    def u(y):
        z = normalize(y)
        d, e, g = z
        if name == "aligned":
            return math.exp(-max(min(d - a, e - b, g - c) for a, b, c in rows) / .08)
        if name in scales:
            a, b, c = scales[name]
            loss = max(d / a, e / b, g / c) ** 2
        elif name in targets:
            loss = (math.dist(z, targets[name]) / .085) ** 2
        elif name == "bimodal":
            loss = min(math.dist(z, (.05, .09, .34)) / .085,
                       math.dist(z, (.48, .55, .70)) / .06) ** 2
        elif name == "diffuse":
            nearest = tuple(max(t - .20, min(t + .20, x)) for x, t in zip(z, targets["central"]))
            loss = (math.dist(z, nearest) / .12) ** 2
        else:
            loss = ((g - .25 - .9*d*d - .4*e) / .03) ** 2 + ((d + e - .75) / .12) ** 2
        return math.exp(-loss / 2)
    return u


def close(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(float(a) - float(b)) <= TOL
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


# ---- independent state machine ----------------------------------------------
class Replay:
    def __init__(self, proto: dict, switches: dict, n: int, ys, util):
        self.p, self.sw, self.n, self.ys, self.util = proto, switches, n, ys, util
        self.alt = proto["name"] == "alternating"
        self.ev, self.uobs, self.stage_recs, self.final = [], [], [], None
        self.stage, self.done, self.rejected, self.steps = 1, False, 0, 0

    def ubudget(self):
        return self.p["utility_budget"] if self.sw["utility_feedback"] else 0

    def stage_evals(self):
        return len(self.ev) - (self.stage - 1) * self.p["evals_per_stage"]

    def phase(self):
        if self.done:
            return "finished"
        return "evaluate" if self.stage_evals() < self.p["evals_per_stage"] else "recommend"

    def state(self):
        if self.alt:
            return {"protocol": "alternating", "done": self.done, "evaluations_used": len(self.ev),
                    "evaluations_remaining": self.p["property_budget"] - len(self.ev),
                    "utility_used": len(self.uobs), "utility_remaining": self.ubudget() - len(self.uobs)}
        return {"protocol": "multistage", "done": self.done, "stage": self.stage, "phase": self.phase(),
                "stage_evaluations_remaining": 0 if self.done else self.p["evals_per_stage"] - self.stage_evals(),
                "evaluations_used": len(self.ev), "utility_used": len(self.uobs)}

    @staticmethod
    def isint(v):
        return type(v) is int

    def legal(self, a):
        """Return (error_code or None, result)."""
        if not isinstance(a, dict) or "__unserializable__" in a:
            return "bad_action", None
        t = a.get("type")
        allowed = {"evaluate": "design", "utility": "design", "recommend": "designs"}
        if not self.alt:
            if t == "utility":
                return "utility_not_an_action", None
            allowed.pop("utility")
        if t not in allowed:
            return "bad_action_type", None
        if set(a) - {"type", allowed[t]}:
            return "bad_action", None
        if t == "utility" and not self.sw["utility_feedback"]:
            return "utility_disabled", None
        if t in ("evaluate", "utility"):
            i = a.get("design")
            if not self.isint(i) or not 0 <= i < self.n:
                return "bad_design", None
        if t == "evaluate":
            if self.alt and len(self.ev) >= self.p["property_budget"]:
                return "property_budget_exhausted", None
            if not self.alt and self.phase() != "evaluate":
                return "stage_quota_reached", None
            if i in self.ev:
                return "already_evaluated", None
            self.ev.append(i)
            d, e, g = self.ys[i]
            return None, {"design": i, "y": {"d": d, "E": e, "G": g}}
        if t == "utility":
            if len(self.uobs) >= self.ubudget():
                return "utility_budget_exhausted", None
            if i not in self.ev:
                return "not_evaluated", None
            if i in self.uobs:
                return "utility_already_observed", None
            self.uobs.append(i)
            return None, {"design": i, "utility": self.util(self.ys[i])}
        # recommend
        if not self.alt and self.phase() != "recommend":
            return "stage_quota_not_reached", None
        ids, m = a.get("designs"), self.p["recommend_size"]
        if not isinstance(ids, list) or not all(self.isint(i) for i in ids) or len(ids) != m or len(set(ids)) != m:
            return "bad_recommendation", None
        if any(i not in self.ev for i in ids):
            return "not_evaluated", None
        if self.alt:
            self.final, self.done = list(ids), True
            return None, {"designs": list(ids), "episode_finished": True}
        r = self.stage
        self.stage_recs.append(list(ids))
        res = {"stage": r, "designs": list(ids), "utilities": None}
        if self.sw["utility_feedback"] and r in self.p["feedback_stages"]:
            res["utilities"] = [{"design": i, "utility": self.util(self.ys[i])} for i in ids]
            self.uobs.extend(ids)
        if r == self.p["stages"]:
            self.final, self.done = list(ids), True
            res["episode_finished"] = True
        else:
            self.stage += 1
            res["episode_finished"] = False
        return None, res


# ---- checks -------------------------------------------------------------------
def check_public(pub, header, options, cats, context_text, errors):
    allowed = {"schema", "context", "properties", "representations", "n_designs", "rules"}
    if set(pub) != allowed:
        errors.append(f"public_info keys {sorted(pub)} != {sorted(allowed)}")
        return

    def floats(v, path):
        if isinstance(v, float):
            yield path
        elif isinstance(v, dict):
            for k, x in v.items():
                if path == "representations" and k == "descriptors":
                    continue
                yield from floats(x, f"{path}.{k}" if path else k)
        elif isinstance(v, list):
            for x in v:
                yield from floats(x, path)
    leaked = sorted(set(floats(pub, "")))
    if leaked:
        errors.append(f"public_info contains numeric floats outside descriptors: {leaked[:5]}")
    sw = header["switches"]
    if not sw["context"] and pub["context"] is not None:
        errors.append("context switch off but context present")
    if sw["context"] and context_text is not None and pub["context"] != context_text:
        errors.append("public context differs from the context file")
    if pub["properties"] != PROPS:
        errors.append("public properties (name/definition/unit/direction) differ")
    designs = pub["representations"]["designs"]
    if pub["n_designs"] != len(cats) or len(designs) != len(cats):
        errors.append("design count differs from table")
        return
    for i, (rec, cat) in enumerate(zip(designs, cats)):
        onehot = []
        for j, k in enumerate(cat):
            onehot += [1 if q == k else 0 for q in range(len(options[j]))]
        if rec != {"id": i, "labels": [options[j][k] for j, k in enumerate(cat)], "onehot": onehot}:
            errors.append(f"design {i}: public representation differs from table")
            break
    rules = pub["rules"]
    p = header["protocol"]
    if p["name"] == "alternating":
        want = {"property_budget": p["property_budget"], "recommend_size": p["recommend_size"],
                "utility_budget": p["utility_budget"] if sw["utility_feedback"] else 0}
    else:
        want = {"stages": p["stages"], "evals_per_stage": p["evals_per_stage"], "recommend_size": p["recommend_size"],
                "feedback_stages": p["feedback_stages"] if sw["utility_feedback"] else []}
    for k, v in want.items():
        if rules.get(k) != v:
            errors.append(f"public rules.{k}={rules.get(k)} != {v}")
    digest = hashlib.sha256(json.dumps(pub, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                            .encode("utf-8")).hexdigest()
    if digest != header["public_info_sha256"]:
        errors.append("public_info_sha256 mismatch")


def verify(log_path, data_dir, context_path=None, require_standard=False, *, expected_scenario=None) -> dict:
    errors, scores = [], None
    options, cats, ys, data_sha = read_table(Path(data_dir))
    util, g_range = make_utility(ys, data_sha)
    records = [json.loads(ln) for ln in Path(log_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(records) < 2 or records[0].get("kind") != "header" or records[-1].get("kind") != "end":
        return {"ok": False, "errors": ["log must start with header and end with end record"]}
    header, steps, end = records[0], records[1:-1], records[-1]
    if any(r.get("kind") != "step" for r in steps):
        errors.append("non-step record between header and end")
    if header.get("label") != "pilot" or end.get("label") != "pilot":
        errors.append("records not labelled pilot")
    inst = header["instance"]
    if inst["data_sha256"] != data_sha:
        errors.append("log data_sha256 differs from the table given to the verifier")
    spec = inst["utility"]
    scenario = spec.get("scenario", "original")
    if expected_scenario is not None and scenario != expected_scenario:
        errors.append("unexpected utility scenario")
    if "scenario" in spec or "version" in spec:
        try:
            util = scenario_utility(ys, spec)
        except Fail as exc:
            return {"ok": False, "errors": [str(exc)], "recomputed_scores": None}
    else:
        if [spec.get("g_min"), spec.get("g_max")] != list(g_range):
            errors.append("logged U* G range differs")
        for key, val in (("d_window", 25.0), ("d_sigma", 25.0), ("e_mid", 2.04), ("e_slope", 0.10)):
            if spec.get(key) != val:
                errors.append(f"logged U* constant {key} differs from §7.3")
    proto = header["protocol"]
    claimed = header["protocol_standard"]
    actual = proto == STANDARD.get(proto.get("name"))
    if claimed != actual:
        errors.append("protocol_standard flag is wrong")
    if require_standard and not actual:
        errors.append("protocol is not the frozen §7.4 configuration")
    context_text = None
    if context_path is not None:
        raw = Path(context_path).read_bytes()
        context_text = raw.decode("utf-8")
        if header["switches"]["context"] and inst["context_sha256"] != hashlib.sha256(raw).hexdigest():
            errors.append("context SHA256 differs")
    check_public(header["public_info"], header, options, cats, context_text, errors)

    rp = Replay(proto, header["switches"], len(cats), ys, util)
    for k, rec in enumerate(steps, start=1):
        if rec.get("i") != k:
            errors.append(f"step numbering broken at {k}")
            break
        if rp.done:
            errors.append(f"step {k} logged after the episode finished")
            break
        rp.steps += 1
        code, result = rp.legal(rec["action"])
        if code is not None:
            rp.rejected += 1
        want = {"accepted": code is None, "result": result, "state": rp.state()}
        got = rec["response"]
        if not isinstance(got, dict) or set(got) != {"accepted", "error", "result", "state"}:
            errors.append(f"step {k}: response keys wrong")
            break
        got_code = got["error"]["code"] if isinstance(got.get("error"), dict) else None
        if got_code != code:
            errors.append(f"step {k}: error code {got_code!r}, verifier expects {code!r}")
            break
        if not close({x: got[x] for x in want}, want):
            errors.append(f"step {k}: response differs from independent replay")
            break

    if not errors:
        status = end["status"]
        if status == "completed" and not rp.done:
            errors.append("end says completed but replay is not finished")
        if status != "completed" and rp.done:
            errors.append("replay finished but end status is not completed")
        if status == "aborted" and rp.rejected < header["harness"]["max_rejected"]:
            errors.append("aborted before reaching the harness cap")
        for key, val in (("evaluated", rp.ev), ("utility_observed", rp.uobs),
                         ("stage_recommendations", rp.stage_recs), ("final_recommendation", rp.final)):
            if end.get(key) != val:
                errors.append(f"end.{key} differs from replay")
        counts = {"steps": rp.steps, "rejected": rp.rejected, "property_evaluations": len(rp.ev),
                  "utility_observations": len(rp.uobs)}
        if end.get("counts") != counts:
            errors.append(f"end.counts {end.get('counts')} != {counts}")
        us = [util(y) for y in ys]
        u_star = max(us)
        near = [i for i, v in enumerate(us) if u_star - v <= TOL]
        exact = [i for i, v in enumerate(us) if v == u_star]
        if not exact or not set(exact) <= set(end.get("argmax_ids") or []) <= set(near):
            errors.append("argmax_ids differ")
        # failed episodes (no recommendation) score u(S) = min_x U*  (decision 2026-12-06, item 2)
        u_min = min(us)
        u_final = max(us[i] for i in rp.final) if rp.done else u_min
        best_eval = max(us[i] for i in rp.ev) if rp.ev else None
        n_inter = 0 if rp.alt else rp.p["stages"] - 1
        inter = [max(us[i] for i in s) for s in rp.stage_recs[:n_inter]]
        inter += [None] * (n_inter - len(inter))
        scores = {"failed": not rp.done, "u_star": u_star, "u_min": u_min, "u_final": u_final,
                  "regret": u_star - u_final,
                  "search_loss": u_star - (u_min if best_eval is None else best_eval),
                  "select_loss": 0.0 if best_eval is None else best_eval - u_final,
                  "best_evaluated_utility": best_eval, "intermediate_set_utilities": inter}
        if end.get("scores") is None or not close(end["scores"], scores):
            errors.append("logged scores differ from recomputation")
        if abs(scores["search_loss"] + scores["select_loss"] - scores["regret"]) > TOL:
            errors.append("loss decomposition does not sum to regret")
    return {"ok": not errors, "errors": errors, "label": "pilot", "scenario": scenario,
            "recomputed_scores": scores}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, nargs="+")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scenario", help="require a specific scenario, including original")
    ap.add_argument("--context")
    ap.add_argument("--require-standard", action="store_true")
    a = ap.parse_args(argv)
    ok, reps = True, []
    for log in a.log:
        rep = verify(log, a.data_dir, a.context, a.require_standard, expected_scenario=a.scenario)
        ok &= rep["ok"]
        reps.append(rep)
        print(json.dumps({"log": log, **rep}, ensure_ascii=False))
    good = [r["recomputed_scores"] for r in reps if r["recomputed_scores"] is not None]
    n = len(good)
    print(json.dumps({"summary": {"label": "pilot", "logs": len(reps), "verified": sum(r["ok"] for r in reps),
                                  "failed_episodes": sum(g["failed"] for g in good),
                                  "failure_rate": sum(g["failed"] for g in good) / n if n else None,
                                  "mean_regret_all": sum(g["regret"] for g in good) / n if n else None}}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
