"""Episode runner and JSONL logger (docs/human/TASKS.md §5).

The runner drives the algorithm: algorithm.start(public) once, then
algorithm.act(feedback) -> action until the session is done.  Every message
crossing the boundary is a fresh JSON round-trip copy, so the algorithm can
never hold a reference to benchmark objects.  The benchmark never imports
algorithm code; algorithms are loaded by name (module:Class) only in the CLI.

Results produced by this code are PILOT results.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

from .instance import Instance, load_instance, score_episode
from .scenarios import ORIGINAL, SCENARIOS
from .protocol import (ALTERNATING, MULTISTAGE, STANDARD_CONFIGS, Switches, config_to_json,
                       is_standard, make_session, public_info)

LOG_SCHEMA = "redoxmers-v2-log/1"
LABEL = "pilot"
DEFAULT_MAX_REJECTED = 200   # harness safety cap; NOT part of the §7.4 protocol (see docs/human/TASKS.md)

_BENCH_DIR = Path(__file__).resolve().parent


def code_digests() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(_BENCH_DIR.glob("*.py"))}


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _copy(value):
    """Plain-JSON deep copy; raises on non-JSON or NaN/inf."""
    return json.loads(json.dumps(value, allow_nan=False))


class _Log:
    def __init__(self, path):
        self.path = Path(path) if path is not None else None
        self.records = []
        self._fh = None
        if self.path is not None:
            self._fh = self.path.open("x", encoding="utf-8")   # never overwrite

    def write(self, record: dict):
        line = canonical_json(record)
        self.records.append(json.loads(line))
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self):
        if self._fh:
            os.fsync(self._fh.fileno())
            self._fh.close()


def run_episode(inst: Instance, cfg, algorithm, switches: Switches = Switches(), log_path=None,
                algorithm_meta: dict | None = None, max_rejected: int = DEFAULT_MAX_REJECTED) -> dict:
    """Run one episode; return the end record (scores are evaluator-side, never sent to the algorithm)."""
    session = make_session(inst, cfg, switches)
    public = public_info(inst, cfg, switches)
    public_json = canonical_json(public)
    log = _Log(log_path)
    started = time.perf_counter()
    try:
        log.write({
            "kind": "header", "schema": LOG_SCHEMA, "label": LABEL,
            "instance": inst.manifest,
            "protocol": config_to_json(cfg), "protocol_standard": is_standard(cfg),
            "switches": {"context": switches.context, "utility_feedback": switches.utility_feedback},
            "algorithm": {"class": type(algorithm).__module__ + "." + type(algorithm).__qualname__,
                          "meta": _copy(algorithm_meta or {})},
            "harness": {"max_rejected": max_rejected},
            "code_sha256": code_digests(),
            "public_info_sha256": hashlib.sha256(public_json.encode("utf-8")).hexdigest(),
            "public_info": json.loads(public_json),
        })
        status, reason = "completed", None
        try:
            algorithm.start(json.loads(public_json))
            feedback = None
            while not session.done:
                raw = algorithm.act(_copy(feedback) if feedback is not None else None)
                t = time.perf_counter() - started
                try:
                    action = _copy(raw)
                    logged_action = action
                except (TypeError, ValueError):
                    action = None   # treated as malformed by the session
                    logged_action = {"__unserializable__": repr(raw)[:500]}
                response = session.step(action)
                feedback = _copy(response)
                log.write({"kind": "step", "i": session.n_steps, "action": logged_action,
                           "response": feedback, "t": round(t, 6)})
                if session.n_rejected >= max_rejected and not session.done:
                    status, reason = "aborted", f"harness cap: {max_rejected} rejected actions"
                    break
        except Exception:  # algorithm crashed; benchmark state is still consistent
            status, reason = "algorithm_error", traceback.format_exc(limit=5)[-2000:]
        record = session.record()
        n_inter = cfg.stages - 1 if cfg.name == MULTISTAGE else 0
        scores = score_episode(inst, record["evaluated"], record["final_recommendation"],
                               record["stage_recommendations"], n_inter)
        end = {"kind": "end", "label": LABEL, "status": status, "reason": reason, **record,
               "counts": {"steps": session.n_steps, "rejected": session.n_rejected,
                          "property_evaluations": len(record["evaluated"]),
                          "utility_observations": len(record["utility_observed"])},
               "scores": scores, "argmax_ids": inst.argmax_ids(),
               "wall_seconds": round(time.perf_counter() - started, 6)}
        log.write(end)
        return end
    finally:
        log.close()


def summarize(ends) -> dict:
    """Failures are kept (not excluded) and scored per score_episode; failure rate reported separately."""
    ends = list(ends)
    n = len(ends)
    failed = [e for e in ends if e["scores"]["failed"]]
    return {"label": LABEL, "episodes": n, "failed": len(failed),
            "failure_rate": len(failed) / n if n else None,
            "failed_by_status": {s: sum(e["status"] == s for e in failed) for s in ("aborted", "algorithm_error")},
            "mean_regret_all": sum(e["scores"]["regret"] for e in ends) / n if n else None}


def load_algorithm(spec: str, seed: int):
    module_name, _, cls_name = spec.partition(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    return cls(seed=seed)


def main(argv=None):
    p = argparse.ArgumentParser(description="Run redoxmers v2 episodes (PILOT).")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--scenario", choices=SCENARIOS, default=ORIGINAL)
    p.add_argument("--context", default=None)
    p.add_argument("--descriptors", default=None)
    p.add_argument("--smiles", default=None)
    p.add_argument("--require-canonical", action="store_true")
    p.add_argument("--protocol", choices=[ALTERNATING, MULTISTAGE], required=True)
    p.add_argument("--algorithm", required=True, help="module:Class, constructed as Class(seed=s)")
    p.add_argument("--seeds", default="0", help="e.g. 0-2 or 0,3,5")
    p.add_argument("--no-context", action="store_true")
    p.add_argument("--no-utility-feedback", action="store_true")
    p.add_argument("--out", required=True, help="new directory (must not exist)")
    a = p.parse_args(argv)
    seeds = []
    for part in a.seeds.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    inst = load_instance(a.data_dir, a.context, a.descriptors, a.smiles, a.require_canonical,
                         scenario=a.scenario)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    switches = Switches(context=not a.no_context, utility_feedback=not a.no_utility_feedback)
    cfg = STANDARD_CONFIGS[a.protocol]
    ends = []
    for s in seeds:
        algo = load_algorithm(a.algorithm, s)
        end = run_episode(inst, cfg, algo, switches, out / f"episode-s{s}.jsonl",
                          {"seed": s, "spec": a.algorithm})
        ends.append(end)
        print(json.dumps({"label": LABEL, "scenario": a.scenario, "seed": s, "status": end["status"],
                          "regret": end["scores"]["regret"]}))
    print(json.dumps({"summary": summarize(ends)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
