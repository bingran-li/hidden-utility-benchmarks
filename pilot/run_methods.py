"""Evaluator-side pilot driver for the v2 methods.  Imports BOTH the benchmark and the methods;
neither imports the other.  Labels every result `pilot`.

    python -m pilot.run_methods --data-dir DATA --context CONTEXT.txt --methods random,ehvi \
        --protocols alternating,multistage --seeds 0-2 --out OUT [--no-context] [--no-utility-feedback]

The Oracle receives U* here, through its explicit `privileged_utility` argument (G of extrapolated
posterior draws is clamped to the library range, because U* is only defined there).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from bench.instance import load_instance
from bench.protocol import STANDARD_CONFIGS, Switches
from bench.runner import run_episode, summarize
from methods.registry import METHODS


def privileged_utility(inst):
    g_lo, g_hi = inst.utility.g_min, inst.utility.g_max

    def U(y):
        d, e, g = y
        return inst.utility((d, e, min(max(g, g_lo), g_hi)))
    return U


def make_method(name, seed, inst):
    cls = METHODS[name]
    return cls(seed, privileged_utility=privileged_utility(inst)) if cls.PRIVILEGED else cls(seed)


def run_one(inst, name, protocol, seed, switches, log_path=None):
    algo = make_method(name, seed, inst)
    t0 = time.perf_counter()
    end = run_episode(inst, STANDARD_CONFIGS[protocol], algo, switches, log_path,
                      {"seed": seed, "method": name, "spec": algo.SPEC, "privileged": bool(algo.PRIVILEGED),
                       "pilot": True})
    return end, time.perf_counter() - t0, algo


def parse_seeds(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="PILOT: run v2 methods")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--context", default=None)
    p.add_argument("--require-canonical", action="store_true")
    p.add_argument("--methods", default="random,ehvi,parego,eiuu,oracle")
    p.add_argument("--protocols", default="alternating,multistage")
    p.add_argument("--seeds", default="0-2")
    p.add_argument("--no-context", action="store_true")
    p.add_argument("--no-utility-feedback", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    inst = load_instance(a.data_dir, a.context, None, None, a.require_canonical)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    switches = Switches(context=not a.no_context, utility_feedback=not a.no_utility_feedback)
    rows = []
    for name in a.methods.split(","):
        for protocol in a.protocols.split(","):
            for s in parse_seeds(a.seeds):
                end, secs, _ = run_one(inst, name, protocol, s, switches, out / f"{name}-{protocol}-s{s}.jsonl")
                row = {"label": "pilot", "method": name, "protocol": protocol, "seed": s, "status": end["status"],
                       "regret": end["scores"]["regret"], "rejected": end["counts"]["rejected"],
                       "evals": end["counts"]["property_evaluations"], "utils": end["counts"]["utility_observations"],
                       "seconds": round(secs, 2)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
