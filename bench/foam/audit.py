"""Report aggregate pool and utility geometry without running an optimizer."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..landscapes import geometry, metrics
from .task import SCENARIOS, digest, load_task


def summarize_front(values, geom):
    stats = metrics(values, *geom, percent=10)
    depths = geom[1]
    winners = np.asarray(values) == max(values)
    return {
        "front_size": int((depths == 1).sum()),
        "best_depth": int(depths[winners].min()),
        "front_gap": round(stats["front_gap"], 8),
        "top_count": stats["count"],
        "top_on_front": stats["on_front"],
        "top_median_depth": stats["median_depth"],
    }


def audit(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"checksum mismatch for {name}")
    pools = {}
    scenarios = {}
    for name, (pool, weight, gated) in SCENARIOS.items():
        task = load_task(directory, name)
        if pool not in pools:
            pools[pool] = {
                "designs": task.n_designs,
                "non_extinctions": sum(r["speed"] == 0 for r in task.rows),
                "multiple_eligible_trials": sum(r["eligible_trials"] > 1 for r in task.rows),
                "both_targets_met": sum(r["speed"] >= 1 and r["expansion"] >= 7
                                        for r in task.rows),
            }
        # geometry() expects every coordinate in minimization orientation.
        y = np.array([task.f(i) for i in range(task.n_designs)])
        y[:, :2] *= -1
        scenarios[name] = {
            "pool": pool, "weight": weight, "gated": gated,
            "maximum": round(task.u_star(), 8),
            "maximizers": task.values.count(task.u_star()),
            "performance": summarize_front(task.values, geometry(y[:, :2])),
        }
        if pool == "recipes":
            scenarios[name]["performance_and_cost"] = summarize_front(task.values, geometry(y))
    keys = ("version", "source", "source_sha256", "formulations", "fire_rows",
            "auxiliary_profiles", "coverage_by_flow", "exclusions", "sha256")
    return {**{k: manifest[k] for k in keys}, "pools": pools,
            "top_percent_including_ties": 10, "scenarios": scenarios}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("prepared/nrl-v1"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.data_dir), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            print(report, file=handle)
    else:
        print(report)
