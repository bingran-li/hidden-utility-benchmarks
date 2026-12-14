"""Full-library Redoxmers diagnostics. No design IDs or row-level data are exported."""
import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from .instance import load_instance
from .scenarios import SCENARIOS, VERSION


def geometry(outcomes):
    """Exact minimization layers, scaled coordinates and nearest-front distances."""
    y = np.asarray(outcomes, dtype=float)
    span = np.ptp(y, axis=0)
    if np.any(span == 0):
        raise ValueError("all three response ranges must be positive")
    z = (y - y.min(axis=0)) / span
    depth = np.zeros(len(y), dtype=int)
    # A point enters the layer after its deepest strict dominator. Equal rows tie.
    for i in np.lexsort(y.T[::-1]):
        better = (y <= y[i]).all(axis=1) & (y < y[i]).any(axis=1)
        depth[i] = 1 + depth[better].max(initial=0)
    front = z[depth == 1]
    distance = np.array([np.linalg.norm(front - row, axis=1).min() for row in z])
    return z, depth, distance


def metrics(u, z, depth, distance, percent=1):
    """Top fraction by utility, including all rows tied at the cutoff."""
    u = np.asarray(u, dtype=float)
    if not 0 < percent <= 100:
        raise ValueError("percent must be in (0, 100]")
    if not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError("utilities must be finite and in [0, 1]")
    k = ceil(len(u) * percent / 100)
    cutoff = np.partition(u, -k)[-k]
    top = u >= cutoff
    front = depth == 1
    return {
        "maximum": float(u.max()),
        "front_gap": float(u.max() - u[front].max()),
        "within_0.05": int((u >= u.max() - .05).sum()),
        "cutoff": float(cutoff),
        "count": int(top.sum()),
        "on_front": int(front[top].sum()),
        "front_enrichment": float(front[top].mean() / front.mean()),
        "median_depth": float(np.median(depth[top])),
        "depth_counts": np.bincount(depth[top], minlength=depth.max() + 1)[1:].tolist(),
        "median_distance": float(np.median(distance[top])),
        "rms_radius": float(np.sqrt(z[top].var(axis=0).sum())),
    }


def analyze(inst, percent=1):
    z, depth, distance = geometry(inst.outcomes)
    results = {}
    for name in SCENARIOS:
        task = inst.with_scenario(name)
        values = [task.u(i) for i in range(task.n_designs)]
        results[name] = metrics(values, z, depth, distance, percent)
    return {
        "version": VERSION,
        "canonical_table": inst.manifest["canonical"],
        "data_sha256": inst.manifest["data_sha256"],
        "config_sha256": inst.manifest["config_sha256"],
        "designs": len(z),
        "layer_counts": np.bincount(depth)[1:].tolist(),
        "top_percent_including_ties": percent,
        "scenarios": results,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--top-percent", type=float, default=1.0)
    p.add_argument("--out", type=Path, help="new aggregate JSON file (default stdout)")
    args = p.parse_args(argv)
    report = analyze(load_instance(args.data_dir), args.top_percent)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            print(output, file=handle)
    else:
        print(output)


if __name__ == "__main__":
    main()
