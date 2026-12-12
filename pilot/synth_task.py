"""Synthetic benchmark tables with learnable structure (local pilot/tests only; NOT the real data).

d, E, G are additive in the option effects of the four positions plus a small random interaction
term, rescaled to the ranges of the real properties (d in [0, 90] nm, E in [1.4, 2.7] V,
G in [-1.19, -0.29] eV) so that the hidden utility has a non-trivial optimum.
"""
import itertools
import json
import random
from pathlib import Path


def write_structured_table(dest: Path, cards=(2, 8, 8, 11), seed=0, interaction=0.15):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = ["r1_label", "r3_label", "r4_label", "r5_label"][: len(cards)]
    options = [[f"P{j}O{k}" for k in range(c)] for j, c in enumerate(cards)]
    (dest / "config.json").write_text(json.dumps(
        {"parameters": [{"name": n, "type": "categorical", "options": o} for n, o in zip(names, options)]}))
    rng = random.Random(seed)
    eff = [[[rng.gauss(0, 1) for _ in range(c)] for c in cards] for _ in range(3)]   # property x position x option
    rows, raw = [], []
    for n, combo in enumerate(itertools.product(*[range(c) for c in cards])):
        vals = []
        for p in range(3):
            v = sum(eff[p][j][k] for j, k in enumerate(combo)) + interaction * rng.gauss(0, 1) * len(cards) ** 0.5
            vals.append(v)
        raw.append((combo, vals))
    lo = [min(v[p] for _, v in raw) for p in range(3)]
    hi = [max(v[p] for _, v in raw) for p in range(3)]
    rng_to = [(0.0, 90.0), (1.4, 2.7), (-1.19, -0.29)]
    for combo, v in raw:
        scaled = [rng_to[p][0] + (v[p] - lo[p]) / (hi[p] - lo[p]) * (rng_to[p][1] - rng_to[p][0]) for p in range(3)]
        rows.append([options[j][k] for j, k in enumerate(combo)] + [repr(round(x, 8)) for x in scaled])
    (dest / "data.csv").write_text("\n".join(",".join(r) for r in rows) + "\n")
    return dest


def main(argv=None):
    """Generate a synthetic-only complete table for a public smoke run."""
    import argparse
    parser = argparse.ArgumentParser(description="Generate a synthetic Redoxmers-like task (not real measurements).")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    write_structured_table(args.out, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
