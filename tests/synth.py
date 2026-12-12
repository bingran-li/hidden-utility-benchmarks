"""Synthetic tables for local tests only (the real data.csv lives only on AFS)."""
import itertools
import json
import random
from pathlib import Path

CONTEXT_V3 = Path(__file__).with_name("synthetic_context.txt")


def write_table(dest: Path, cards=(2, 8, 8, 11), seed=12345, header=True, rows_override=None):
    """Complete factorial table, outcome values all distinct (usable as sentinels)."""
    dest.mkdir(parents=True, exist_ok=True)
    names = ["r1_label", "r3_label", "r4_label", "r5_label"][: len(cards)]
    options = [[f"P{j}O{k}" for k in range(c)] for j, c in enumerate(cards)]
    (dest / "config.json").write_text(json.dumps(
        {"parameters": [{"name": n, "type": "categorical", "options": o} for n, o in zip(names, options)]}))
    rng = random.Random(seed)
    rows = []
    for n, combo in enumerate(itertools.product(*options)):
        d = round(rng.uniform(0.0, 90.0), 6) + n * 1e-9
        e = round(rng.uniform(1.4, 2.7), 6) + n * 1e-10
        g = round(rng.uniform(-1.2, -0.3), 6) - n * 1e-10
        rows.append(list(combo) + [repr(d), repr(e), repr(g)])
    if rows_override:
        rows_override(rows)
    lines = ([",".join(names + ["abs_lam_diff", "ered", "gsol"])] if header else []) + [",".join(r) for r in rows]
    (dest / "data.csv").write_text("\n".join(lines) + "\n")
    return dest
