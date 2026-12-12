"""Redoxmers (Olympus revision 440b6b58), evaluated pilot utility.
Supply data.csv on approved storage; last three columns are d, E and G.
See docs/human/TASKS.md for scientific assumptions and canonical hash.
"""
import csv

import numpy as np

NAME = "Redoxmers (Olympus 440b6b58)"
ATTRS = ["d", "E", "G"]
LABELS = ["Absorption deviation d (nm)", "Reduction potential E (V)", "Solvation energy G (eV)"]
DIRECTIONS = ["min", "min", "min"]
PANEL_A = (1, 2)
SLICE = {0: 0.0}                  # any d <= 25 nm gives D_d = 1
SLICE_NOTE = "d ≤ 25 nm"
LEVELS = [0.3, 0.5, 0.7, 0.9]

G_MIN, G_MAX = -1.18847838, -0.29354148


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    try:
        [float(v) for v in rows[0][-3:]]
    except ValueError:
        rows = rows[1:]
    return np.array([[float(v) for v in r[-3:]] for r in rows])


def utility(Y):
    d, E, G = Y[:, 0], Y[:, 1], Y[:, 2]
    Dd = np.exp(-0.5 * (np.maximum(d - 25.0, 0.0) / 25.0) ** 2)
    De = 0.5 * (1.0 - np.tanh((E - 2.04) / 0.10 / 2.0))       # = 1/(1+exp((E-2.04)/0.10)), overflow-safe
    Dg = np.clip((G_MAX - G) / (G_MAX - G_MIN), 0.0, 1.0)
    return (Dd * De * Dg) ** (1.0 / 3.0)
