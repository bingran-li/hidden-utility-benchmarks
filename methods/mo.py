"""Multi-objective helpers for the reference baselines (docs/human/TASKS.md §3.2).

All points here are in the *minimisation* orientation on standardised values
z = (y - mean_obs) / std_obs (mean/std over all observed designs at the time of the call; sample std).
Reference point: per-dimension max of observed z plus 0.1.
BoTorch works in maximisation orientation, so points are negated at the call boundary.
"""
from __future__ import annotations

import numpy as np
import torch
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

REF_MARGIN = 0.1
DTYPE = torch.double


def standardize(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, float)
    s = Y.std(axis=0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    return (Y - Y.mean(axis=0)) / s


def reference_point(Z: np.ndarray) -> np.ndarray:
    return np.asarray(Z, float).max(axis=0) + REF_MARGIN


def nondominated_mask(Z: np.ndarray) -> np.ndarray:
    """Minimisation Pareto mask; equal points do not dominate each other."""
    return is_non_dominated(-torch.as_tensor(Z, dtype=DTYPE)).numpy()


def nondominated_layers(Z: np.ndarray) -> list:
    """Successive non-dominated layers (arrays of row indices), best layer first."""
    remaining = np.arange(len(Z))
    layers = []
    while len(remaining):
        mask = nondominated_mask(Z[remaining])
        layers.append(remaining[mask])
        remaining = remaining[~mask]
    return layers


def hypervolume(Zset: np.ndarray, ref: np.ndarray) -> float:
    """Exact hypervolume dominated by the rows of Zset (minimisation) w.r.t. ref."""
    Zset = np.asarray(Zset, float)
    if len(Zset) == 0:
        return 0.0
    Y = -torch.as_tensor(Zset, dtype=DTYPE)
    Y = Y[is_non_dominated(Y)]
    return float(Hypervolume(ref_point=-torch.as_tensor(ref, dtype=DTYPE)).compute(Y))


def hv_subset(Z: np.ndarray, ids: list, k: int) -> list:
    """docs/human/TASKS.md §3.2 recommendation: greedy hypervolume-contribution subset of size k.

    Starts in the non-dominated front; when it has fewer than k points the remaining slots come
    from the next non-dominated layers (same greedy rule, contribution measured against the points
    already chosen).  Ties: smallest design id.  Returns design ids.
    """
    Z = np.asarray(Z, float)
    ref = reference_point(Z)
    chosen: list = []                     # row indices
    for layer in nondominated_layers(Z):
        cand = sorted(layer.tolist(), key=lambda r: ids[r])
        while cand and len(chosen) < k:
            vals = [hypervolume(Z[chosen + [r]], ref) for r in cand]
            best = int(np.argmax(vals))   # first maximiser = smallest id
            chosen.append(cand.pop(best))
        if len(chosen) >= k:
            break
    return [int(ids[r]) for r in chosen]


def mc_ehvi(samples: np.ndarray, front: np.ndarray, ref: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Monte-Carlo EHVI.  samples: (N, K, m) posterior draws (minimisation, standardised);
    front: observed points (minimisation).  Returns the mean hypervolume improvement per candidate."""
    ref_max = -torch.as_tensor(ref, dtype=DTYPE)
    part = FastNondominatedPartitioning(ref_point=ref_max, Y=-torch.as_tensor(front, dtype=DTYPE))
    lb, ub = part.hypercell_bounds[0], part.hypercell_bounds[1]          # (C, m) each
    S = -torch.as_tensor(samples, dtype=DTYPE)                           # maximisation orientation
    out = []
    for lo in range(0, S.shape[0], chunk):
        s = S[lo:lo + chunk].unsqueeze(-2)                               # (n, K, 1, m)
        overlap = (torch.minimum(s, ub) - lb).clamp_min(0.0).prod(dim=-1)  # (n, K, C)
        out.append(overlap.sum(dim=-1).mean(dim=-1))
    return torch.cat(out).numpy()
