"""Oracle-composite-EI (docs/human/TASKS.md §3.4). PRIVILEGED DIAGNOSTIC, not a competitor, not a performance bound.

The only way this module obtains U* is the constructor argument `privileged_utility`, a callable
y=(d, E, G) -> float supplied by the *evaluator side* (see pilot/run_methods.py).  Nothing else in
`methods/` accepts or reads U*; there is no default, so constructing an Oracle without it fails.
Unevaluated properties remain hidden: the Oracle sees the same public information and the same
property observations as every other method.
"""
from __future__ import annotations

import numpy as np

from .base import MethodBase
from .gp import fit_gp


class OracleMethod(MethodBase):
    PRIVILEGED = True
    SPEC = {
        "name": "Oracle-composite-EI (PRIVILEGED)",
        "a": "first 8 evaluations: shared seeded uniform initial design; afterwards MC-EI with the true U*: alpha(x)=mean over N_f=32 scrambled-Sobol' draws of the §3.1 GP posterior of (U*(y)-max_i U*(y_i))_+, maximised over all unevaluated designs; ties broken uniformly at random",
        "b": "stage and final recommendation: the 3 evaluated designs with the largest U* (ties: smallest design id)",
        "c": "utility observations: never requested (U* is known)",
        "d": "§3.1 GP on raw y (standardised internally at each fit); U* applied to raw posterior draws",
        "e": "never produces an illegal action; an unexpected rejection raises (algorithm_error)",
        "f": "numpy SeedSequence streams: initial design, scrambled-Sobol' MC points, tie-breaking; torch seed derived from (seed, step) for the GP fit",
    }

    def __init__(self, seed: int, *, privileged_utility):
        super().__init__(seed)
        if not callable(privileged_utility):
            raise TypeError("privileged_utility must be a callable y=(d,E,G) -> U*")
        self._U = privileged_utility

    def acquisition_values(self):
        ids, X, Y = self.evaluated_matrix()
        best = max(self._U(tuple(y)) for y in Y)
        cand = self.unevaluated_positions()
        mu = np.empty((len(cand), 3)); sd = np.empty((len(cand), 3))
        for j in range(3):
            mu[:, j], sd[:, j] = fit_gp(X, Y[:, j], self.seed * 100003 + len(ids) * 10 + j).predict(self.X[cand])
        samples = mu[:, None, :] + sd[:, None, :] * self.mc_normals()[None]         # (N, N_f, 3)
        flat = samples.reshape(-1, 3)
        u = np.fromiter((self._U(tuple(v)) for v in flat), dtype=float, count=len(flat)).reshape(samples.shape[:2])
        return cand, np.maximum(u - best, 0.0).mean(axis=1)

    def recommend_ids(self) -> list:
        ids = sorted(self.evaluated)
        order = sorted(ids, key=lambda i: (-self._U(tuple(self.y[i])), i))
        return order[:self.k]
