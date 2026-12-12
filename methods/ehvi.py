"""EHVI + HV subset (docs/human/TASKS.md §3.2). Reference baseline; ignores C and utility feedback."""
from __future__ import annotations

import numpy as np

from . import mo
from .base import MethodBase
from .gp import fit_gp


class EHVIMethod(MethodBase):
    SPEC = {
        "name": "EHVI+HV-subset",
        "a": "first 8 evaluations: shared seeded uniform initial design; afterwards MC-EHVI (N_f=32 scrambled-Sobol' draws per candidate, common random numbers across candidates, exact box-decomposition hypervolume improvement) maximised over all unevaluated designs; reference point = per-dimension max of observed standardised values + 0.1; ties at the maximum broken uniformly at random",
        "b": "stage and final recommendation: greedy hypervolume-contribution subset of 3 from the observed non-dominated set (same reference point rule); if the front has <3 points, fill from the next non-dominated layers by the same greedy rule; ties: smallest design id",
        "c": "utility observations: never requested; returned stage utilities are ignored",
        "d": "§3.1 GP: three independent GPs on one-hot input, Matern-5/2, ML-II refit every step, noise 1e-6, outputs standardised at each fit; for EHVI and the HV subset, observed values are standardised with the current observed mean/sample std (minimisation orientation)",
        "e": "never produces an illegal action; an unexpected rejection raises (algorithm_error)",
        "f": "numpy SeedSequence([seed, tag, index]) streams: initial design, scrambled-Sobol' MC points, tie-breaking; torch seed derived from (seed, step) for the GP fit",
    }

    def acquisition_values(self):
        ids, X, Y = self.evaluated_matrix()
        mean, std = Y.mean(0), Y.std(0, ddof=1)
        std = np.where(std > 0, std, 1.0)
        Z = (Y - mean) / std
        cand = self.unevaluated_positions()
        mu = np.empty((len(cand), 3)); sd = np.empty((len(cand), 3))
        for j in range(3):
            gp = fit_gp(X, Y[:, j], self.seed * 100003 + len(ids) * 10 + j)
            m, s = gp.predict(self.X[cand])
            mu[:, j], sd[:, j] = (m - mean[j]) / std[j], s / std[j]
        eps = self.mc_normals()                                   # (N_f, 3)
        samples = mu[:, None, :] + sd[:, None, :] * eps[None]     # (N, N_f, 3)
        front = Z[mo.nondominated_mask(Z)]
        return cand, mo.mc_ehvi(samples, front, mo.reference_point(Z))

    def recommend_ids(self) -> list:
        ids, _, Y = self.evaluated_matrix()
        return mo.hv_subset(mo.standardize(Y), ids, self.k)
