"""ParEGO + HV subset (docs/human/TASKS.md §3.2). Reference baseline; ignores C and utility feedback."""
from __future__ import annotations

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement

from . import mo
from .base import MethodBase, T_WEIGHTS, stream
from .gp import DTYPE, fit_gp

RHO = 0.05


def chebyshev_scalarize(Y: np.ndarray, w: np.ndarray, rho: float = RHO) -> np.ndarray:
    """Augmented Chebyshev scalarisation, returned as a value to be MAXIMISED (Knowles 2006).

    Y: observed raw values (minimised properties).  Each property is min-max normalised to f in [0,1]
    with the observed bounds (0 = best, zero range -> 1); g = max_j w_j f_j + rho * sum_j w_j f_j is
    the quantity ParEGO minimises, so the function returns -g.
    """
    Y = np.asarray(Y, float)
    lo, hi = Y.min(0), Y.max(0)
    f = (Y - lo) / np.where(hi > lo, hi - lo, 1.0)
    P = np.asarray(w, float) * f
    return -(P.max(axis=-1) + rho * P.sum(axis=-1))


class ParEGOMethod(MethodBase):
    SPEC = {
        "name": "ParEGO+HV-subset",
        "a": "first 8 evaluations: shared seeded uniform initial design; afterwards, every step draws w~Dirichlet(1,1,1), scalarises all observed (min-max normalised, 0=best) property vectors with the augmented Chebyshev function g=max_j w_j f_j+rho*sum_j w_j f_j (rho=0.05; the GP models -g, which is maximised), fits one §3.1 GP to the scalarised values and maximises analytic log-EI over all unevaluated designs (Knowles 2006); ties at the maximum broken uniformly at random",
        "b": "stage and final recommendation: same HV-subset rule as EHVI+HV-subset",
        "c": "utility observations: never requested; returned stage utilities are ignored",
        "d": "§3.1 GP (one GP on the scalarised value, standardised at each fit); the min-max normalisation inside the scalarisation uses the current observed bounds; HV subset on observed values standardised by current mean/sample std",
        "e": "never produces an illegal action; an unexpected rejection raises (algorithm_error)",
        "f": "numpy SeedSequence streams: initial design, Dirichlet weights per step, tie-breaking; torch seed derived from (seed, step) for the GP fit",
    }

    def acquisition_values(self):
        ids, X, Y = self.evaluated_matrix()
        w = stream(self.seed, T_WEIGHTS, len(ids)).dirichlet(np.ones(3))
        s = chebyshev_scalarize(Y, w)
        gp = fit_gp(X, s, self.seed * 100003 + len(ids) * 10)
        cand = self.unevaluated_positions()
        acq = LogExpectedImprovement(gp.model, best_f=float(s.max()))
        with torch.no_grad():
            vals = acq(torch.as_tensor(self.X[cand], dtype=DTYPE).unsqueeze(-2)).numpy()
        return cand, vals

    def recommend_ids(self) -> list:
        ids, _, Y = self.evaluated_matrix()
        return mo.hv_subset(mo.standardize(Y), ids, self.k)
