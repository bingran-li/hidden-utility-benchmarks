"""EI-UU (docs/human/TASKS.md §3.3, main comparison; does not read C). PILOT."""
from __future__ import annotations

import itertools
import time

import numpy as np

from . import preference as pref
from .base import (MethodBase, N_INIT, T_POOL, T_RESAMPLE, argmax_random_ties, stream)
from .gp import fit_gp


class EIUUMethod(MethodBase):
    SPEC = {
        "name": "EI-UU",
        "a": "first 8 evaluations: shared seeded uniform initial design; afterwards EI-UU (Astudillo & Frazier 2020) maximised over all unevaluated designs: alpha(x)=mean over N_w=8 posterior weight draws x N_f=32 scrambled-Sobol' property draws of (U~_w(z)-max_i U~_w(z_i))_+; the 8 weight draws come from systematic resampling of the weighted pool; ties at the maximum broken uniformly at random. Alternating: after the initial design, every step compares the max EI-UU with the max KG_U of one utility observation and takes the larger (§3.3 (c)); Multi-stage: evaluations only",
        "b": "same rule at every stage: greedy maximisation of E_q[max_{x in S} U~(z_x)], expectation over the whole weighted pool; first pick = single-design expectation (no clipping at 0); ties: smallest design id. Candidate set: Multi-stage intermediate stages (S1, S2) only evaluated designs whose utility has not been observed (if fewer than 3 such designs exist, the shortfall is filled by the same greedy rule from the rest and recorded in diagnostics['recommendations']); the terminal S3 and Alternating recommendations are unrestricted",
        "c": "Alternating: knowledge-gradient rule of §3.3 (value of an evaluation = max EI-UU; value of a utility observation = KG_U(i) maximised over evaluated, not-yet-observed designs; larger wins; (i) with no utility observation yet, KG_U is computed for observing two designs in a row and, if chosen, both are observed consecutively; (ii) forced utility observation when remaining evaluations <= remaining utility observations; a pair is only attempted when >=2 observations remain). Multi-stage: posterior updated at stage ends from the returned utilities. Utility feedback switched off: no update (q0 prior throughout). KNOWN PROPERTY (kept by decision, not tuned): in Alternating the KG of a utility observation usually beats the max EI-UU right after the 8 initial evaluations (9 of 10 pilot seeds), so the utility observations tend to be spent early, on initial/early designs",
        "d": "z_j=(y_j-m_j)/s_j with m_j, s_j the mean and sample std (ddof=1) of the first 8 observations, fixed afterwards; GP as §3.1 on raw y (standardised internally at each fit), predictive moments converted to z with the fixed m, s",
        "e": "never produces an illegal action (actions are built from tracked state); an unexpected rejection raises (algorithm_error)",
        "f": "numpy SeedSequence([seed, tag, index]) streams: initial design, Dirichlet prior pool (65,536 draws, first 4,096 used unless ESS<100), systematic-resampling offsets, scrambled-Sobol' MC points, tie-breaking; torch seed derived from (seed, step) for the GP fit",
    }

    def on_start(self, public):
        self.U_budget = int(self.rules.get("utility_budget", 0)) if self.protocol == "alternating" else 0
        self.W_all = stream(self.seed, T_POOL).dirichlet(np.ones(3), size=pref.N_POOL_LARGE)
        self._z_stats = None
        self._post = None
        self._post_key = None
        self.diagnostics = {"posterior": [], "decisions": [], "recommendations": [], "gp_hyper_last": None,
                            "gp_fit_warnings": 0, "seconds": {"gp": 0.0, "acq": 0.0, "kg": 0.0, "post": 0.0}}

    # ---- standardisation (fixed after the initial design) -------------------------------------------
    def _z_fixed(self):
        if self._z_stats is None:
            Y0 = np.array([self.y[i] for i in self.evaluated[:N_INIT]])
            s = Y0.std(axis=0, ddof=1)
            self._z_stats = (Y0.mean(axis=0), np.where(s > 0, s, 1.0))
        return self._z_stats

    def z_of(self, y):
        m, s = self._z_fixed()
        return (np.asarray(y, float) - m) / s

    def _posterior(self):
        key = tuple(sorted(self.util.items()))
        if self._post_key != key:
            t = time.perf_counter()
            z_of = {i: self.z_of(self.y[i]) for i in self.util}
            D = pref.preference_pairs(z_of, self.util)
            self._post = pref.posterior(self.W_all, D)
            self._post_key = key
            self.diagnostics["seconds"]["post"] += time.perf_counter() - t
            self.diagnostics["posterior"].append(
                {"n_util": len(self.util), "n_pairs": int(len(D)), "lam": self._post["lam"],
                 "ess": self._post["ess"], "n_pool": self._post["n_pool"], "enlarged": self._post["enlarged"]})
        return self._post

    def _Zeval(self):
        ids = list(self.evaluated)
        return ids, np.array([self.z_of(self.y[i]) for i in ids])

    # ---- (a) property evaluation ---------------------------------------------------------------------
    def _ei_uu_values(self):
        post = self._posterior()
        ids, X, Y = self.evaluated_matrix()
        m, s = self._z_fixed()
        cand = self.unevaluated_positions()
        t = time.perf_counter()
        mu = np.empty((len(cand), 3)); sd = np.empty((len(cand), 3))
        for j in range(3):
            gp = fit_gp(X, Y[:, j], self.seed * 100003 + len(ids) * 10 + j)
            mj, sj = gp.predict(self.X[cand])
            mu[:, j], sd[:, j] = (mj - m[j]) / s[j], sj / s[j]
            self.diagnostics["gp_hyper_last"] = gp.hyper
            self.diagnostics["gp_fit_warnings"] += gp.n_warnings
        self.diagnostics["seconds"]["gp"] += time.perf_counter() - t
        t = time.perf_counter()
        self._calls["res"] += 1
        u0 = float(stream(self.seed, T_RESAMPLE, self._calls["res"]).random())
        Wsamp = pref.resample(post["W"], post["pi"], pref.N_W, u0)
        Zeval = np.array([self.z_of(self.y[i]) for i in ids])
        vals = pref.ei_uu(mu, sd, self.mc_normals(), Wsamp, pref.best_per_w(Wsamp, Zeval))
        self.diagnostics["seconds"]["acq"] += time.perf_counter() - t
        return cand, vals

    def acquisition_values(self):
        return self._ei_uu_values()

    # ---- (b) recommendation -----------------------------------------------------------------------------
    def recommend_ids(self) -> list:
        post = self._posterior()
        ids, Zeval = self._Zeval()
        intermediate = self.protocol == "multistage" and int(self.state.get("stage", 1)) < int(self.rules["stages"])
        free = {i for i in ids if i not in self.util}
        rec = pref.greedy_shortlist(post["pi"], post["W"], Zeval, ids, self.k, allowed=free if intermediate else None)
        self.diagnostics["recommendations"].append(
            {"designs": rec, "intermediate": intermediate, "already_observed": sum(i in self.util for i in rec),
             "n_util": len(self.util), "shortfall": bool(intermediate and len(free) < self.k)})
        return rec

    # ---- (c) utility observations (Alternating) -----------------------------------------------------------
    def _kg_candidates(self):
        """(value, queue-of-designs) of the best utility observation; None if none is possible."""
        post = self._posterior()
        ids, Zeval = self._Zeval()
        zmap = dict(zip(ids, Zeval))
        free = [i for i in ids if i not in self.util]
        t = time.perf_counter()
        best = None
        if len(self.util) == 0:
            if self.utility_remaining() < 2 or len(free) < 2:
                return None
            for a, b in itertools.combinations(sorted(free), 2):
                v = pref.kg_comparisons(post["pi"], post["W"], post["lam"], zmap[a], zmap[b][None], Zeval)
                if best is None or v > best[0]:
                    best = (v, [a, b])
        else:
            refs = np.array([zmap[i] for i in sorted(self.util)])
            for a in sorted(free):
                v = pref.kg_comparisons(post["pi"], post["W"], post["lam"], zmap[a], refs, Zeval)
                if best is None or v > best[0]:
                    best = (v, [a])
        self.diagnostics["seconds"]["kg"] += time.perf_counter() - t
        return best

    def utility_remaining(self) -> int:
        return int(self.state.get("utility_remaining", self.U_budget))

    def _act_alternating(self) -> dict:
        n_eval = len(self.evaluated)
        p_rem, u_rem = self.evaluations_remaining(), self.utility_remaining()
        can_eval = p_rem > 0 and n_eval < len(self.ids)
        if n_eval < N_INIT:
            return self._evaluate_action()
        if u_rem <= 0:
            return self._evaluate_action() if can_eval else self._recommend_action()
        kg = self._kg_candidates()
        if kg is None:                                          # no feasible utility observation
            return self._evaluate_action() if can_eval else self._recommend_action()
        if not can_eval or p_rem <= u_rem:                      # (ii) forced utility observation
            choice, reason, ei_max = "utility", "forced", None
        else:
            cand, vals = self._ei_uu_values()
            ei_max = float(vals.max())
            if kg[0] > ei_max:
                choice, reason = "utility", "kg"
            else:
                choice, reason = "evaluate", "ei"
                pick = self.ids[int(cand[argmax_random_ties(vals, self.tie_rng())])]
        self.diagnostics["decisions"].append(
            {"n_eval": n_eval, "n_util": len(self.util), "choice": choice, "reason": reason,
             "kg": float(kg[0]), "ei_max": ei_max})
        if choice == "evaluate":
            return {"type": "evaluate", "design": int(pick)}
        self._queue = [{"type": "utility", "design": int(i)} for i in kg[1][1:]]
        return {"type": "utility", "design": int(kg[1][0])}
