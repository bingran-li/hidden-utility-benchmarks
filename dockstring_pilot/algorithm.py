"""Independent probe9 methods; no evaluator, calibration, scores, or data imports.

Interface: ``PilotEIUU(seed)``, ``PilotParEGO(seed)``, ``PilotRandom(seed)`` expose
MethodBase's ``start(public)`` / ``act(feedback)``.  Public properties must be nine
already-oriented *minimise* costs.  The compact public representation is a numeric
``feature_matrix`` ndarray (n, d), plus aligned integer ``design_ids``, ``properties``
and ``rules``.  Features must contain molecular structure ONLY, never scores or
utility/calibration information.  The caller supplies the plan's normalised Morgan
features; these methods neither construct features nor change their scaling.

The feature matrix is retained without a dtype conversion/copy (including memmaps).
The original list-of-designs interface is also accepted.  Only requested property
observations enter GP fits, standardisation, preference learning and recommendations.
GP fitting is the unmodified methods.gp reference; exact diagonal predictions use
its fitted Matern5/2 parameters and training Cholesky, sharing train-to-candidate
distances across outputs. Predictions/acquisition are bounded-size chunks, never a
full-library joint posterior. Chunk boundaries do not change the shared Sobol draws
or posterior weight draws.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import torch
from botorch.acquisition.analytic import _log_ei_helper
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist

from methods import mo, preference as pref
from methods.base import N_F, T_INIT, T_MC, T_POOL, T_RESAMPLE, T_WEIGHTS, sobol_normals, stream
from methods.ei_uu import EIUUMethod
from methods.gp import DTYPE, fit_gp
from methods.parego import ParEGOMethod, chebyshev_scalarize
from methods.random_search import RandomMethod

__all__ = ["PilotEIUU", "PilotParEGO", "PilotRandom"]
N_OBJECTIVES = 9
PREDICTION_CHUNK = 1024


class _CompactStart:
    """Override only representation setup; reuse MethodBase feedback/protocol logic."""

    def start(self, public: dict) -> None:
        if self._started:
            raise RuntimeError("start() may be called once")
        props = public["properties"]
        if len(props) != N_OBJECTIVES or len({p["name"] for p in props}) != N_OBJECTIVES:
            raise ValueError("pilot requires nine distinct properties")
        if any(p["direction"] != "minimize" for p in props):
            raise ValueError("evaluator must orient all nine properties to minimize")
        k = int(public["rules"]["recommend_size"])
        if not 1 <= k <= 3:
            raise ValueError("pilot recommendation size must be between 1 and 3")
        compact = "feature_matrix" in public or "design_ids" in public
        if not compact:
            return super().start(public)

        X = public["feature_matrix"]
        if not isinstance(X, np.ndarray) or X.ndim != 2 or not X.shape[1]:
            raise ValueError("feature_matrix must be a nonempty numeric (n, d) ndarray")
        if X.dtype.kind not in "bifu":
            raise ValueError("feature_matrix must be real numeric structural features")
        ids = public["design_ids"]
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in ids):
            raise ValueError("design_ids must be integers")
        ids = [int(i) for i in ids]
        if len(ids) != len(X) or len(ids) < 8 or len(set(ids)) != len(ids):
            raise ValueError("need at least eight unique design_ids aligned with feature_matrix")
        for lo in range(0, len(X), PREDICTION_CHUNK):
            if not np.isfinite(X[lo:lo + PREDICTION_CHUNK]).all():
                raise ValueError("structural features must be finite")
        rules = public["rules"]
        if rules["protocol"] not in ("alternating", "multistage"):
            raise ValueError(f"unsupported protocol {rules['protocol']!r}")

        self._started = True
        self.protocol, self.rules, self.k = rules["protocol"], rules, k
        self.prop_names = [p["name"] for p in props]
        self.ids, self.X = ids, X
        self.pos = {i: p for p, i in enumerate(ids)}
        self.init_order = stream(self.seed, T_INIT).permutation(len(ids))
        self.evaluated, self.y, self.util, self.state, self._queue = [], {}, {}, {}, []
        self._calls = {"mc": 0, "tie": 0, "res": 0}
        self.on_start(public)


def preference_pairs(z_of: dict, util: dict, m: int = N_OBJECTIVES) -> np.ndarray:
    """Dimension-parameterised reference preference pairs, including empty/tied data."""
    rows = []
    for a, b in itertools.combinations(sorted(util), 2):
        if util[a] == util[b]:
            continue
        win, lose = (a, b) if util[a] > util[b] else (b, a)
        row = np.asarray(z_of[lose], float) - np.asarray(z_of[win], float)
        if row.shape != (m,):
            raise ValueError(f"preference vectors must have shape ({m},)")
        rows.append(row)
    return np.asarray(rows, float).reshape(-1, m)


class _DiagonalGP:
    """Exact latent marginal posterior of the reference isotropic Matern5/2 GP.

    Only the <=60-point training covariance is factorised.  Prediction consumes
    shared train-to-candidate squared distances, not candidate covariance matrices.
    All fitted parameters and transformed training targets come from the original
    BoTorch model, including constant mean, output standardisation and noise.
    """

    def __init__(self, gp, train_d2: np.ndarray):
        model = gp.model
        kernel = model.covar_module
        self.lengthscale = float(kernel.base_kernel.lengthscale.detach().item())
        self.scale = float(kernel.outputscale.detach().item())
        self.constant = float(model.mean_module.constant.detach().item())
        self.output_mean = float(model.outcome_transform.means.detach().item())
        self.output_sd = float(model.outcome_transform.stdvs.detach().item())
        noise = model.likelihood.noise.detach().cpu().numpy().reshape(-1)
        K = self._kernel(train_d2)
        K[np.diag_indices_from(K)] += noise
        # The fixed positive noise makes the reference training matrix SPD;
        # no extra jitter or other changes to the fitted covariance are needed.
        self.L = cholesky(K, lower=True, check_finite=False)
        targets = model.train_targets.detach().cpu().numpy().reshape(-1)
        self.alpha = cho_solve((self.L, True), targets - self.constant, check_finite=False)

    def _kernel(self, d2):
        r = np.sqrt(np.maximum(d2, 0.0)) * (math.sqrt(5.0) / self.lengthscale)
        return self.scale * (1.0 + r + r * r / 3.0) * np.exp(-r)

    def predict(self, cross_d2):
        """Mean/sd on raw output scale; cross_d2 has shape (ntrain, nchunk)."""
        K = self._kernel(cross_d2)
        mean = self.constant + K.T @ self.alpha
        V = solve_triangular(self.L, K, lower=True, check_finite=False)
        var = self.scale - np.einsum("ij,ij->j", V, V)
        # gpytorch's double-precision latent variance floor is 1e-10 before
        # undoing Standardize; FittedGP.predict then applies a 1e-12 raw floor.
        var = np.maximum(var, 1e-10) * self.output_sd ** 2
        return self.output_mean + self.output_sd * mean, np.sqrt(np.maximum(var, 1e-12))


def _log_ei(mean, sd, best):
    """Same stable analytic log-EI helper and best_f conversion as the reference."""
    # LogExpectedImprovement creates best_f in torch's default dtype, then casts
    # its buffer to the double input dtype. Preserve that rounding exactly.
    best = float(torch.as_tensor(float(best)).to(dtype=DTYPE).item())
    with torch.no_grad():
        u = torch.as_tensor((mean - best) / sd, dtype=DTYPE)
        return (_log_ei_helper(u) + torch.as_tensor(sd, dtype=DTYPE).log()).numpy()


class PilotEIUU(_CompactStart, EIUUMethod):
    """Nine independent reference GPs, nine-dimensional EI-UU and inherited KG."""

    SPEC = {**EIUUMethod.SPEC, "name": "DOCKSTRING-probe9 EI-UU",
            "d": "Nine oriented costs; fixed initial8 sample mean/SD; reference Matern5/2 GP fits on structural features; all candidates predicted/acquired in chunks",
            "f": "Reference seeded streams; Dirichlet(1,...,1) in nine dimensions, 4096 to 65536 ESS rule, Nw8, Nf32 Sobol9; common draws across candidate chunks"}

    def on_start(self, public):
        self.U_budget = int(self.rules.get("utility_budget", 0)) if self.protocol == "alternating" else 0
        self.W_all = stream(self.seed, T_POOL).dirichlet(np.ones(N_OBJECTIVES), size=pref.N_POOL_LARGE)
        self._z_stats = self._post = self._post_key = None
        self.diagnostics = {"posterior": [], "decisions": [], "recommendations": [], "gp_hyper_last": None,
                            "gp_fit_warnings": 0, "seconds": {"gp": 0.0, "acq": 0.0, "kg": 0.0, "post": 0.0}}

    def mc_normals(self) -> np.ndarray:
        self._calls["mc"] += 1
        return sobol_normals(stream(self.seed, T_MC, self._calls["mc"]), n=N_F, d=N_OBJECTIVES)

    def _posterior(self):
        key = tuple(sorted(self.util.items()))
        if self._post_key != key:
            t = time.perf_counter()
            z_of = {i: self.z_of(self.y[i]) for i in self.util}
            D = preference_pairs(z_of, self.util, N_OBJECTIVES)
            self._post = pref.posterior(self.W_all, D)
            self._post_key = key
            self.diagnostics["seconds"]["post"] += time.perf_counter() - t
            self.diagnostics["posterior"].append(
                {"n_util": len(self.util), "n_pairs": len(D), "lam": self._post["lam"],
                 "ess": self._post["ess"], "n_pool": self._post["n_pool"], "enlarged": self._post["enlarged"]})
        return self._post

    def _ei_uu_values(self):
        post = self._posterior()
        ids, X, Y = self.evaluated_matrix()
        m, s = self._z_fixed()
        cand = self.unevaluated_positions()
        vals = np.empty(len(cand))
        t = time.perf_counter()
        train_d2 = cdist(X, X, metric="sqeuclidean")
        gps = []
        for j in range(N_OBJECTIVES):
            gp = fit_gp(X, Y[:, j], self.seed * 100003 + len(ids) * 10 + j)
            gps.append(_DiagonalGP(gp, train_d2))
            self.diagnostics["gp_hyper_last"] = gp.hyper
            self.diagnostics["gp_fit_warnings"] += gp.n_warnings
        self.diagnostics["seconds"]["gp"] += time.perf_counter() - t

        self._calls["res"] += 1
        u0 = float(stream(self.seed, T_RESAMPLE, self._calls["res"]).random())
        W = pref.resample(post["W"], post["pi"], pref.N_W, u0)
        eps = self.mc_normals()
        Zeval = np.array([self.z_of(self.y[i]) for i in ids])
        best = pref.best_per_w(W, Zeval)
        for lo in range(0, len(cand), PREDICTION_CHUNK):
            rows = cand[lo:lo + PREDICTION_CHUNK]
            Xchunk = self.X[rows]
            mu, sd = np.empty((len(rows), N_OBJECTIVES)), np.empty((len(rows), N_OBJECTIVES))
            t = time.perf_counter()
            cross_d2 = cdist(X, Xchunk, metric="sqeuclidean")
            for j, gp in enumerate(gps):
                mj, sj = gp.predict(cross_d2)
                mu[:, j], sd[:, j] = (mj - m[j]) / s[j], sj / s[j]
            self.diagnostics["seconds"]["gp"] += time.perf_counter() - t
            t = time.perf_counter()
            vals[lo:lo + len(rows)] = pref.ei_uu(mu, sd, eps, W, best)
            self.diagnostics["seconds"]["acq"] += time.perf_counter() - t
        return cand, vals


def _hypervolume_small(Zset: np.ndarray, ref: np.ndarray) -> float:
    """Exact union of <=3 minimisation boxes, any dimension, by inclusion-exclusion.

    This is only for an observed recommendation set, NOT the entire observed front
    or library.  It avoids exponential-in-dimension hypervolume decomposition.
    """
    Zset, ref = np.asarray(Zset, float), np.asarray(ref, float)
    if len(Zset) > 3:
        raise ValueError("exact pilot hypervolume supports at most three points")
    terms = []
    for size in range(1, len(Zset) + 1):
        for subset in itertools.combinations(range(len(Zset)), size):
            widths = np.maximum(ref - Zset[list(subset)].max(axis=0), 0.0)
            terms.append((-1 if size % 2 == 0 else 1) * float(widths.prod()))
    return max(0.0, math.fsum(terms))


def _hv_subset(Z: np.ndarray, ids: list, k: int) -> list:
    """Reference front/layer greedy HV rule with exact small-set nine-D volume."""
    if not 1 <= k <= 3:
        raise ValueError("pilot HV subset supports sizes 1 through 3")
    Z = np.asarray(Z, float)
    ref = mo.reference_point(Z)
    chosen = []
    remaining = np.arange(len(Z))
    while len(remaining) and len(chosen) < k:
        points = Z[remaining]
        # Strict dominance keeps equal points in the same front.  BoTorch's
        # default Pareto helper deduplicates them, breaking smallest-id ties.
        dominates = (points[:, None] <= points[None, :]).all(axis=2) & (points[:, None] < points[None, :]).any(axis=2)
        mask = ~dominates.any(axis=0)
        cand = sorted(remaining[mask].tolist(), key=lambda r: ids[r])
        remaining = remaining[~mask]
        while cand and len(chosen) < k:
            vals = [_hypervolume_small(Z[chosen + [r]], ref) for r in cand]
            chosen.append(cand.pop(int(np.argmax(vals))))
    return [int(ids[r]) for r in chosen]


class PilotParEGO(_CompactStart, ParEGOMethod):
    """Original ParEGO scalarisation/log-EI; compact inputs and chunked predictions."""

    SPEC = {**ParEGOMethod.SPEC, "name": "DOCKSTRING-probe9 ParEGO+HV-subset",
            "a": "Shared initial8; nine-D Dirichlet augmented Chebyshev scalarisation and original reference GP/log-EI across ALL unevaluated designs in chunks",
            "b": "Reference observed-set standardisation and greedy front/layer HV recommendation; exact <=3-point inclusion-exclusion in nine dimensions"}

    def acquisition_values(self):
        ids, X, Y = self.evaluated_matrix()
        w = stream(self.seed, T_WEIGHTS, len(ids)).dirichlet(np.ones(N_OBJECTIVES))
        s = chebyshev_scalarize(Y, w)
        gp = fit_gp(X, s, self.seed * 100003 + len(ids) * 10)
        predictor = _DiagonalGP(gp, cdist(X, X, metric="sqeuclidean"))
        cand = self.unevaluated_positions()
        vals = np.empty(len(cand))
        for lo in range(0, len(cand), PREDICTION_CHUNK):
            rows = cand[lo:lo + PREDICTION_CHUNK]
            mu, sd = predictor.predict(cdist(X, self.X[rows], metric="sqeuclidean"))
            vals[lo:lo + len(rows)] = _log_ei(mu, sd, float(s.max()))
        return cand, vals

    def recommend_ids(self) -> list:
        ids, _, Y = self.evaluated_matrix()
        return _hv_subset(mo.standardize(Y), ids, self.k)


class PilotRandom(_CompactStart, RandomMethod):
    """Compact input setup; the original random search and shortlist policies."""

    SPEC = {**RandomMethod.SPEC, "name": "DOCKSTRING-probe9 Random"}
