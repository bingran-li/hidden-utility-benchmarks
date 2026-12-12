"""EI-UU numerics (docs/human/TASKS.md §3.3): preference posterior, EI-UU, knowledge gradient, greedy shortlist.

Pure numpy; no benchmark import.  Notation: z = standardised properties (minimise); the algorithm's
own utility model is  U~_w(z) = -w . z  with w on the simplex; q0 = Dirichlet(1,1,1).

Observation model (§3.3): every pair of observed utilities with u_i > u_j gives the probit
likelihood  Phi((U~_w(z_i) - U~_w(z_j)) / (sqrt(2) lam)); lam is chosen by maximum marginal
likelihood on the grid LAMBDA_GRID.  Posterior = self-normalised importance weights on prior draws.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import special

LAMBDA_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
LAMBDA_NO_DATA = 0.1          # reported value while there are no pairs (irrelevant to the posterior)
N_POOL = 4096
N_POOL_LARGE = 65536
ESS_MIN = 100.0
N_W = 8                       # posterior weight samples inside the acquisition (Lin et al. 2022, App. A.1: N_g=8)
SQRT2 = math.sqrt(2.0)


# ---- preference posterior ------------------------------------------------------------------
def preference_pairs(z_of: dict, util: dict) -> np.ndarray:
    """Rows d = z_loser - z_winner for every pair with u_winner > u_loser (ties carry no preference).

    Then U~_w(winner) - U~_w(loser) = w . d.
    """
    rows = []
    for a, b in itertools.combinations(sorted(util), 2):
        if util[a] == util[b]:
            continue
        win, lose = (a, b) if util[a] > util[b] else (b, a)
        rows.append(np.asarray(z_of[lose], float) - np.asarray(z_of[win], float))
    return np.array(rows, float).reshape(-1, 3)


def pair_loglik(W: np.ndarray, D: np.ndarray, lam: float) -> np.ndarray:
    """log prod_pairs Phi(w.d / (sqrt2 lam)) for each prior draw (rows of W)."""
    if len(D) == 0:
        return np.zeros(len(W))
    return special.log_ndtr((W @ D.T) / (SQRT2 * lam)).sum(axis=1)


def _weights(W: np.ndarray, D: np.ndarray, grid) -> dict:
    if len(D) == 0:
        n = len(W)
        return {"pi": np.full(n, 1.0 / n), "lam": LAMBDA_NO_DATA, "ess": float(n),
                "log_ml": {}, "n_pool": n}
    ll = np.stack([pair_loglik(W, D, lam) for lam in grid])                    # (L, M)
    log_ml = special.logsumexp(ll, axis=1) - math.log(len(W))                  # log marginal likelihood
    j = int(np.argmax(log_ml))                                                 # ties: smallest lam
    logw = ll[j] - special.logsumexp(ll[j])
    pi = np.exp(logw)
    return {"pi": pi, "lam": float(grid[j]), "ess": float(1.0 / np.sum(pi ** 2)),
            "log_ml": {float(l): float(v) for l, v in zip(grid, log_ml)}, "n_pool": len(W)}


def posterior(W_all: np.ndarray, D: np.ndarray, grid=LAMBDA_GRID, n_small: int = N_POOL,
              ess_min: float = ESS_MIN) -> dict:
    """Weighted posterior over prior draws.  Uses the first n_small draws; if the effective sample
    size is below ess_min, redoes everything (incl. lam) with all draws of W_all."""
    out = _weights(W_all[:n_small], D, grid)
    if out["ess"] < ess_min and len(W_all) > n_small:
        out = _weights(W_all, D, grid)
        out["enlarged"] = True
    else:
        out["enlarged"] = False
    out["W"] = W_all[:out["n_pool"]]
    return out


def resample(W: np.ndarray, pi: np.ndarray, n: int, u0: float) -> np.ndarray:
    """n draws from the weighted pool by systematic resampling (u0 in [0,1))."""
    cdf = np.cumsum(pi)
    cdf[-1] = 1.0
    pos = (u0 + np.arange(n)) / n
    return W[np.minimum(np.searchsorted(cdf, pos, side="right"), len(W) - 1)]


# ---- EI-UU -----------------------------------------------------------------------------------
def ei_uu(mu: np.ndarray, sd: np.ndarray, eps: np.ndarray, Wsamp: np.ndarray, best: np.ndarray) -> np.ndarray:
    """alpha(x) = mean_{w, k} (U~_w(z_x^k) - best_w)_+ ,  z_x^k = mu_x + sd_x * eps_k.

    mu, sd: (N, 3) predictive mean/sd of z; eps: (N_f, 3) shared standard-normal draws;
    Wsamp: (N_w, 3); best: (N_w,) max_i U~_w(z_i) over the evaluated designs."""
    z = mu[:, None, :] + sd[:, None, :] * eps[None]                             # (N, N_f, 3)
    u = -(z @ Wsamp.T)                                                          # (N, N_f, N_w)
    return np.maximum(u - best, 0.0).mean(axis=(1, 2))


def best_per_w(Wsamp: np.ndarray, Zeval: np.ndarray) -> np.ndarray:
    return (-(Wsamp @ Zeval.T)).max(axis=1)


# ---- knowledge gradient of one utility observation ---------------------------------------------
def expected_max_utility(pi: np.ndarray, W: np.ndarray, Zeval: np.ndarray) -> float:
    """max_j E_q U~(z_j): value of recommending the single best design now."""
    wbar = pi @ W
    return float(np.max(-(Zeval @ wbar)))


def kg_comparisons(pi: np.ndarray, W: np.ndarray, lam: float, z_new: np.ndarray, Z_refs: np.ndarray,
                   Zeval: np.ndarray) -> float:
    """E_b[ max_j E_{q'} U~(z_j) ] - max_j E_q U~(z_j) for one new utility observation.

    The new observation of design `z_new` is compared with each reference z in Z_refs (k rows, the designs
    whose utility is already known); under the probit model the k comparisons are independent given w, so
    the outcome b in {0,1}^k has p(b|w) = prod_j Phi(+-Delta_j/(sqrt2 lam)), Delta_j = w.(z_ref_j - z_new).
    Using the updated weights pi'(w) ~ pi(w) p(b|w) with lam held fixed,
        sum_b p(b) max_j E_{q'}[U~(z_j)] = sum_b max_j ( -(sum_w pi(w) p(b|w) w) . z_j ).
    Outcomes are enumerated (2^k <= 32 in the protocol).
    """
    Z_refs = np.atleast_2d(np.asarray(Z_refs, float))
    k = len(Z_refs)
    delta = W @ (Z_refs - z_new).T                                              # (M, k)
    lp1 = special.log_ndtr(delta / (SQRT2 * lam))
    lp0 = special.log_ndtr(-delta / (SQRT2 * lam))
    total = 0.0
    for b in itertools.product((0, 1), repeat=k):
        logp = sum((lp1 if bj else lp0)[:, j] for j, bj in enumerate(b))        # (M,)
        m_b = (pi * np.exp(logp)) @ W                                           # (3,) unnormalised
        total += float(np.max(-(Zeval @ m_b)))
    return total - expected_max_utility(pi, W, Zeval)


# ---- greedy shortlist ---------------------------------------------------------------------------
def greedy_shortlist(pi: np.ndarray, W: np.ndarray, Zeval: np.ndarray, ids: list, k: int,
                     allowed=None) -> list:
    """Greedy maximisation of E_q[max_{x in S} U~_w(z_x)] over evaluated designs.

    The first pick is the single-design expectation (utilities may be negative: no clipping at 0).
    Ties: smallest design id.  If `allowed` (a set of design ids) is given, picks come from it first;
    only when it is exhausted before k picks does the greedy rule continue over the remaining designs.
    Returns design ids."""
    U = -(W @ Zeval.T)                                                          # (M, n)
    order = sorted(range(len(ids)), key=lambda r: ids[r])
    chosen, cur = [], None
    for _ in range(min(k, len(ids))):
        best_r, best_v = None, -np.inf
        pool_rows = [r for r in order if r not in chosen and (allowed is None or ids[r] in allowed)]
        if not pool_rows:
            pool_rows = [r for r in order if r not in chosen]
        for r in pool_rows:
            v = float(pi @ (U[:, r] if cur is None else np.maximum(cur, U[:, r])))
            if v > best_v:
                best_r, best_v = r, v
        chosen.append(best_r)
        cur = U[:, best_r] if cur is None else np.maximum(cur, U[:, best_r])
    return [int(ids[r]) for r in chosen]
