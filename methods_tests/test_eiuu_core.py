"""EI-UU unit tests: preference posterior, EI-UU vs analytic EI, knowledge gradient, shortlist."""
import itertools
import math

import numpy as np
from scipy import stats

from methods import preference as P
from methods.base import T_POOL, sobol_normals, stream

E3 = np.eye(3)


def pool(seed=0, n=P.N_POOL_LARGE):
    return stream(seed, T_POOL).dirichlet(np.ones(3), size=n)


# ---- posterior ---------------------------------------------------------------------------------
def test_pairs_direction_and_ties():
    z = {0: E3[0], 1: E3[1], 2: E3[2]}
    D = P.preference_pairs(z, {0: 3.0, 1: 2.0, 2: 1.0})        # u0>u1>u2
    # pair rows are z_loser - z_winner
    assert sorted(map(tuple, D.tolist())) == sorted([tuple(E3[1] - E3[0]), tuple(E3[2] - E3[0]), tuple(E3[2] - E3[1])])
    assert len(P.preference_pairs(z, {0: 1.0, 1: 1.0})) == 0     # equal utilities: no preference


def test_probit_likelihood_formula():
    W = pool(1, 50)
    D = np.array([[0.3, -0.2, 0.1], [1.0, 0.5, -1.0]])
    lam = 0.3
    manual = sum(np.log(stats.norm.cdf((W @ d) / (math.sqrt(2) * lam))) for d in D)
    np.testing.assert_allclose(P.pair_loglik(W, D, lam), manual, atol=1e-10)


def test_no_data_posterior_is_prior():
    W = pool()
    out = P.posterior(W, np.zeros((0, 3)))
    assert out["n_pool"] == P.N_POOL and out["ess"] == P.N_POOL and not out["enlarged"]
    np.testing.assert_allclose(out["pi"], 1.0 / P.N_POOL)


def test_posterior_recovers_order_statistics_of_dirichlet():
    # ranking u(z=e1) > u(z=e2) > u(z=e3)  <=>  w1 < w2 < w3.  For Dirichlet(1,1,1) the mean order
    # statistics are (1/9, 5/18, 11/18).
    W = pool()
    D = P.preference_pairs({0: E3[0], 1: E3[1], 2: E3[2]}, {0: 3.0, 1: 2.0, 2: 1.0})
    out = P.posterior(W, D, n_small=len(W))
    assert out["lam"] == 0.01                                   # consistent data -> sharpest probit wins the ML choice
    mean = out["pi"] @ out["W"]
    np.testing.assert_allclose(mean, [1 / 9, 5 / 18, 11 / 18], atol=0.01)
    assert abs(out["pi"].sum() - 1) < 1e-12


def test_lambda_ml_prefers_soft_probit_for_inconsistent_data():
    # winner dominated component-wise by the loser under every positive weight -> hard model is wrong
    D = np.array([[-1.0, -1.0, -1.0]])                          # z_loser - z_winner < 0 : impossible for w >= 0
    out = P.posterior(pool(), D)
    assert out["lam"] == 1.0


def test_ess_enlarges_pool_to_65536():
    W = pool()
    D = 50 * np.array([[-1, 0, 0.12], [0, -1, 0.12]])           # narrow region (prior mass ~2%)
    out = P.posterior(W, D)
    assert out["enlarged"] and out["n_pool"] == P.N_POOL_LARGE and len(out["W"]) == P.N_POOL_LARGE
    assert out["ess"] >= P.ESS_MIN
    small = P.posterior(W, D, n_small=P.N_POOL, ess_min=0.0)    # forced small pool for comparison
    assert small["ess"] < out["ess"]


def test_systematic_resampling():
    W = pool(0, 1000)
    pi = np.zeros(1000); pi[[10, 500]] = [0.25, 0.75]
    s = P.resample(W, pi, 8, 0.3)
    assert sum(np.all(r == W[10]) for r in s) == 2 and sum(np.all(r == W[500]) for r in s) == 6


# ---- EI-UU ----------------------------------------------------------------------------------------
def analytic_ei(m, s, best):
    t = (m - best) / s
    return s * (stats.norm.pdf(t) + t * stats.norm.cdf(t))


def test_ei_uu_matches_linear_gaussian_analytic_ei():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(6, 3)); sd = rng.uniform(0.2, 1.5, size=(6, 3))
    w = np.array([[0.5, 0.3, 0.2]])
    for best in (-3.0, -0.4, 0.5, 4.0):                          # includes negative utilities and a far-away threshold
        m = -(mu @ w[0]); s = np.sqrt((sd ** 2) @ (w[0] ** 2))
        exp = analytic_ei(m, s, best)
        big = P.ei_uu(mu, sd, sobol_normals(np.random.default_rng(1), 2 ** 16), w, np.array([best]))
        np.testing.assert_allclose(big, exp, atol=2e-3 * max(1.0, s.max()), rtol=2e-2)
        small = P.ei_uu(mu, sd, sobol_normals(np.random.default_rng(2), 32), w, np.array([best]))   # N_f=32 as in the protocol
        np.testing.assert_allclose(small, exp, atol=0.08 * s.max(), rtol=0.25)


def test_ei_uu_averages_over_weight_draws():
    rng = np.random.default_rng(3)
    mu = rng.normal(size=(4, 3)); sd = np.full((4, 3), 0.5)
    eps = sobol_normals(np.random.default_rng(4), 64)
    W = np.array([[1, 0, 0], [0.2, 0.3, 0.5]]); best = np.array([-0.2, -0.5])
    both = P.ei_uu(mu, sd, eps, W, best)
    one = [P.ei_uu(mu, sd, eps, W[i:i + 1], best[i:i + 1]) for i in range(2)]
    np.testing.assert_allclose(both, (one[0] + one[1]) / 2)


def test_ei_uu_zero_when_sd_zero_and_not_improving():
    mu = np.array([[1.0, 1.0, 1.0]]); sd = np.zeros((1, 3))
    W = np.array([[1 / 3, 1 / 3, 1 / 3]])
    assert P.ei_uu(mu, sd, sobol_normals(np.random.default_rng(0), 32), W, np.array([-0.5]))[0] == 0.0   # U=-1 < best=-0.5
    assert abs(P.ei_uu(mu, sd, sobol_normals(np.random.default_rng(0), 32), W, np.array([-1.5]))[0] - 0.5) < 1e-12


# ---- knowledge gradient ---------------------------------------------------------------------------------
# hand-computable case: two weight vectors (utility = -z1 or -z2), three evaluated designs
W2 = np.array([[1.0, 0, 0], [0, 1.0, 0]])
PI2 = np.array([0.5, 0.5])
ZA, ZB, ZC = np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([0.4, 0.4, 0])
ZEVAL = np.stack([ZA, ZB, ZC])


def test_kg_hand_computed_cases():
    # current best: C with E U = -0.4.  Observe A against reference B.
    # lam -> 0 : outcome reveals w exactly, either way the best design then has utility 0  =>  KG = 0.4
    assert abs(P.kg_comparisons(PI2, W2, 1e-4, ZA, ZB[None], ZEVAL) - 0.4) < 1e-9
    # lam = 1/sqrt2 : p(A>B | w1) = Phi(1);  KG = 0.4 - Phi(-1)
    kg = P.kg_comparisons(PI2, W2, 1 / math.sqrt(2), ZA, ZB[None], ZEVAL)
    assert abs(kg - (0.4 - stats.norm.cdf(-1))) < 1e-9
    # very noisy comparison carries no information
    assert abs(P.kg_comparisons(PI2, W2, 1e6, ZA, ZB[None], ZEVAL)) < 1e-6
    # comparing a design with itself is uninformative
    assert abs(P.kg_comparisons(PI2, W2, 0.01, ZA, ZA[None], ZEVAL)) < 1e-12


def kg_naive(pi, W, lam, z_new, Z_refs, Zeval):
    """Independent formulation: enumerate outcomes, normalise the updated posterior explicitly."""
    base = max(-(Zeval @ (pi @ W)))
    total = 0.0
    for b in itertools.product((0, 1), repeat=len(Z_refs)):
        like = np.ones(len(W))
        for j, bj in enumerate(b):
            p1 = stats.norm.cdf((W @ (Z_refs[j] - z_new)) / (math.sqrt(2) * lam))
            like *= p1 if bj else 1 - p1
        pb = float(pi @ like)
        post = pi * like / pb
        total += pb * max(-(Zeval @ (post @ W)))
    return total - base


def test_kg_matches_naive_enumeration_and_is_nonnegative():
    rng = np.random.default_rng(5)
    W = rng.dirichlet(np.ones(3), size=300)
    pi = rng.dirichlet(np.ones(300))
    Zeval = rng.normal(size=(9, 3))
    for k in (1, 2, 4):
        for lam in (0.03, 0.3, 1.0):
            refs = Zeval[:k]; z_new = Zeval[k + 2]
            got = P.kg_comparisons(pi, W, lam, z_new, refs, Zeval)
            assert abs(got - kg_naive(pi, W, lam, z_new, refs, Zeval)) < 1e-9
            assert got > -1e-12                                   # value of information is non-negative


def test_kg_outcome_probabilities_sum_to_one():
    rng = np.random.default_rng(6)
    W = rng.dirichlet(np.ones(3), size=100); pi = rng.dirichlet(np.ones(100))
    refs = rng.normal(size=(3, 3)); z_new = rng.normal(size=3)
    tot = 0.0
    for b in itertools.product((0, 1), repeat=3):
        like = np.ones(100)
        for j, bj in enumerate(b):
            p1 = stats.norm.cdf((W @ (refs[j] - z_new)) / (math.sqrt(2) * 0.3))
            like *= p1 if bj else 1 - p1
        tot += pi @ like
    assert abs(tot - 1) < 1e-12


def test_kg_zero_when_posterior_is_a_point_mass():
    W = np.array([[0.2, 0.3, 0.5]] * 50); pi = np.full(50, 1 / 50)
    rng = np.random.default_rng(0); Zeval = rng.normal(size=(6, 3))
    assert abs(P.kg_comparisons(pi, W, 0.1, Zeval[0], Zeval[1:3], Zeval)) < 1e-12


# ---- greedy shortlist --------------------------------------------------------------------------------------
def test_shortlist_first_pick_is_single_design_expectation_without_clipping_at_zero():
    # all z positive => every utility is negative; clipping at 0 would make every candidate tie
    W = np.array([[1.0, 0, 0], [0, 1.0, 0]]); pi = np.array([0.5, 0.5])
    Z = np.array([[3.0, 3.0, 0], [1.0, 1.0, 0], [2.0, 2.0, 0], [5.0, 0.5, 0]])
    ids = [40, 30, 20, 10]
    out = P.greedy_shortlist(pi, W, Z, ids, 1)
    assert out == [30]                                           # E U = -1 is the best single design
    full = P.greedy_shortlist(pi, W, Z, ids, 3)
    assert full[0] == 30 and len(set(full)) == 3


def test_shortlist_matches_naive_greedy_and_breaks_ties_by_id():
    rng = np.random.default_rng(7)
    W = rng.dirichlet(np.ones(3), size=200); pi = rng.dirichlet(np.ones(200))
    Z = rng.normal(size=(10, 3)); ids = [int(i) for i in rng.permutation(50)[:10]]
    got = P.greedy_shortlist(pi, W, Z, ids, 3)
    U = -(W @ Z.T)
    chosen = []
    for _ in range(3):
        vals = {r: pi @ np.max(U[:, chosen + [r]], axis=1) for r in range(10) if r not in chosen}
        top = max(vals.values())
        chosen.append(min((r for r, v in vals.items() if v == top), key=lambda r: ids[r]))
    assert got == [ids[r] for r in chosen]
    # exact duplicates -> smallest id first
    Zd = np.array([[1.0, 1, 1], [1.0, 1, 1]]); assert P.greedy_shortlist(np.array([1.0]), np.array([[1 / 3, 1 / 3, 1 / 3]]), Zd, [9, 4], 1) == [4]


def test_best_per_w_is_the_max_over_evaluated_designs_for_each_weight_draw():
    Wsamp = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    Z = np.array([[0.5, 2.0, 3.0], [1.5, 1.0, 0.1]])
    np.testing.assert_allclose(P.best_per_w(Wsamp, Z), [-0.5, -0.1])


def test_shortlist_allowed_set_restricts_picks_and_falls_back_when_exhausted():
    rng = np.random.default_rng(8)
    W = rng.dirichlet(np.ones(3), size=100); pi = np.full(100, 0.01)
    Z = rng.normal(size=(8, 3)); ids = list(range(8))
    free = {2, 5, 6, 7}
    got = P.greedy_shortlist(pi, W, Z, ids, 3, allowed=free)
    assert set(got) <= free
    unrestricted = P.greedy_shortlist(pi, W, Z, ids, 3, allowed=None)
    assert P.greedy_shortlist(pi, W, Z, ids, 3, allowed=set(ids)) == unrestricted
    # first pick = best single design inside `allowed`
    best_in_free = max(free, key=lambda i: (-(W @ Z[i])).mean())
    assert got[0] == best_in_free
    short = P.greedy_shortlist(pi, W, Z, ids, 3, allowed={1, 4})       # fewer allowed than k
    assert set(short[:2]) == {1, 4} and len(set(short)) == 3
