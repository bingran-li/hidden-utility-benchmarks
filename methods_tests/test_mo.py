"""Hypervolume helpers vs. independent brute force (inclusion-exclusion)."""
import itertools

import numpy as np
import torch
from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization

from methods import mo
from methods.parego import chebyshev_scalarize


def hv_bruteforce(P, ref):
    """Inclusion-exclusion hypervolume of the union of boxes [p, ref] (minimisation)."""
    P = [np.asarray(p, float) for p in P]
    total = 0.0
    for r in range(1, len(P) + 1):
        for S in itertools.combinations(P, r):
            corner = np.max(np.stack(S), axis=0)
            vol = np.prod(np.maximum(ref - corner, 0.0))
            total += (-1) ** (r + 1) * vol
    return total


def test_hypervolume_matches_inclusion_exclusion():
    rng = np.random.default_rng(0)
    for _ in range(20):
        P = rng.normal(size=(rng.integers(1, 8), 3))
        ref = P.max(0) + 0.1
        assert abs(mo.hypervolume(P, ref) - hv_bruteforce(P, ref)) < 1e-9


def greedy_bruteforce(Z, ids, k):
    ref = mo.reference_point(Z)
    chosen = []
    remaining = list(range(len(Z)))
    # successive non-dominated layers, naive dominance test
    def front(rows):
        return [r for r in rows if not any(np.all(Z[q] <= Z[r]) and np.any(Z[q] < Z[r]) for q in rows)]
    while remaining and len(chosen) < k:
        layer = sorted(front(remaining), key=lambda r: ids[r])
        remaining = [r for r in remaining if r not in layer]
        while layer and len(chosen) < k:
            vals = [hv_bruteforce(Z[chosen + [r]], ref) for r in layer]
            chosen.append(layer.pop(int(np.argmax(vals))))
    return [ids[r] for r in chosen]


def test_hv_subset_matches_bruteforce_greedy_including_fill_from_next_layer():
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = int(rng.integers(3, 9))
        Z = rng.normal(size=(n, 3))
        ids = [int(x) for x in rng.permutation(100)[:n]]
        got = mo.hv_subset(Z, ids, 3)
        assert got == greedy_bruteforce(Z, ids, 3)
        assert len(set(got)) == 3


def test_hv_subset_fills_from_next_layer_when_front_is_small():
    # one point dominates everything -> front has 1 point; 2 more must come from later layers
    Z = np.array([[0.0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]])
    assert mo.hv_subset(Z, [10, 11, 12, 13], 3) == [10, 11, 12]


def test_mc_ehvi_matches_bruteforce_hvi():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(7, 3))
    front = Z[mo.nondominated_mask(Z)]
    ref = mo.reference_point(Z)
    samples = rng.normal(size=(5, 6, 3)) * 0.8
    got = mo.mc_ehvi(samples, front, ref)
    hv0 = hv_bruteforce(front, ref)
    exp = [np.mean([hv_bruteforce(list(front) + [s], ref) - hv0 for s in cand]) for cand in samples]
    np.testing.assert_allclose(got, exp, atol=1e-9)


def test_mc_ehvi_zero_for_dominated_samples():
    front = np.array([[0.0, 0.0, 0.0]])
    ref = np.array([1.0, 1, 1])
    assert mo.mc_ehvi(np.array([[[0.5, 0.5, 0.5], [2.0, 0.1, 0.1]]]), front, ref)[0] == 0.0


def test_standardize_and_reference_point():
    Y = np.array([[1.0, 10, 100], [3, 20, 300], [5, 30, 200]])
    Z = mo.standardize(Y)
    np.testing.assert_allclose(Z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(0, ddof=1), 1, atol=1e-12)
    np.testing.assert_allclose(mo.reference_point(Z), Z.max(0) + 0.1)


def test_chebyshev_matches_botorch():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(9, 3))
    w = rng.dirichlet(np.ones(3))
    ours = chebyshev_scalarize(Y, w)
    Yt = torch.as_tensor(-Y)                      # BoTorch maximises
    theirs = get_chebyshev_scalarization(torch.as_tensor(w), Yt, alpha=0.05)(Yt).numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-12)
