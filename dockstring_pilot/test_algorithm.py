"""Synthetic-only probe9 tests.  No evaluator/spec imports and no data access.

Run from v2 with the reference methods dependencies:
  uv run --no-project --with numpy --with scipy --with pytest --with torch \
    --with botorch --with gpytorch python -m pytest dockstring_pilot/test_algorithm.py -q

Most tests use deterministic numpy GP doubles (no fitting); the two real-GP tests
also exercise the unmodified reference fitter.  Only the smoke driver replaces an
instance's preference pool for speed; production defaults remain 4096/65536.
"""
from __future__ import annotations

import ast
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Allow direct pytest invocation without requiring a new package/config file.
V2 = Path(__file__).resolve().parents[1]
if str(V2) not in sys.path:
    sys.path.insert(0, str(V2))

from dockstring_pilot import algorithm as A
from methods import mo, preference as pref
from methods.base import MethodBase, N_INIT, T_INIT, T_RESAMPLE, stream
from methods.gp import fit_gp as reference_fit_gp
from methods.parego import chebyshev_scalarize
from methods.random_search import RandomMethod
from botorch.acquisition.analytic import LogExpectedImprovement
from scipy.spatial.distance import cdist

CLASSES = (A.PilotEIUU, A.PilotParEGO, A.PilotRandom)


def public(n=83, protocol="alternating", utility=True):
    rng = np.random.default_rng(104)
    X = rng.integers(0, 2, (n, 16)).astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1)
    return {"feature_matrix": X, "design_ids": [1000 + 3 * i for i in range(n)],
            "properties": [{"name": f"p{j}", "direction": "minimize"} for j in range(9)],
            "rules": {"protocol": protocol, "recommend_size": 3, "property_budget": 60,
                      "utility_budget": 6 if utility and protocol == "alternating" else 0,
                      "stages": 3, "stage_evaluations": 20}}


def synthetic_costs(pub):
    rng = np.random.default_rng(110)
    return pub["feature_matrix"] @ rng.normal(size=(16, 9)) + rng.normal(size=(len(pub["design_ids"]), 9)) * 0.1


def evaluation_feedback(pub, design, row, state=None):
    return {"accepted": True, "state": state or {},
            "result": {"design": design, "y": dict(zip((p["name"] for p in pub["properties"]), row.tolist()))}}


def initialised(cls=A.PilotEIUU, seed=3, pub=None):
    pub = public() if pub is None else pub
    algo = cls(seed)
    algo.start(pub)
    Y = synthetic_costs(pub)
    for pos in algo.init_order[:N_INIT]:
        design = algo.ids[int(pos)]
        algo._ingest(evaluation_feedback(pub, design, Y[pos]))
    return algo, Y


class NumpyGP:
    """Deterministic marginal predictor whose last property is not interchangeable."""

    hyper = {"lengthscale": 1.0, "outputscale": 1.0, "noise": 1e-6}
    n_warnings = 0

    def __init__(self, X, y, seed):
        self.X = X.copy()
        self.bias = float(np.mean(y))
        self.coeff = np.arange(1, len(X) + 1) * (0.001 + (seed % 10) * 0.003)
        self.calls = []
        self.model = self

    def predict_distances(self, d2):
        self.calls.append(np.array(d2, copy=True))
        return d2.T @ self.coeff + self.bias, np.full(d2.shape[1], 0.3)

    def predict(self, X):
        return self.predict_distances(cdist(self.X, X, metric="sqeuclidean"))


@pytest.fixture
def numpy_gps(monkeypatch):
    fits = []

    def fit(X, y, seed):
        gp = NumpyGP(X, y, seed)
        fits.append((gp, X.copy(), y.copy(), seed))
        return gp

    class NumpyDiagonal:
        def __init__(self, gp, train_d2):
            self.gp = gp
            np.testing.assert_allclose(train_d2, cdist(gp.X, gp.X, metric="sqeuclidean"))

        def predict(self, d2):
            return self.gp.predict_distances(d2)

    monkeypatch.setattr(A, "fit_gp", fit)
    monkeypatch.setattr(A, "_DiagonalGP", NumpyDiagonal)
    return fits


@pytest.mark.parametrize("cls", CLASSES)
def test_compact_interface_no_feature_copy_and_initial_stream(cls):
    pub = public()
    algo = cls(2)
    algo.start(pub)
    assert isinstance(algo, MethodBase)
    assert algo.X is pub["feature_matrix"]
    assert algo.X.dtype == np.float32 and algo.X.shape == (83, 16)
    assert not algo.y and not algo.util
    np.testing.assert_array_equal(algo.init_order, stream(2, T_INIT).permutation(83))
    assert algo.act(None) == {"type": "evaluate", "design": algo.ids[int(algo.init_order[0])]}
    with pytest.raises(RuntimeError, match="once"):
        algo.start(pub)
    with pytest.raises(RuntimeError, match="unexpected rejection"):
        algo.act({"accepted": False, "error": "synthetic rejection"})


@pytest.mark.parametrize("cls", CLASSES)
def test_legacy_design_list_interface(cls):
    pub = public()
    X, ids = pub.pop("feature_matrix"), pub.pop("design_ids")
    pub["representations"] = {"designs": [{"id": i, "onehot": x.tolist()} for i, x in zip(ids, X)]}
    algo = cls(1)
    algo.start(pub)
    np.testing.assert_array_equal(algo.X, X)
    assert algo.ids == ids


@pytest.mark.parametrize("change", ["dimensions", "direction", "duplicates", "alignment", "nan", "complex", "k"])
def test_invalid_public_inputs(change):
    pub = public()
    if change == "dimensions":
        pub["properties"].pop()
    elif change == "direction":
        pub["properties"][-1]["direction"] = "maximize"
    elif change == "duplicates":
        pub["design_ids"][1] = pub["design_ids"][0]
    elif change == "alignment":
        pub["design_ids"].pop()
    elif change == "nan":
        pub["feature_matrix"][0, 0] = np.nan
    elif change == "complex":
        pub["feature_matrix"] = pub["feature_matrix"].astype(complex)
    else:
        pub["rules"]["recommend_size"] = 4
    with pytest.raises(ValueError):
        A.PilotEIUU(0).start(pub)


def test_nine_dimensional_pairs_posterior_and_sobol():
    algo, _ = initialised()
    assert algo.W_all.shape == (65536, 9)
    np.testing.assert_allclose(algo.W_all.sum(axis=1), 1)
    post = algo._posterior()
    assert post["W"].shape == (4096, 9) and post["pi"].shape == (4096,)
    assert post["ess"] == 4096 and not post["enlarged"]
    np.testing.assert_allclose(post["pi"], 1 / 4096)
    assert algo.mc_normals().shape == (32, 9)
    assert A.preference_pairs({}, {}).shape == (0, 9)
    z = {1: np.zeros(9), 2: np.arange(9), 3: np.ones(9)}
    np.testing.assert_array_equal(A.preference_pairs(z, {1: 2, 2: 1}), np.arange(9)[None])
    assert A.preference_pairs(z, {1: 2, 2: 2}).shape == (0, 9)
    with pytest.raises(ValueError):
        A.preference_pairs({1: np.zeros(3), 2: np.zeros(3)}, {1: 1, 2: 0})

    a, b, c = algo.evaluated[:3]
    algo.util = {a: 0.9, b: 0.3, c: 0.1}
    post = algo._posterior()
    D = A.preference_pairs({i: algo.z_of(algo.y[i]) for i in algo.util}, algo.util)
    expected = pref.posterior(algo.W_all, D)
    np.testing.assert_allclose(post["pi"], expected["pi"])
    assert algo._posterior() is post  # cached until utilities change
    assert algo.diagnostics["posterior"][-1]["n_pairs"] == 3
    assert np.isclose(post["pi"].sum(), 1)
    assert post["W"].shape[1] == 9 and post["lam"] in pref.LAMBDA_GRID


def test_nine_dimensional_ess_expansion():
    algo, _ = initialised()
    D = np.zeros((1, 9))
    D[0, 0] = -1000
    post = pref.posterior(algo.W_all, D)
    assert post["enlarged"] and post["n_pool"] == 65536
    assert post["W"].shape == (65536, 9)


def test_z_standardisation_fixed_initial8_including_constant_dimension():
    algo, _ = initialised()
    for i in algo.evaluated:
        algo.y[i][-1] = 7
    Y0 = np.array([algo.y[i] for i in algo.evaluated])
    m, s = algo._z_fixed()
    np.testing.assert_allclose(m, Y0.mean(0))
    np.testing.assert_allclose(s[:-1], Y0.std(0, ddof=1)[:-1])
    assert s[-1] == 1
    algo.evaluated.append(algo.ids[int(algo.init_order[8])])
    algo.y[algo.evaluated[-1]] = np.full(9, 1e6)
    assert algo._z_fixed()[0] is m and algo._z_fixed()[1] is s


def test_ei_chunk_equivalence_all_candidates_shared_draws(monkeypatch, numpy_gps):
    pub = public(n=2071)
    algo, _ = initialised(pub=pub)
    eps = A.sobol_normals(stream(0, 77), d=9)
    monkeypatch.setattr(algo, "mc_normals", lambda: eps)
    distance_shapes = []

    def counted_cdist(X, Z, metric):
        distance_shapes.append((X.shape, Z.shape))
        return cdist(X, Z, metric=metric)

    monkeypatch.setattr(A, "cdist", counted_cdist)
    cand, values = algo.acquisition_values()
    assert distance_shapes == [((8, 16), (8, 16)), ((8, 16), (1024, 16)),
                               ((8, 16), (1024, 16)), ((8, 16), (15, 16))]
    assert len(numpy_gps) == 9
    np.testing.assert_array_equal(cand, algo.unevaluated_positions())
    assert len(cand) == len(pub["design_ids"]) - 8
    for j, (gp, X, y, seed) in enumerate(numpy_gps):
        assert [x.shape[1] for x in gp.calls] == [1024, 1024, 15]
        np.testing.assert_array_equal(np.concatenate(gp.calls, axis=1), cdist(X, algo.X[cand], metric="sqeuclidean"))
        np.testing.assert_array_equal(y, [algo.y[i][j] for i in algo.evaluated])
        assert len(X) == 8 and seed == algo.seed * 100003 + 80 + j
    mu_sd = [gp.predict(algo.X[cand]) for gp, *_ in numpy_gps]
    m, s = algo._z_fixed()
    mu = (np.stack([v[0] for v in mu_sd], axis=1) - m) / s
    sd = np.stack([v[1] for v in mu_sd], axis=1) / s
    assert mu.shape == sd.shape == (len(cand), 9)
    post = algo._posterior()
    u0 = float(stream(algo.seed, T_RESAMPLE, 1).random())
    W = pref.resample(post["W"], post["pi"], 8, u0)
    Zeval = np.array([algo.z_of(algo.y[i]) for i in algo.evaluated])
    full = pref.ei_uu(mu, sd, eps, W, pref.best_per_w(W, Zeval))
    np.testing.assert_allclose(values, full, atol=1e-13, rtol=1e-12)
    # A different partition must not consume any extra MC or resampling streams.
    other, _ = initialised(pub=pub)
    monkeypatch.setattr(other, "mc_normals", lambda: eps)
    monkeypatch.setattr(A, "PREDICTION_CHUNK", 2048)
    cand2, values2 = other.acquisition_values()
    np.testing.assert_array_equal(cand, cand2)
    np.testing.assert_allclose(values, values2, atol=1e-13, rtol=1e-12)
    assert algo._calls["res"] == other._calls["res"] == 1


def test_parego_nine_weights_chunked_analytic_acquisition(monkeypatch, numpy_gps):
    algo, _ = initialised(A.PilotParEGO, pub=public(n=2071))
    seen = []
    original = A._log_ei

    def log_ei(mu, sd, best):
        seen.append(len(mu))
        return original(mu, sd, best)

    monkeypatch.setattr(A, "_log_ei", log_ei)
    cand, values = algo.acquisition_values()
    assert seen == [1024, 1024, 15]
    gp, X, y, _ = numpy_gps[0]
    w = stream(algo.seed, A.T_WEIGHTS, 8).dirichlet(np.ones(9))
    np.testing.assert_allclose(y, chebyshev_scalarize(np.array([algo.y[i] for i in algo.evaluated]), w))
    mu, sd = gp.predict(algo.X[cand])
    np.testing.assert_allclose(values, original(mu, sd, float(y.max())))
    np.testing.assert_array_equal(cand, algo.unevaluated_positions())


def grid_hypervolume(Z, ref):
    """Independent exact union by partitioning at box boundaries (small test only)."""
    axes = [np.unique(np.r_[np.minimum(Z[:, j], ref[j]), ref[j]]) for j in range(len(ref))]
    total = 0.0
    for cell in itertools.product(*(range(len(a) - 1) for a in axes)):
        lo = np.array([a[i] for a, i in zip(axes, cell)])
        hi = np.array([a[i + 1] for a, i in zip(axes, cell)])
        if np.any(np.all(Z <= (lo + hi) / 2, axis=1)):
            total += float((hi - lo).prod())
    return total


@pytest.mark.parametrize("d", [2, 3, 9])
def test_small_hypervolume_exact_generic_dimensions(d):
    Z = np.random.default_rng(d).uniform(0.1, 1.4, (3, d))
    ref = np.ones(d)
    for n in (1, 2, 3):
        assert A._hypervolume_small(Z[:n], ref) == pytest.approx(grid_hypervolume(Z[:n], ref), abs=1e-12)
    assert A._hypervolume_small(np.empty((0, d)), ref) == 0
    with pytest.raises(ValueError):
        A._hypervolume_small(np.zeros((4, d)), ref)


def test_hv_subset_matches_reference_layers_ties_and_nine_dimensional_recommendation():
    rng = np.random.default_rng(0)
    for d in (2, 3):
        Z = rng.normal(size=(12, d))
        ids = rng.permutation(12).tolist()
        assert A._hv_subset(Z, ids, 3) == mo.hv_subset(Z, ids, 3)
    # Duplicate best designs on first layer, dominated designs filled from next layer.
    Z = np.repeat(np.array([[0], [0], [1], [2]]), 9, axis=1)
    assert A._hv_subset(Z, [9, 4, 8, 2], 3) == [4, 9, 8]
    algo, _ = initialised(A.PilotParEGO)
    ids, _, Y = algo.evaluated_matrix()
    rec = algo.recommend_ids()
    assert rec == A._hv_subset(mo.standardize(Y), ids, 3)
    assert len(rec) == len(set(rec)) == 3 and set(rec) <= set(ids)


def test_eiuu_recommendations_prior_negative_utility_and_stage_exclusions():
    pub = public(protocol="multistage")
    algo, _ = initialised(pub=pub)
    # Lowest costs are best even though every linear utility is negative.
    for rank, design in enumerate(sorted(algo.evaluated)):
        algo.y[design] = np.full(9, rank + 1.0)
    algo._z_stats = (np.zeros(9), np.ones(9))
    algo.state = {"stage": 1, "phase": "recommend"}
    algo.util = {i: 1.0 for i in sorted(algo.evaluated)[:3]}
    free = sorted(set(algo.evaluated) - set(algo.util))
    assert algo.recommend_ids() == free[:3]
    algo.state["stage"] = 3
    assert algo.recommend_ids() == sorted(algo.evaluated)[:3]
    algo.state["stage"] = 2
    algo.util = {i: 1.0 for i in sorted(algo.evaluated)[:-1]}
    rec = algo.recommend_ids()
    assert rec[0] == sorted(algo.evaluated)[-1] and len(set(rec)) == 3
    assert algo.diagnostics["recommendations"][-1]["shortfall"]


def test_random_policy_unchanged():
    pub = public()
    algo, _ = initialised(A.PilotRandom, seed=4, pub=pub)
    original = RandomMethod(4)
    legacy = {**pub, "representations": {"designs": [
        {"id": i, "onehot": x.tolist()} for i, x in zip(pub["design_ids"], pub["feature_matrix"])]}}
    original.start(legacy)
    original.evaluated = list(algo.evaluated)
    assert algo.select_next() == original.select_next()
    assert algo.recommend_ids() == original.recommend_ids()


def smoke(cls, protocol, seed, utility):
    """Minimal local protocol driver; private synthetic costs never enter public."""
    pub = public(protocol=protocol, utility=utility)
    Y = synthetic_costs(pub)
    # Deliberately nonlinear synthetic utilities, available only on requested feedback.
    U = np.exp(-np.maximum(Y, 0).mean(axis=1))
    algo = cls(seed)
    algo.start(pub)
    if cls is A.PilotEIUU:
        algo.W_all = algo.W_all[:128]  # TEST ONLY: no production pool settings change
    evals, utils, recs, actions = [], set(), [], []
    stage, phase, fb = 1, "evaluate", None
    for _ in range(100):
        action = algo.act(fb)
        actions.append(action)
        kind = action["type"]
        result = {}
        if kind == "evaluate":
            i = action["design"]
            assert i in algo.pos and i not in evals and len(evals) < 60
            evals.append(i)
            row = Y[algo.pos[i]]
            result = evaluation_feedback(pub, i, row)["result"]
            if protocol == "multistage" and len(evals) == stage * 20:
                phase = "recommend"
        elif kind == "utility":
            i = action["design"]
            assert cls is A.PilotEIUU and protocol == "alternating" and utility
            assert i in evals and i not in utils and len(utils) < 6
            utils.add(i)
            result = {"design": i, "utility": float(U[algo.pos[i]])}
        else:
            assert kind == "recommend"
            rec = action["designs"]
            assert len(rec) == len(set(rec)) == 3 and set(rec) <= set(evals)
            recs.append(rec)
            if protocol == "alternating" or stage == 3:
                assert len(evals) == 60
                break
            assert len(evals) == stage * 20
            if cls is A.PilotEIUU and utility:
                assert not (set(rec) & utils)
            if utility:
                result = {"utilities": [{"design": i, "utility": float(U[algo.pos[i]])} for i in rec]}
                utils.update(rec)
            stage, phase = stage + 1, "evaluate"
        state = {"evaluations_remaining": 60 - len(evals), "utility_remaining": 6 - len(utils) if utility else 0,
                 "phase": phase, "stage": stage}
        fb = {"accepted": True, "state": state, "result": result}
    else:
        pytest.fail("synthetic episode failed to terminate")
    assert len(recs) == (3 if protocol == "multistage" else 1)
    if cls is A.PilotEIUU:
        assert all(p["W"].shape[1] == 9 for p in [algo._posterior()])
        if not utility:
            assert not algo.util and all(p["n_util"] == 0 for p in algo.diagnostics["posterior"])
        elif protocol == "alternating":
            assert len(utils) == 6
            kinds = [a["type"] for a in actions]
            first = kinds.index("utility")
            assert kinds[first + 1] == "utility"
        else:
            assert any(p["n_util"] >= 3 for p in algo.diagnostics["posterior"])
    return actions


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("protocol", ["alternating", "multistage"])
@pytest.mark.parametrize("cls,utility", [(A.PilotEIUU, True), (A.PilotEIUU, False),
                                         (A.PilotParEGO, True), (A.PilotRandom, True)])
def test_synthetic_smoke(numpy_gps, monkeypatch, cls, utility, protocol, seed):
    first = smoke(cls, protocol, seed, utility)
    assert first == smoke(cls, protocol, seed, utility)
    initial = [a["design"] for a in first if a["type"] == "evaluate"][:8]
    pub = public()
    assert initial == [pub["design_ids"][p] for p in stream(seed, T_INIT).permutation(83)[:8]]


@pytest.mark.parametrize("cls", [A.PilotEIUU, A.PilotParEGO])
def test_real_reference_gp_acquisition(cls, monkeypatch):
    algo, _ = initialised(cls, pub=public(n=11))
    assert A.fit_gp is reference_fit_gp
    fits = []

    def capture_fit(X, y, seed):
        gp = reference_fit_gp(X, y, seed)
        fits.append(gp)
        return gp

    monkeypatch.setattr(A, "fit_gp", capture_fit)
    # Test chunk shape and real reference numerics on tiny synthetic data.
    monkeypatch.setattr(A, "PREDICTION_CHUNK", 2)
    cand, values = algo.acquisition_values()
    assert len(cand) == 3 and values.shape == (3,) and np.isfinite(values).all()
    assert len(fits) == (9 if cls is A.PilotEIUU else 1)
    for gp in fits:
        mu, sd = gp.predict(algo.X[cand])
        assert mu.shape == sd.shape == (3,)
        assert np.isfinite(mu).all() and np.all(sd > 0)
    # Use exactly the same fitted models and draws; only chunk boundaries change.
    cached = iter(fits)
    monkeypatch.setattr(A, "fit_gp", lambda X, y, seed: next(cached))
    monkeypatch.setattr(A, "PREDICTION_CHUNK", 1024)
    algo._calls["mc"] = algo._calls["res"] = 0
    cand_full, values_full = algo.acquisition_values()
    np.testing.assert_array_equal(cand, cand_full)
    np.testing.assert_allclose(values, values_full, atol=1e-7, rtol=1e-7)
    assert len(algo.recommend_ids()) == 3
    # Compare the entire acquisition with original BoTorch marginal predictions,
    # holding the fitted models, weight samples and Sobol samples identical.
    if cls is A.PilotEIUU:
        m, s = algo._z_fixed()
        moments = [gp.predict(algo.X[cand]) for gp in fits]
        mu = (np.stack([v[0] for v in moments], axis=1) - m) / s
        sd = np.stack([v[1] for v in moments], axis=1) / s
        post = algo._posterior()
        W = pref.resample(post["W"], post["pi"], 8, float(stream(algo.seed, T_RESAMPLE, 1).random()))
        eps = A.sobol_normals(stream(algo.seed, A.T_MC, 1), d=9)
        Z = np.array([algo.z_of(algo.y[i]) for i in algo.evaluated])
        expected = pref.ei_uu(mu, sd, eps, W, pref.best_per_w(W, Z))
    else:
        _, _, Y = algo.evaluated_matrix()
        w = stream(algo.seed, A.T_WEIGHTS, 8).dirichlet(np.ones(9))
        s = chebyshev_scalarize(Y, w)
        acq = LogExpectedImprovement(fits[0].model, best_f=float(s.max()))
        with torch.no_grad():
            expected = acq(torch.as_tensor(algo.X[cand], dtype=torch.double).unsqueeze(-2)).numpy()
    np.testing.assert_allclose(values, expected, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("n,d", [(8, 7), (60, 13), (20, 256)])
def test_exact_diagonal_nine_predictors_arbitrary_features(n, d):
    rng = np.random.default_rng(121 + n)
    X = rng.normal(size=(n, d)) * 0.15 + 2.7
    # Repeated points are permitted and test observation-noise conditioning.
    X[-1] = X[0]
    Xtest = np.vstack([X[:3], rng.normal(size=(31, d)) * 0.23 + 2.6])
    Y = rng.normal(size=(n, 9)) * np.arange(1, 10) + np.arange(9) * 13
    Y[-1] = Y[0]  # Identical inputs have identical synthetic latent costs.
    Y[:, -1] = 7.5  # Standardize's constant-output convention
    train_d2 = cdist(X, X, metric="sqeuclidean")
    cross_d2 = cdist(X, Xtest, metric="sqeuclidean")
    for j in range(9):
        gp = reference_fit_gp(X, Y[:, j], 170 + j)
        # Vary all covariance/mean parameters explicitly after fitting to ensure
        # prediction reads fitted values, rather than reference defaults.
        with torch.no_grad():
            gp.model.mean_module.constant = -0.4 + j * 0.13
            gp.model.covar_module.base_kernel.lengthscale = 0.11 + j * 0.71
            gp.model.covar_module.outputscale = 0.3 + j * 0.57
            gp.model.likelihood.noise = 1e-6 if j % 2 else 0.004
        fast = A._DiagonalGP(gp, train_d2)
        mu, sd = fast.predict(cross_d2)
        expected_mu, expected_sd = gp.predict(Xtest)
        np.testing.assert_allclose(mu, expected_mu, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(sd, expected_sd, atol=1e-7, rtol=1e-7)
        assert fast.L.shape == (n, n) and mu.shape == sd.shape == (34,)
        # Partitioning the same distance array cannot change predictions.
        parts = [fast.predict(cross_d2[:, lo:lo + 11]) for lo in range(0, 34, 11)]
        np.testing.assert_allclose(mu, np.concatenate([p[0] for p in parts]), atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(sd, np.concatenate([p[1] for p in parts]), atol=1e-7, rtol=1e-7)


def test_dependency_boundary_and_exports():
    assert A.__all__ == ["PilotEIUU", "PilotParEGO", "PilotRandom"]
    tree = ast.parse(Path(A.__file__).read_text())
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    assert {n.split(".")[0] for n in imports} <= {"__future__", "itertools", "math", "time", "numpy", "scipy", "torch", "botorch", "methods"}
    assert all(not cls.PRIVILEGED for cls in CLASSES)
