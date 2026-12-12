"""§3.1 property GP."""
import numpy as np

from methods.gp import NOISE_VAR, fit_gp


def _data(n=25, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 29))
    for row in X:
        for lo, hi in ((0, 2), (2, 10), (10, 18), (18, 29)):
            row[rng.integers(lo, hi)] = 1.0
    y = X[:, :10] @ rng.normal(size=10) + 0.1 * rng.normal(size=n)
    return X, y


def test_fixed_noise_and_bounded_lengthscale():
    X, y = _data()
    gp = fit_gp(X, y, 0)
    h = gp.hyper
    assert abs(h["noise"] - NOISE_VAR) < 1e-12
    assert 0.1 <= h["lengthscale"] <= 10.0                      # docs/human/TASKS.md §3.1 (hard-coded on purpose)
    gp_model = fit_gp(X, y, 0).model
    c = gp_model.covar_module.base_kernel.raw_lengthscale_constraint
    assert abs(float(c.lower_bound) - 0.1) < 1e-6 and abs(float(c.upper_bound) - 10.0) < 1e-6


def test_interpolates_noiseless_data_with_small_uncertainty():
    X, y = _data()
    m, s = fit_gp(X, y, 0).predict(X)
    assert np.max(np.abs(m - y)) < 0.02 * y.std()
    assert np.max(s) < 0.05 * y.std()


def test_affine_equivariance_of_posterior():
    X, y = _data()
    Xq = _data(10, 5)[0]
    m1, s1 = fit_gp(X, y, 0).predict(Xq)
    m2, s2 = fit_gp(X, 1000.0 * y - 7.0, 0).predict(Xq)          # standardisation makes the fit scale-free
    np.testing.assert_allclose(m2, 1000.0 * m1 - 7.0, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(s2, 1000.0 * s1, rtol=1e-4, atol=1e-2)


def test_deterministic_fit():
    X, y = _data()
    a = fit_gp(X, y, 0).predict(X[:5])
    b = fit_gp(X, y, 0).predict(X[:5])
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
