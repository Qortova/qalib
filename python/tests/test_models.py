"""Correctness tests for PCA, PLS, PCR, PLS-DA and their diagnostics.

Three kinds of test: exact identities from the literature, black-box comparisons with
scikit-learn where conventions coincide, and Monte Carlo checks that the confidence limits have
the stated coverage.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA as SkPCA

from herschel.diagnostics import cv_limit, q_limit, t2_limit
from herschel.models import PCA, PCR, PLS, PLSDA

RNG = np.random.default_rng(1800)


def regression_data(n=40, p=30, m=1, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(n, 4))
    X = L @ rng.normal(size=(4, p)) + noise * rng.normal(size=(n, p))
    Y = L @ rng.normal(size=(4, m)) + noise * rng.normal(size=(n, m))
    return X, (Y[:, 0] if m == 1 else Y)


def align(A, B):
    """Flip the columns of A to match the signs of B."""
    return A * np.sign((A * B).sum(axis=0))


# ---------------------------------------------------------------- PCA


@pytest.mark.parametrize("algorithm", ["svd", "nipals"])
def test_pca_matches_sklearn(algorithm):
    X, _ = regression_data()
    ours = PCA(5, algorithm=algorithm).fit(X)
    ref = SkPCA(5, svd_solver="full").fit(X)
    assert_allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-9)
    assert_allclose(align(ours.x_loadings_, ref.components_.T), ref.components_.T, atol=1e-8)
    assert_allclose(align(ours.transform(X), ref.transform(X)), ref.transform(X), atol=1e-8)


def test_pca_sign_convention():
    X, _ = regression_data()
    P = PCA(5).fit(X).x_loadings_
    idx = np.argmax(np.abs(P), axis=0)
    assert np.all(P[idx, np.arange(5)] > 0)


def test_pca_q_is_the_orthogonal_remainder():
    X, _ = regression_data()
    m = PCA(3).fit(X)
    Xc = X - m.x_mean_
    T = m.transform(X)
    assert_allclose(m.q_residuals(X), (Xc**2).sum(1) - (T**2).sum(1), rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------- PLS and PCR


@pytest.mark.parametrize("m", [1, 3])
def test_pls_nipals_matches_sklearn(m):
    X, Y = regression_data(m=m)
    ours = PLS(4).fit(X, Y)
    ref = PLSRegression(4, scale=False, tol=1e-14, max_iter=1000).fit(X, Y)
    assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-8, atol=1e-10)
    assert_allclose(ours.coef_, ref.coef_, rtol=1e-7, atol=1e-10)


def test_pls1_nipals_equals_simpls():
    X, y = regression_data()
    a = PLS(6, algorithm="nipals").fit(X, y)
    b = PLS(6, algorithm="simpls").fit(X, y)
    # Components 5 and 6 fit noise, so the coefficients are ill-conditioned: compare them on the
    # scale of the coefficient vector, not element by element.
    assert_allclose(a.coef_, b.coef_, atol=1e-9 * np.abs(b.coef_).max())
    assert_allclose(a.predict(X), b.predict(X), rtol=1e-9, atol=1e-9 * y.std())
    assert_allclose(a.hotelling_t2(X), b.hotelling_t2(X), rtol=1e-9)
    assert_allclose(a.q_residuals(X), b.q_residuals(X), rtol=1e-9)


@pytest.mark.parametrize("cls", [PLS, PCR])
def test_predict_components_matches_separate_fits(cls):
    X, Y = regression_data(m=2)
    full = cls(5).fit(X, Y).predict_components(X)
    for a in range(1, 6):
        assert_allclose(full[:, a - 1, :], cls(a).fit(X, Y).predict(X), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("cls", [PLS, PCR])
def test_full_rank_equals_least_squares(cls):
    X, y = regression_data(n=50, p=8)
    model = cls(8).fit(X, y)
    Xa = np.column_stack([np.ones(50), X])
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    assert_allclose(model.predict(X), Xa @ beta, rtol=1e-9, atol=1e-10)


def test_scale_y_does_not_change_pls1_predictions():
    X, y = regression_data()
    assert_allclose(PLS(4, scale_y=True).fit(X, y).predict(X),
                    PLS(4).fit(X, y).predict(X), rtol=1e-10)


def test_pcr_with_all_components_is_ols_on_the_check_data():
    # Supports the expected failure of check_regressors_train for PCR() (D-011).
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import StandardScaler

    X, y = make_regression(200, 10, n_informative=1, bias=5.0, noise=20, random_state=42)
    X = StandardScaler().fit_transform(X)
    assert PCR(2).fit(X, y).score(X, y) < 0.5 < PCR(10).fit(X, y).score(X, y)


def test_no_covariance_left_falls_back_to_x_residual():
    X = np.array([[3, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 1], [0, 3], [1, 0], [2, 0],
                  [4, 4], [2, 3], [3, 2]], float)
    y = np.array([1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2], float)
    for algorithm in ("nipals", "simpls"):
        with pytest.warns(UserWarning, match="no covariance"):
            m2 = PLS(2, algorithm=algorithm).fit(X, y)
        m1 = PLS(1, algorithm=algorithm).fit(X, y)
        assert_allclose(m2.predict(X), m1.predict(X), atol=1e-12)
        assert abs(m2.x_scores_[:, 0] @ m2.x_scores_[:, 1]) < 1e-10


# ---------------------------------------------------------------- diagnostics identities


@pytest.mark.parametrize("model", [PCA(4), PLS(4), PLS(4, algorithm="simpls"), PCR(4)])
def test_calibration_t2_sums_to_a_times_n_minus_1(model):
    X, y = regression_data()
    model.fit(X) if isinstance(model, PCA) else model.fit(X, y)
    assert_allclose(model.hotelling_t2(X).sum(), 4 * (X.shape[0] - 1), rtol=1e-10)
    assert_allclose(model.t2_calibration_, model.hotelling_t2(X), rtol=1e-12)
    assert_allclose(model.q_calibration_, model.q_residuals(X), rtol=1e-10, atol=1e-14)


def test_leverage_is_the_hat_matrix_diagonal():
    X, y = regression_data()
    m = PLS(3).fit(X, y)
    T = np.column_stack([np.ones(X.shape[0]), m.scores(X)])
    H = T @ np.linalg.solve(T.T @ T, T.T)
    assert_allclose(m.leverage(X), np.diag(H), rtol=1e-9)


def test_vip_squares_sum_to_number_of_variables():
    X, Y = regression_data(m=2)
    for algorithm in ("nipals", "simpls"):
        v = PLS(4, algorithm=algorithm).fit(X, Y).vip()
        assert_allclose((v**2).sum(), X.shape[1], rtol=1e-10)


def test_t2_limit_forms_are_related_exactly():
    n, A = 50, 4
    f = t2_limit(n, A, 0.95, "f")
    assert_allclose(t2_limit(n, A, 0.95, "f-new-observation"), f * (n + 1) / n, rtol=1e-12)
    assert t2_limit(n, A, 0.95, "beta-calibration") < f
    assert_allclose(t2_limit(100000, A, 0.95, "f"), t2_limit(100000, A, 0.95, "chi2"), rtol=1e-3)


# ---------------------------------------------------------------- coverage (Monte Carlo)


def test_t2_new_observation_limit_has_its_coverage():
    # Gaussian data with a known covariance; T² of a new observation from a 2-component PCA
    # exceeds the 95 % new-observation limit in 5 % of repetitions (Tracy, Young & Mason 1992).
    rng = np.random.default_rng(7)
    n, A, reps = 25, 2, 4000
    sd = np.array([5.0, 3.0, 0.3, 0.2, 0.1])
    lim = t2_limit(n, A, 0.95, "f-new-observation")
    exceed = 0
    for _ in range(reps):
        X = rng.normal(size=(n + 1, 5)) * sd
        m = PCA(A).fit(X[:n])
        exceed += m.hotelling_t2(X[n:])[0] > lim
    assert 0.04 < exceed / reps < 0.06


def test_q_limit_jackson_mudholkar_has_its_coverage():
    rng = np.random.default_rng(11)
    n, p, A = 400, 12, 3
    sd = np.concatenate([[6.0, 4.0, 3.0], np.linspace(1.0, 0.2, p - A)])
    X = rng.normal(size=(n, p)) * sd
    m = PCA(A).fit(X)
    new = rng.normal(size=(20000, p)) * sd
    for method in ("jackson-mudholkar", "box-eigenvalues", "box"):
        rate = (m.q_residuals(new) > m.q_limit(0.95, method)).mean()
        assert 0.035 < rate < 0.065, (method, rate)


def test_q_limit_falls_back_to_box_when_jackson_mudholkar_is_undefined():
    lam = np.concatenate([[1.0], np.full(700, 0.001)])  # h0 < 0
    with pytest.warns(UserWarning, match="Box"):
        limit, used = q_limit(lam, None, 0.95)
    assert used == "box-eigenvalues"
    assert limit == q_limit(lam, None, 0.95, "box-eigenvalues")[0]


def test_box_eigenvalues_matches_the_exact_quantile_of_a_weighted_chi_square():
    # Q of a new Gaussian observation is sum(λ_j z_j²); Box's approximation from the
    # eigenvalues should be close to its exact 95 % quantile. Measured: 1.8 % low on this extreme
    # spectrum (one large eigenvalue, 700 tiny ones), where Jackson-Mudholkar is undefined.
    rng = np.random.default_rng(5)
    lam = np.concatenate([[1.0], np.full(700, 0.001)])
    q = (lam * rng.chisquare(1, (100000, lam.size))).sum(axis=1)
    exact = np.quantile(q, 0.95)
    assert abs(q_limit(lam, None, 0.95, "box-eigenvalues")[0] / exact - 1) < 0.025


# ---------------------------------------------------------------- PLS-DA


@pytest.mark.parametrize("k", [2, 3])
def test_plsda_separates_classes(k):
    rng = np.random.default_rng(3)
    centres = rng.normal(scale=5, size=(k, 20))
    y = np.repeat(np.arange(k), 15)
    X = centres[y] + rng.normal(size=(15 * k, 20))
    labels = np.array(["a", "b", "c"])[y]
    m = PLSDA(k).fit(X, labels)
    assert (m.predict(X) == labels).all()
    if k == 2:
        assert m.decision_function(X).shape == (30,)


def test_estimators_warn_only_when_expected():
    X, y = regression_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PLS(5).fit(X, y)
        PCA(5).fit(X)


# ---------------------------------------------------------------- limits of the data


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("model", [PCA(5), PCA(5, algorithm="nipals"), PCR(5), PLS(5),
                                   PLS(5, algorithm="simpls")], ids=str)
def test_more_components_than_the_rank_is_an_error(model, scale):
    # Component 4 of rank-3 data is rounding error: its T² would be meaningless.
    rng = np.random.default_rng(0)
    X = scale * rng.normal(size=(40, 3)) @ rng.normal(size=(3, 60))
    y = X[:, 0] / scale + rng.normal(size=40)
    model = clone(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="rank 3"):
            model.fit(X, y)
        model.set_params(n_components=3).fit(X, y)


@pytest.mark.parametrize("shape", [(60, 25), (25, 60)])
@pytest.mark.parametrize("model", [PCA(3), PLS(3)], ids=str)
def test_residual_eigenvalues_are_those_of_the_residual_covariance(model, shape):
    X, y = regression_data(*shape)
    model.fit(X, y)
    Xc = X - X.mean(axis=0)
    E = Xc - Xc @ model.x_rotations_ @ model.x_loadings_.T
    sv = np.linalg.svd(E, compute_uv=False)
    lam = sv**2 / (len(X) - 1)
    k = len(model.residual_eigenvalues_)  # PCA leaves out the zeros of its own components
    assert_allclose(model.residual_eigenvalues_, lam[:k], atol=1e-13 * lam[0])
    assert np.all(lam[k:] < 1e-13 * lam[0])


def test_vip_of_a_model_that_explains_nothing_is_an_error():
    X, _ = regression_data()
    with pytest.warns(UserWarning, match="no covariance"):
        m = PLS(2).fit(X, np.full(len(X), 7.0))
    with pytest.raises(ValueError, match="VIP is undefined"):
        m.vip()


@pytest.mark.parametrize(("confidence", "n", "k"), [(0.95, 19, 19), (0.95, 99, 95), (0.55, 99, 55),
                                                    (0.99, 199, 198), (0.95, 100, 96)])
def test_cv_limit_takes_the_exact_order_statistic(confidence, n, k):
    assert cv_limit(np.arange(1, n + 1), confidence) == k
