"""Tests for SpectralPipeline, the cross-validation splits and component selection."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score

import herschel as hs
from herschel.models import PCA, PCR, PLS, PLSDA
from herschel.preprocessing import MSC, SNV, RegionSelect, SavitzkyGolay
from herschel.validation import (
    ContiguousBlocks,
    CVResult,
    Interleaved,
    LeaveOneOut,
    RandomSubsets,
    cross_validate_components,
    select_n_components,
)

WL = np.arange(1100.0, 1300.0, 2.0)  # 100 points


def nir_like(n=60, seed=0):
    rng = np.random.default_rng(seed)
    a = (WL - 1100) / 200
    bands = np.stack([np.exp(-((a - c) ** 2) / w) for c, w in [(0.2, 0.004), (0.5, 0.01),
                                                                 (0.75, 0.006)]])
    conc = rng.uniform(0, 1, (n, 3))
    X = conc @ bands
    X = rng.uniform(0.8, 1.2, (n, 1)) * X + rng.normal(0, 0.05, (n, 1))
    X += rng.normal(0, 2e-3, X.shape)
    return X, conc[:, 1] * 10


# ---------------------------------------------------------------- pipeline


def make_pipe(**kw):
    return hs.SpectralPipeline(
        steps=[("sg", SavitzkyGolay(9, 2, 1, edges="truncate")), ("snv", SNV()),
               ("region", RegionSelect([(1150, 1250)]))],
        model=PLS(4), axis=hs.Axis(WL), **kw)


def test_pipeline_equals_manual_chain():
    X, y = nir_like()
    pipe = make_pipe().fit(X, y)
    sg = SavitzkyGolay(9, 2, 1, edges="truncate").fit(X, axis=WL)
    X1 = sg.transform(X)
    X2 = SNV().fit_transform(X1)
    rs = RegionSelect([(1150, 1250)]).fit(X2, axis=sg.get_axis_out())
    X3 = rs.transform(X2)
    assert_allclose(pipe.predict(X), PLS(4).fit(X3, y).predict(X3), rtol=1e-12)
    assert_allclose(pipe.model_axis_.values, np.arange(1150.0, 1251.0, 2.0))


def test_pipeline_nested_params_and_clone():
    pipe = make_pipe()
    pipe.set_params(sg__window=11, model__n_components=3, confidence=(0.99,))
    assert pipe.get_params()["sg__window"] == 11
    assert pipe.get_params()["model__n_components"] == 3
    c = clone(pipe)
    assert c.get_params()["sg__window"] == 11 and c is not pipe
    with pytest.raises(ValueError, match="Invalid parameter"):
        pipe.set_params(nonsense__x=1)


def test_pipeline_diagnostics_flag_an_unusual_spectrum():
    X, y = nir_like()
    pipe = make_pipe().fit(X, y)
    odd = X[:3].copy()
    odd[0] += 0.3 * np.exp(-((WL - 1200) ** 2) / 20)  # a band the model has never seen
    d = pipe.diagnose(odd)
    assert d.outlier[0] and d.q_reduced[0] > 1
    assert set(d.t2_limit) == {0.95, 0.99} and d.t2_method == "f-new-observation"
    cal = pipe.diagnose_calibration()
    assert cal.t2_method == "beta-calibration"
    assert cal.t2_limit[0.95] < d.t2_limit[0.95]
    assert_allclose(cal.t2, pipe.diagnose(X).t2, rtol=1e-10)


def test_pipeline_model_types():
    X, y = nir_like()
    pca = hs.SpectralPipeline([("snv", SNV())], model=PCA(3)).fit(X)
    assert pca.transform(X).shape == (60, 3) and not hasattr(pca, "predict")
    labels = np.where(y > 5, "high", "low")
    da = hs.SpectralPipeline([("snv", SNV())], model=PLSDA(3)).fit(X, labels)
    assert set(da.classes_) == {"high", "low"} and da.score(X, labels) > 0.8


# ---------------------------------------------------------------- splitters


def test_contiguous_and_interleaved_folds():
    X = np.zeros((10, 1))
    tests = [t.tolist() for _, t in ContiguousBlocks(3).split(X)]
    assert tests == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    tests = [t.tolist() for _, t in Interleaved(3).split(X)]
    assert tests == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]


def test_contiguous_blocks_match_sklearn_kfold():
    X = np.zeros((23, 1))
    for (tr, te), (tr2, te2) in zip(ContiguousBlocks(5).split(X), KFold(5).split(X), strict=True):
        assert_array_equal(te, te2) and assert_array_equal(tr, tr2)


def test_groups_stay_together():
    X = np.zeros((12, 1))
    groups = np.repeat(["s3", "s1", "s2", "s4"], 3)  # replicate scans
    for splitter in (ContiguousBlocks(2), Interleaved(2), RandomSubsets(2, 3, seed=1),
                     LeaveOneOut()):
        for train, test in splitter.split(X, groups=groups):
            assert not set(groups[train]) & set(groups[test])
    folds = [t.tolist() for _, t in ContiguousBlocks(2).split(X, groups=groups)]
    assert folds == [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]


def test_random_subsets_are_seeded_partitions():
    X = np.zeros((17, 1))
    a = [t.tolist() for _, t in RandomSubsets(4, 2, seed=5).split(X)]
    b = [t.tolist() for _, t in RandomSubsets(4, 2, seed=5).split(X)]
    assert a == b and len(a) == 8
    for r in range(2):
        assert sorted(i for fold in a[4 * r: 4 * r + 4] for i in fold) == list(range(17))


def test_splitters_work_in_sklearn():
    X, y = nir_like()
    s = cross_val_score(PLS(3), X, y, cv=Interleaved(5))
    assert s.shape == (5,)


# ---------------------------------------------------------------- cross-validation


def test_rmsecv_matches_sklearn_cross_val_predict():
    X, y = nir_like()
    res = cross_validate_components(PLS(6), X, y, cv=ContiguousBlocks(5))
    for a in range(1, 7):
        yhat = cross_val_predict(PLSRegression(a, scale=False), X, y, cv=KFold(5)).ravel()
        assert_allclose(res.rmsecv[a - 1, 0], np.sqrt(np.mean((yhat - y) ** 2)), rtol=1e-8)


def test_cv_refits_preprocessing_in_every_fold():
    X, y = nir_like()
    pipe = hs.SpectralPipeline([("msc", MSC())], model=PLS(3))
    res = cross_validate_components(pipe, X, y, cv=ContiguousBlocks(4))
    manual = np.empty(60)
    for train, test in ContiguousBlocks(4).split(X):
        msc = MSC().fit(X[train])
        manual[test] = PLS(3).fit(msc.transform(X[train]), y[train]).predict(msc.transform(X[test]))
    assert_allclose(res.predictions[0, :, 2, 0], manual, rtol=1e-10)


def test_repeated_random_subsets_average_press():
    X, y = nir_like()
    res = cross_validate_components(PLS(3), X, y, cv=RandomSubsets(5, n_repeats=3, seed=2))
    per_rep = [((res.predictions[r, :, :, 0] - y[:, None]) ** 2).sum(0) for r in range(3)]
    assert_allclose(res.press[:, 0], np.mean(per_rep, axis=0))
    assert res.fold_mse.shape == (15, 3, 1)


# ---------------------------------------------------------------- selection


def fake_result(press, fold_spread=0.0, n=50):
    press = np.asarray(press, float)[:, None]
    A = press.shape[0]
    rng = np.random.default_rng(0)
    folds = press[None, :, :] / n * (1 + fold_spread * rng.normal(size=(10, 1, 1)))
    return CVResult(np.arange(1, A + 1), press, np.sqrt(press / n), np.zeros_like(press),
                    1 - press, np.array([1.0]), np.zeros((1, n, A, 1)), folds,
                    np.zeros((n, 1)), "fake")


def test_selection_rules_on_a_known_curve():
    press = [100, 40, 20, 19.5, 19.0, 19.2, 25]
    r = fake_result(press, fold_spread=0.3)
    assert select_n_components(r, "min") == 5
    assert select_n_components(r, "first-local-min") == 5
    assert select_n_components(r, "haaland-thomas") == 3  # 20/19 < F(0.75; 50, 50) ≈ 1.21
    assert select_n_components(r, "onesigma") <= 5


def test_selection_on_real_cv():
    X, y = nir_like()
    res = cross_validate_components(PLS(10), X, y, cv=ContiguousBlocks(10))
    for rule in ("onesigma", "min", "first-local-min", "haaland-thomas", "randomization"):
        a = select_n_components(res, rule)
        assert 1 <= a <= 10
    assert select_n_components(res, "onesigma") <= select_n_components(res, "min")


# ---------------------------------------------------------------- metrics


def test_rmsec_and_sec_differ_only_by_their_divisor():
    from herschel import metrics

    X, y = nir_like()
    yhat = PLS(4).fit(X, y).predict(X)
    n = y.size
    assert_allclose(metrics.sec(y, yhat, 4), metrics.rmsec(y, yhat) * np.sqrt(n / (n - 5)))
    with pytest.raises(ValueError, match="n > A"):
        metrics.sec(y[:5], yhat[:5], 4)


@pytest.mark.parametrize("model", [PLS(3), PCR(3), PCA(3), PLSDA(3)], ids=str)
def test_a_fold_fit_gives_the_same_model_as_a_full_fit(model):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 4)) @ rng.normal(size=(4, 30)) + 0.05 * rng.normal(size=(40, 30))
    y = np.repeat(["a", "b"], 20) if isinstance(model, PLSDA) else X[:, 0]
    pipe = hs.SpectralPipeline([("snv", SNV())], model=model)
    full, fold = clone(pipe).fit(X, y), clone(pipe)._fit_fold(X, y)
    Xp = full.preprocess(X)
    np.testing.assert_array_equal(fold.preprocess(X), Xp)
    for name in ("scores", "hotelling_t2", "q_residuals"):
        np.testing.assert_array_equal(getattr(fold.model_, name)(Xp),
                                      getattr(full.model_, name)(Xp))
    if not isinstance(model, PCA):
        np.testing.assert_array_equal(fold.predict(X), full.predict(X))
