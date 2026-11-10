"""Model files: round trips through the runtime, integrity, versioning and every error code."""

import json
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

import herschel as hs
from herschel._format import DIGEST_END, DIGEST_START, ModelFileError, seal
from herschel.models import PCA, PCR, PLS, PLSDA
from herschel.preprocessing import (
    MSC,
    SNV,
    Autoscale,
    Detrend,
    MeanCenter,
    RegionSelect,
    SavitzkyGolay,
)
from herschel.runtime import loads

WL = np.arange(1100.0, 1400.0, 2.0)  # 150 points


def data(n=50, m=1, seed=0):
    rng = np.random.default_rng(seed)
    a = (WL - 1100) / 300
    bands = np.stack([np.exp(-((a - c) ** 2) / w) for c, w in [(0.2, 0.004), (0.5, 0.01),
                                                                 (0.8, 0.006)]])
    conc = rng.uniform(0, 1, (n, 3))
    X = rng.uniform(0.8, 1.2, (n, 1)) * (conc @ bands) + rng.normal(0, 0.05, (n, 1))
    X += rng.normal(0, 2e-3, X.shape)
    Y = conc[:, :m] * 10
    return X, (Y[:, 0] if m == 1 else Y)


def close(a, b):
    """Decision T-1: rtol 1e-9, atol 1e-12 of the quantity's largest magnitude."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert_allclose(a, b, rtol=1e-9, atol=1e-12 * max(np.abs(b).max(), 1e-300))


PIPELINES = {
    "pls_sg_snv_region": (
        lambda: hs.SpectralPipeline(
            [("sg", SavitzkyGolay(15, 2, 1)), ("snv", SNV()),
             ("region", RegionSelect([(1150, 1250), (1300, 1350)]))],
            model=PLS(5), axis=hs.Axis(WL)), 1),
    "pls2_msc_autoscale_simpls": (
        lambda: hs.SpectralPipeline([("msc", MSC()), ("scale", Autoscale())],
                                    model=PLS(4, algorithm="simpls", scale_y=True),
                                    axis=hs.Axis(WL)), 3),
    "pca_detrend_center": (
        lambda: hs.SpectralPipeline([("detrend", Detrend(2)), ("centre", MeanCenter())],
                                    model=PCA(4), axis=hs.Axis(WL)), 0),
    "pcr_sg_mirror_truncate": (
        lambda: hs.SpectralPipeline(
            [("sg", SavitzkyGolay(11, 3, 2, edges="mirror")),
             ("sg2", SavitzkyGolay(5, 1, edges="truncate"))],
            model=PCR(3), axis=hs.Axis(WL)), 1),
}


def fit(name):
    make, m = PIPELINES[name]
    X, y = data(m=max(m, 1))
    pipe = make()
    pipe.fit(X) if m == 0 else pipe.fit(X, y)
    return pipe, X


@pytest.mark.parametrize("name", list(PIPELINES))
def test_round_trip_matches_the_authoring_pipeline(name):
    pipe, _ = fit(name)
    model = loads(hs.dumps_model(pipe))
    Xnew, _ = data(n=20, seed=9)
    r = model.apply(Xnew, axis=WL)
    d = pipe.diagnose(Xnew)
    close(r.scores, d.scores)
    close(r.t2, d.t2)
    close(r.q, d.q)
    close(r.leverage, d.leverage)
    assert r.t2_limit == pipe.t2_limit_ and r.q_limit == pipe.q_limit_
    if hasattr(pipe, "predict"):
        pred = pipe.predict(Xnew)
        close(r.predictions, pred.reshape(r.predictions.shape))
    else:
        assert r.predictions is None


def test_plsda_round_trip_with_string_labels():
    X, y = data()
    labels = np.array(["low", "mid", "high"])[np.digitize(y, [3.3, 6.6])]
    pipe = hs.SpectralPipeline([("snv", SNV())], model=PLSDA(4), axis=WL).fit(X, labels)
    r = loads(hs.dumps_model(pipe)).apply(X, axis=WL)
    assert list(r.classes) == list(pipe.predict(X))
    close(r.predictions, pipe.model_.pls_.predict(pipe.preprocess(X)))


def test_constant_spectra_agree_between_authoring_and_runtime():
    X, y = data()
    for step in (SNV(), MSC()):
        pipe = hs.SpectralPipeline([("s", step)], model=PLS(3), axis=WL).fit(X, y)
        odd = X[:2].copy()
        odd[1] = 0.7
        with pytest.warns(UserWarning, match="Constant"):
            expected = pipe.predict(odd)
        r = loads(hs.dumps_model(pipe)).apply(odd, axis=WL)
        close(r.predictions[:, 0], expected)


def test_files_are_reproducible_and_self_describing():
    pipe, _ = fit("pls_sg_snv_region")
    kw = {"model_id": "00000000-0000-4000-8000-000000000000", "created": "2026-11-10T00:00:00Z",
          "metadata": {"name": "test", "responses": [{"name": "fat", "unit": "%"}]}}
    a, b = hs.dumps_model(pipe, **kw), hs.dumps_model(pipe, **kw)
    assert a == b and a.startswith(b'{"sha256":"')
    m = loads(a)
    assert m.responses == ["fat"] and m.sha256 == a[DIGEST_START:DIGEST_END].decode()
    assert m.axis_unit == "nm" and m.n_points == 150 and m.type == "pls"


def test_save_and_load(tmp_path):
    pipe, X = fit("pca_detrend_center")
    digest = hs.save_model(pipe, tmp_path / "m.herschel")
    m = hs.runtime.load(tmp_path / "m.herschel")
    assert m.sha256 == digest
    close(m.apply(X, axis=WL).t2, pipe.diagnose(X).t2)


def test_runtime_needs_numpy_only():
    code = ("import sys, herschel.runtime; "
            "sys.exit(int(any(m in sys.modules for m in ('scipy', 'sklearn'))))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ---------------------------------------------------------------- errors


def body_of(data):
    doc = json.loads(data)
    del doc["sha256"]
    return doc


@pytest.fixture(scope="module")
def good():
    pipe, _ = fit("pls_sg_snv_region")
    return hs.dumps_model(pipe)


def code_of(data_or_call):
    with pytest.raises(ModelFileError) as e:
        data_or_call() if callable(data_or_call) else loads(data_or_call)
    return e.value.code


def test_tampering_is_detected(good):
    i = good.index(b'"data": "') + 20
    bad = good[:i] + bytes([good[i] ^ 1]) + good[i + 1:]
    assert code_of(bad) == "HASH_MISMATCH"
    assert code_of(good.replace(b"\n", b"\r\n")) == "HASH_MISMATCH"


def test_prefix_and_json_problems_are_malformed(good):
    assert code_of(b"\xef\xbb\xbf" + good) == "MALFORMED"
    assert code_of(b'{"sha256": "' + good[11:]) == "MALFORMED"
    doc = body_of(good)
    assert code_of(seal(doc)[:-20] + b" " * 20) in ("MALFORMED", "HASH_MISMATCH")
    doc["model"]["rotations"]["shape"] = [1, 1]
    assert code_of(seal(doc)) == "MALFORMED"


def test_versions(good):
    doc = body_of(good)
    doc["format_version"] = "2.0"
    assert code_of(seal(doc)) == "UNSUPPORTED_VERSION"
    doc["format_version"] = "1.7"
    doc["new_top_level_member"] = {"ignored": True}
    doc["metadata"]["anything"] = [1, 2]
    loads(seal(doc))  # newer minor versions and unknown metadata are accepted


def test_unknown_types_and_members(good):
    doc = body_of(good)
    doc["steps"][0]["type"] = "wavelet"
    assert code_of(seal(doc)) == "UNKNOWN_TYPE"
    doc = body_of(good)
    doc["model"]["type"] = "svm"
    assert code_of(seal(doc)) == "UNKNOWN_TYPE"
    doc = body_of(good)
    doc["model"]["calibrated_offset"] = 1.0
    assert code_of(seal(doc)) == "UNKNOWN_MEMBER"


def test_input_errors(good):
    m = loads(good)
    X, _ = data(n=3)
    assert code_of(lambda: m.apply(X)) == "AXIS_MISMATCH"
    assert code_of(lambda: m.apply(X, axis=WL + 0.01)) == "AXIS_MISMATCH"
    assert code_of(lambda: m.apply(X[:, :-1], axis=WL[:-1])) == "SHAPE_MISMATCH"
    bad = X.copy()
    bad[1, 4] = np.nan
    assert code_of(lambda: m.apply(bad, axis=WL)) == "NON_FINITE_INPUT"
    m.apply(X, check_axis=False)  # explicit opt-out checks the length only


def test_degenerate_msc_spectrum():
    ref = np.array([0.0, 1.0, 2.0, 3.0])
    X = np.vstack([ref + 1, 2 * ref - 1, ref * 0.5, ref + 0.2])
    pipe = hs.SpectralPipeline([("msc", MSC(reference=ref))], model=PCA(1)).fit(X)
    m = loads(hs.dumps_model(pipe))
    assert code_of(lambda: m.apply([[1.0, -1.0, -1.0, 1.0]], check_axis=False)) == \
        "DEGENERATE_SPECTRUM"


# ---------------------------------------------------------------- cross-validated limits


def test_cv_limit_is_the_conformal_order_statistic():
    from herschel.diagnostics import cv_limit

    v = np.arange(1.0, 20.0)  # 19 values: k = ceil(0.95 * 20) = 19
    assert cv_limit(v[::-1], 0.95) == 19.0
    assert cv_limit(np.arange(1.0, 40.0), 0.95) == 38.0  # k = ceil(0.95 * 40) = 38
    with pytest.warns(UserWarning, match="too few"):
        assert cv_limit(np.arange(1.0, 11.0), 0.95) == 10.0


def test_cv_limits_fit_store_and_round_trip():
    from herschel.diagnostics import cv_limit
    from herschel.validation import ContiguousBlocks

    X, y = data()
    pipe = hs.SpectralPipeline([("snv", SNV())], model=PLS(3), axis=WL,
                               limits_cv=ContiguousBlocks(5)).fit(X, y)
    assert pipe.cv_t2_.shape == (50,) and pipe.cv_q_.shape == (50,)
    assert pipe.cv_q_limit_[0.95] == cv_limit(pipe.cv_q_, 0.95)
    # Each cross-validated value comes from a model fitted without that spectrum.
    for train, test in ContiguousBlocks(5).split(X):
        fold = hs.SpectralPipeline([("snv", SNV())], model=PLS(3), axis=WL).fit(X[train], y[train])
        close(pipe.cv_q_[test], fold.diagnose(X[test]).q)
        break
    d = pipe.diagnose(X[:5], limits="cross-validated")
    assert d.limits == "cross-validated" and d.q_limit == pipe.cv_q_limit_
    m = loads(hs.dumps_model(pipe))
    assert list(m.limit_sets) == ["theoretical", "cross-validated"]
    assert m.default_limits == "theoretical" and m.q_limit == pipe.q_limit_
    r = m.apply(X[:5], axis=WL)
    assert r.limit_sets["cross-validated"]["q"] == pipe.cv_q_limit_
    assert (r.outlier(limits="cross-validated") == d.outlier).all()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cv_limits_hold_their_coverage_on_gaussian_data():
    from herschel.validation import ContiguousBlocks

    rng = np.random.default_rng(3)
    sd = np.array([5.0, 3.0, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1])
    exceed, reps = 0, 200
    for _ in range(reps):
        X = rng.normal(size=(41, 8)) * sd
        pipe = hs.SpectralPipeline(model=PCA(2), limits_cv=ContiguousBlocks(10)).fit(X[:40])
        exceed += pipe.diagnose(X[40:], limits="cross-validated").q[0] > pipe.cv_q_limit_[0.95]
    assert exceed / reps < 0.09  # nominal 5 %; a conformal limit is conservative
