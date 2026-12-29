"""scikit-learn's own estimator checks, run on every Herschel estimator.

Parameters are chosen so the estimators accept the small arrays the checks use; defaults are
exercised in the other test files. The few checks a method cannot pass by definition are listed
in EXPECTED_FAILURES, each with its reason, and recorded in docs/decisions.md (D-011).
"""

from sklearn.utils.estimator_checks import parametrize_with_checks

from herschel import SpectralPipeline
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

ESTIMATORS = [
    MeanCenter(),
    Autoscale(),
    SNV(),
    MSC(),
    Detrend(order=1),
    SavitzkyGolay(window=3, polyorder=1),
    SavitzkyGolay(window=3, polyorder=2, deriv=1, edges="mirror"),
    RegionSelect(),
    RegionSelect(regions=[(0, 1)]),
    PCA(),
    PCA(n_components=1, algorithm="nipals"),
    PLS(),
    PLS(n_components=1, algorithm="simpls", scale_y=True),
    PCR(),
    PLSDA(),
    PLSDA(algorithm="simpls"),
    SpectralPipeline(),
    # One component: some checks use 2-column data, and SNV leaves those with rank 1.
    SpectralPipeline(steps=[("snv", SNV())], model=PLS(1)),
    SpectralPipeline(steps=[("centre", MeanCenter())], model=PCA(2)),
    SpectralPipeline(model=PLSDA(2)),
]

_TWO_COLUMNS = "the check uses 2-column data; Savitzky-Golay needs at least `window` (3) points"
_CONSTANT_REF = (
    "the check standardises the columns first, so the mean spectrum, MSC's reference, is constant "
    "and the correction is undefined"
)

_PCR_UNSUPERVISED = (
    "the check's data have 10 independent variables and one informative one; PCR's two components "
    "are chosen without looking at y, so they need not include it (a property of PCR, not a defect)"
)

EXPECTED_FAILURES = {
    "SavitzkyGolay": {
        "check_estimators_overwrite_params": _TWO_COLUMNS,
        "check_estimators_fit_returns_self": _TWO_COLUMNS,
        "check_readonly_memmap_input": _TWO_COLUMNS,
        "check_fit_idempotent": _TWO_COLUMNS,
        "check_fit_check_is_fitted": _TWO_COLUMNS,
        "check_n_features_in": _TWO_COLUMNS,
    },
    "MSC": {
        "check_transformer_general": _CONSTANT_REF,
        "check_transformer_data_not_an_array": _CONSTANT_REF,
        "check_transformer_preserve_dtypes": _CONSTANT_REF,
    },
    "PCR": {
        "check_regressors_train": _PCR_UNSUPERVISED,
    },
}


def _expected_failures(estimator):
    return EXPECTED_FAILURES.get(type(estimator).__name__, {})


@parametrize_with_checks(ESTIMATORS, expected_failed_checks=_expected_failures)
def test_sklearn_compatible(estimator, check):
    check(estimator)
