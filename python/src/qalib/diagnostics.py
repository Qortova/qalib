"""Confidence limits for Hotelling's T² and Q residuals.

References
----------
Tracy ND, Young JC, Mason RL (1992) Multivariate control charts for individual observations.
J Quality Technology 24:88-95.
Jackson JE, Mudholkar GS (1979) Control procedures for residuals associated with principal
component analysis. Technometrics 21:341-349.
Box GEP (1954) Some theorems on quadratic forms applied in the study of analysis of variance
problems, I. Ann Math Stat 25:290-302.
Nomikos P, MacGregor JF (1995) Multivariate SPC charts for monitoring batch processes.
Technometrics 37:41-59.
Vovk V, Gammerman A, Shafer G (2005) Algorithmic Learning in a Random World. Springer.
Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L (2018) Distribution-free predictive
inference for regression. J Am Stat Assoc 113:1094-1111.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

T2_METHODS = ("f-new-observation", "beta-calibration", "f", "chi2")
Q_METHODS = ("jackson-mudholkar", "box-eigenvalues", "box")


def _check_confidence(confidence: float) -> float:
    c = float(confidence)
    if not 0.0 < c < 1.0:
        raise ValueError(f"confidence must be between 0 and 1; got {confidence!r}.")
    return c


def t2_limit(n: int, n_components: int, confidence: float = 0.95,
             method: str = "f-new-observation") -> float:
    """Upper confidence limit of Hotelling's T² for a model with ``n_components`` (decision C-9).

    Parameters
    ----------
    n : int
        Number of calibration samples.
    n_components : int
        Number of components A.
    method : str
        "f-new-observation": ``A(n²-1)/(n(n-A)) · F(c; A, n-A)``, for a spectrum that was not in
        the calibration set (Tracy, Young & Mason 1992). The default, and what model files store.
        "beta-calibration": ``((n-1)²/n) · Beta(c; A/2, (n-A-1)/2)``, for the calibration samples
        themselves (same paper).
        "f": ``A(n-1)/(n-A) · F(c; A, n-A)``, the form most software uses.
        "chi2": ``χ²(c; A)``, the large-sample limit.
    """
    c = _check_confidence(confidence)
    A = int(n_components)
    if method == "chi2":
        return float(stats.chi2.ppf(c, A))
    if method in ("f-new-observation", "f"):
        if n - A < 1:
            raise ValueError(f"The F-based T² limit needs n > A; got n = {n}, A = {A}.")
        f = stats.f.ppf(c, A, n - A)
        if method == "f":
            return float(A * (n - 1) / (n - A) * f)
        return float(A * (n * n - 1) / (n * (n - A)) * f)
    if method == "beta-calibration":
        if n - A - 1 <= 0:
            raise ValueError(f"The Beta-based T² limit needs n > A + 1; got n = {n}, A = {A}.")
        return float((n - 1) ** 2 / n * stats.beta.ppf(c, A / 2, (n - A - 1) / 2))
    raise ValueError(f"Unknown T² limit method {method!r}; expected one of {T2_METHODS}.")


def q_limit(residual_eigenvalues=None, q_calibration=None, confidence: float = 0.95,
            method: str = "jackson-mudholkar"):
    """Upper confidence limit of Q (decision C-10).

    Parameters
    ----------
    residual_eigenvalues : array-like
        Eigenvalues of the covariance of the calibration residuals (divisor n - 1), needed for
        "jackson-mudholkar" and "box-eigenvalues".
    q_calibration : array-like
        Q values of the calibration samples, needed for "box".
    method : str
        "jackson-mudholkar": the normal approximation of Jackson & Mudholkar (1979).
        "box-eigenvalues": Box's (1954) scaled χ², ``g·χ²(c; h)`` with ``g = θ2/θ1`` and
        ``h = θ1²/θ2`` from the residual eigenvalues (``θk = Σ λ^k``).
        "box": the same scaled χ² with its two moments estimated from the calibration Q values,
        ``g = var/(2·mean)`` and ``h = 2·mean²/var`` (Nomikos & MacGregor 1995).

    Returns
    -------
    limit : float
    method_used : str
        Jackson-Mudholkar's approximation needs ``h0 > 0``. When it is not, "box-eigenvalues" is
        used instead, with a warning, and reported here (decision D-013).
    """
    c = _check_confidence(confidence)
    if method in ("jackson-mudholkar", "box-eigenvalues"):
        lam = np.asarray(residual_eigenvalues, dtype=np.float64)
        lam = lam[lam > 0]
        if lam.size == 0:
            return 0.0, method
        t1, t2, t3 = lam.sum(), (lam**2).sum(), (lam**3).sum()
        if method == "jackson-mudholkar":
            h0 = 1.0 - 2.0 * t1 * t3 / (3.0 * t2 * t2)
            if h0 > 0:
                z = stats.norm.ppf(c)
                inner = (z * np.sqrt(2.0 * t2 * h0 * h0) / t1 + 1.0
                         + t2 * h0 * (h0 - 1.0) / (t1 * t1))
                if inner > 0:
                    return float(t1 * inner ** (1.0 / h0)), method
            warnings.warn("Jackson-Mudholkar's Q limit is undefined for these residual "
                          "eigenvalues (h0 <= 0); using Box's approximation from the same "
                          "eigenvalues instead.", UserWarning, stacklevel=2)
            method = "box-eigenvalues"
        return float(t2 / t1 * stats.chi2.ppf(c, t1 * t1 / t2)), method
    if method == "box":
        q = np.asarray(q_calibration, dtype=np.float64)
        m, v = q.mean(), q.var(ddof=1)
        if m <= 0 or v <= 0:
            return float(m), method
        g, h = v / (2.0 * m), 2.0 * m * m / v
        return float(g * stats.chi2.ppf(c, h)), method
    raise ValueError(f"Unknown Q limit method {method!r}; expected one of {Q_METHODS}.")


CV_METHOD = "cv-order-statistic"


def cv_limit(values, confidence: float = 0.95) -> float:
    """Limit from cross-validated T² or Q values (decision C-18).

    With N values, the limit is the k-th smallest, ``k = ceil(confidence · (N + 1))``. For
    exchangeable data this order statistic exceeds a new value with probability at least
    ``confidence`` (the split-conformal rule: Vovk, Gammerman & Shafer 2005; Lei et al. 2018).
    Cross-validation makes it approximate, because each value comes from a slightly different
    model. When k > N there are too few values for that confidence: the largest is used, with a
    warning.
    """
    c = _check_confidence(confidence)
    v = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if v.size == 0 or not np.all(np.isfinite(v)):
        raise ValueError("cv_limit needs finite cross-validated values.")
    # Rounded first: 0.55 * 100 is 55.00000000000001 in floating point, and must give 55.
    k = int(np.ceil(round(c * (v.size + 1), 9)))
    if k > v.size:
        needed = int(np.ceil(round(c / (1 - c), 6)))
        warnings.warn(f"{v.size} cross-validated values are too few for a {c:g} limit (it needs "
                      f"{needed}); using the largest value.", UserWarning, stacklevel=2)
        k = v.size
    return float(v[k - 1])
