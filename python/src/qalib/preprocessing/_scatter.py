"""Row-wise scatter corrections: SNV, MSC and detrending.

References
----------
Barnes RJ, Dhanoa MS, Lister SJ (1989) Standard normal variate transformation and de-trending of
near-infrared diffuse reflectance spectra. Appl Spectrosc 43:772-777.
Geladi P, MacDougall D, Martens H (1985) Linearization and scatter-correction for near-infrared
reflectance spectra of meat. Appl Spectrosc 39:491-500.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .._base import AxisMixin, check_X
from .._format import CONSTANT_TOL


class SNV(OneToOneFeatureMixin, AxisMixin, TransformerMixin, BaseEstimator):
    """Standard normal variate: centre each spectrum and divide it by its standard deviation.

    Parameters
    ----------
    ddof : int, default=1
        Delta degrees of freedom of each spectrum's standard deviation (decision C-3).
    """

    def __init__(self, ddof: int = 1):
        self.ddof = ddof

    def fit(self, X, y=None, *, axis=None):
        if self.ddof not in (0, 1):
            raise ValueError(f"ddof must be 0 or 1; got {self.ddof!r}.")
        X = check_X(self, X, reset=True, min_features=2)
        self._set_axis(axis, X.shape[1])
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        mean = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, ddof=self.ddof, keepdims=True)
        flat = sd[:, 0] <= CONSTANT_TOL * np.maximum(np.abs(mean[:, 0]), 1.0)
        if np.any(flat):
            # Decision C-4: like a zero-variance column in autoscaling, a constant spectrum is
            # centred and left unscaled, so it becomes zeros; Q flags it in a model.
            warnings.warn(
                f"Constant spectra (rows {np.flatnonzero(flat).tolist()[:10]}) are left unscaled.",
                UserWarning,
                stacklevel=2,
            )
            sd = np.where(flat[:, None], 1.0, sd)
        return (X - mean) / sd


class MSC(OneToOneFeatureMixin, AxisMixin, TransformerMixin, BaseEstimator):
    """Multiplicative scatter correction.

    Each spectrum ``x`` is regressed on a reference spectrum, ``x ≈ a + b·ref`` by least squares,
    and replaced by ``(x - a) / b``.

    Parameters
    ----------
    reference : "mean" or array-like of shape (n_features,), default="mean"
        The reference spectrum; "mean" uses the mean calibration spectrum.

    Attributes
    ----------
    reference_ : ndarray of shape (n_features,)
    """

    def __init__(self, reference="mean"):
        self.reference = reference

    def fit(self, X, y=None, *, axis=None):
        X = check_X(self, X, reset=True, min_features=2)
        self._set_axis(axis, X.shape[1])
        if isinstance(self.reference, str):
            if self.reference != "mean":
                raise ValueError(f"reference must be 'mean' or an array; got {self.reference!r}.")
            ref = X.mean(axis=0)
        else:
            ref = np.asarray(self.reference, dtype=np.float64).ravel()
            if ref.shape != (X.shape[1],):
                raise ValueError(
                    f"The reference has {ref.size} points; the spectra have {X.shape[1]}."
                )
            if not np.all(np.isfinite(ref)):
                raise ValueError("The reference spectrum must be finite.")
        rc = ref - ref.mean()
        if np.sqrt(np.mean(rc * rc)) <= CONSTANT_TOL * max(abs(ref.mean()), 1.0):
            raise ValueError("MSC needs a reference spectrum that is not constant.")
        self.reference_ = ref
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        a, b = msc_coefficients(X, self.reference_)
        xm = X.mean(axis=1)
        sd = X.std(axis=1)
        flat = sd <= CONSTANT_TOL * np.maximum(np.abs(xm), 1.0)
        if np.any(flat):
            # Decision C-4, as in SNV: a constant spectrum has slope 0; it is centred and left
            # unscaled (a = mean, b = 1), so it becomes zeros. Model-format spec §5.
            warnings.warn(
                f"Constant spectra (rows {np.flatnonzero(flat).tolist()[:10]}) are left unscaled.",
                UserWarning,
                stacklevel=2,
            )
            a = np.where(flat, xm, a)
            b = np.where(flat, 1.0, b)
        if np.any(b == 0.0):
            raise ValueError(
                f"MSC slope is exactly zero for rows {np.flatnonzero(b == 0.0).tolist()[:10]}."
            )
        return (X - a[:, None]) / b[:, None]


def msc_coefficients(X: np.ndarray, reference: np.ndarray):
    """Intercepts ``a`` and slopes ``b`` of the least-squares fits ``x ≈ a + b·reference``."""
    rm = reference.mean()
    rc = reference - rm
    b = (X - X.mean(axis=1, keepdims=True)) @ rc / np.dot(rc, rc)
    a = X.mean(axis=1) - b * rm
    return a, b


class Detrend(OneToOneFeatureMixin, AxisMixin, TransformerMixin, BaseEstimator):
    """Subtract from each spectrum its least-squares polynomial in the axis.

    Parameters
    ----------
    order : int, default=2
        Polynomial order (Barnes et al. 1989 use 2).

    Attributes
    ----------
    basis_ : ndarray of shape (n_features, order + 1)
        Orthonormal basis of the polynomials on the axis; the transform is ``x - basis (basisᵀ x)``.
    """

    def __init__(self, order: int = 2):
        self.order = order

    def fit(self, X, y=None, *, axis=None):
        if not isinstance(self.order, (int, np.integer)) or self.order < 0:
            raise ValueError(f"order must be a non-negative integer; got {self.order!r}.")
        # With order + 1 points the polynomial fits exactly and the result is zero: valid, if
        # rarely useful.
        X = check_X(self, X, reset=True, min_features=int(self.order) + 1)
        ax = self._set_axis(axis, X.shape[1])
        self.basis_ = polynomial_basis(ax.values, int(self.order))
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        return X - (X @ self.basis_) @ self.basis_.T


def polynomial_basis(axis_values: np.ndarray, order: int) -> np.ndarray:
    """Orthonormal basis (by QR) of polynomials up to ``order`` on the axis, scaled to [-1, 1]."""
    v = np.asarray(axis_values, dtype=np.float64)
    lo, hi = v.min(), v.max()
    z = (2.0 * (v - lo) / (hi - lo) - 1.0) if hi > lo else np.zeros_like(v)
    V = np.vander(z, order + 1, increasing=True)
    Q, _ = np.linalg.qr(V)
    return Q
