"""Column-wise centring and scaling."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .._base import AxisMixin, check_X
from .._format import CONSTANT_TOL


class MeanCenter(OneToOneFeatureMixin, AxisMixin, TransformerMixin, BaseEstimator):
    """Subtract the calibration mean of each variable.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
    """

    def fit(self, X, y=None, *, axis=None):
        X = check_X(self, X, reset=True)
        self._set_axis(axis, X.shape[1])
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        return X - self.mean_


class Autoscale(OneToOneFeatureMixin, AxisMixin, TransformerMixin, BaseEstimator):
    """Centre each variable and divide it by its calibration standard deviation.

    Parameters
    ----------
    ddof : int, default=1
        Delta degrees of freedom of the standard deviation (decision C-3): 1 gives the sample
        standard deviation with divisor ``n - 1``.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
    scale_ : ndarray of shape (n_features,)
        Standard deviations; a variable with zero variance keeps scale 1 (decision C-4).
    """

    def __init__(self, ddof: int = 1):
        self.ddof = ddof

    def fit(self, X, y=None, *, axis=None):
        if self.ddof not in (0, 1):
            raise ValueError(f"ddof must be 0 or 1; got {self.ddof!r}.")
        X = check_X(self, X, reset=True, min_samples=self.ddof + 1)
        self._set_axis(axis, X.shape[1])
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0, ddof=self.ddof)
        constant = scale <= CONSTANT_TOL * np.maximum(np.abs(self.mean_), 1.0)
        if np.any(constant):
            warnings.warn(
                f"{int(constant.sum())} variable(s) have zero variance and are left unscaled.",
                UserWarning,
                stacklevel=2,
            )
            scale = np.where(constant, 1.0, scale)
        self.scale_ = scale
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        return (X - self.mean_) / self.scale_
