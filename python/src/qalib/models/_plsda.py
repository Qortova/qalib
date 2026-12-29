"""PLS discriminant analysis.

References
----------
Barker M, Rayens W (2003) Partial least squares for discrimination. J Chemometrics 17:166-173.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .._base import check_X
from ._base import LatentVariableMixin
from ._pls import PLS


class PLSDA(LatentVariableMixin, ClassifierMixin, BaseEstimator):
    """PLS-DA: PLS on one-hot class coding; the class is the largest prediction (decision C-13).

    For two classes this is the same as a 0.5 threshold on the second class's column.

    Parameters
    ----------
    n_components : int, default=2
    algorithm : {"nipals", "simpls"}, default="nipals"
    center : bool, default=True

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    pls_ : PLS
        The fitted PLS model on the 0/1 class indicators.
    """

    def __init__(self, n_components=2, algorithm="nipals", center=True):
        self.n_components = n_components
        self.algorithm = algorithm
        self.center = center

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        if self.classes_.size < 2:
            raise ValueError("PLS-DA needs at least 2 classes; y has only one class.")
        Y = np.zeros((y.shape[0], self.classes_.size))
        Y[np.arange(y.shape[0]), codes] = 1.0
        self.pls_ = PLS(self.n_components, algorithm=self.algorithm, center=self.center)
        self.pls_._skip_residual_eigenvalues = self._skip_residual_eigenvalues
        self.pls_.fit(X, Y)
        for name in ("x_mean_", "x_rotations_", "x_loadings_", "x_scores_", "x_weights_",
                     "y_loadings_", "score_variance_", "residual_eigenvalues_",
                     "n_calibration_", "t2_calibration_", "q_calibration_",
                     "explained_variance_x_ratio_"):
            if hasattr(self.pls_, name):  # residual_eigenvalues_ is left out in CV folds
                setattr(self, name, getattr(self.pls_, name))
        return self

    def decision_function(self, X):
        """Predicted class indicators; for two classes, the difference of the two columns."""
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        Yhat = self.pls_.predict(X)
        if self.classes_.size == 2:
            return Yhat[:, 1] - Yhat[:, 0]
        return Yhat

    def predict(self, X):
        d = self.decision_function(X)
        if d.ndim == 1:
            return self.classes_[(d > 0).astype(int)]
        return self.classes_[np.argmax(d, axis=1)]

    def vip(self) -> np.ndarray:
        """VIP of the underlying PLS model."""
        check_is_fitted(self)
        return self.pls_.vip()
