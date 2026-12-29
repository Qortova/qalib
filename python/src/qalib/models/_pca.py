"""Principal component analysis.

References
----------
Wold S, Esbensen K, Geladi P (1987) Principal component analysis. Chemom Intell Lab Syst 2:37-52.
Jackson JE (1991) A User's Guide to Principal Components. Wiley.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .._base import check_X
from ._base import (
    NIPALS_MAX_ITER,
    NIPALS_TOL,
    ConvergenceError,
    LatentVariableMixin,
    check_n_components,
    flip_signs,
    rank_error,
    rank_tolerance,
)


def nipals_pca(Xc: np.ndarray, A: int):
    """Scores and loadings of the first A components by NIPALS with deflation."""
    n, p = Xc.shape
    E = Xc.copy()
    T = np.zeros((n, A))
    P = np.zeros((p, A))
    nothing_left = rank_tolerance(n, p) * np.linalg.norm(Xc)
    for a in range(A):
        if np.linalg.norm(E) <= nothing_left:
            raise rank_error(a)
        t = E[:, np.argmax((E * E).sum(axis=0))].copy()
        for _ in range(NIPALS_MAX_ITER):
            pa = E.T @ t
            pa /= np.linalg.norm(pa)
            t_new = E @ pa
            done = np.linalg.norm(t_new - t) <= NIPALS_TOL * np.linalg.norm(t_new)
            t = t_new
            if done:
                break
        else:
            raise ConvergenceError(f"NIPALS PCA did not converge for component {a + 1}.")
        T[:, a], P[:, a] = t, pa
        E -= np.outer(t, pa)
    return T, P


class PCA(LatentVariableMixin, TransformerMixin, BaseEstimator):
    """Principal component analysis; ``transform`` returns the scores.

    Parameters
    ----------
    n_components : int, default=2
    algorithm : {"svd", "nipals"}, default="svd"
        "svd" is exact (LAPACK); "nipals" extracts components one at a time.
    center : bool, default=True
        Centre the data on the calibration mean (decision C-5).

    Attributes
    ----------
    x_mean_ : ndarray of shape (n_features,)
    x_loadings_ : ndarray of shape (n_features, n_components)
        Orthonormal loadings P; signs follow decision C-6.
    x_rotations_ : ndarray of shape (n_features, n_components)
        Equal to the loadings for PCA.
    x_scores_ : ndarray of shape (n_samples, n_components)
    explained_variance_, explained_variance_ratio_ : ndarray of shape (n_components,)
    score_variance_, residual_eigenvalues_, n_calibration_, t2_calibration_, q_calibration_
        Diagnostics, see :class:`LatentVariableMixin`.
    """

    def __init__(self, n_components=2, algorithm="svd", center=True):
        self.n_components = n_components
        self.algorithm = algorithm
        self.center = center

    def fit(self, X, y=None):
        X = check_X(self, X, reset=True, min_samples=2)
        n, p = X.shape
        A = check_n_components(self, n, p)
        self.x_mean_ = X.mean(axis=0) if self.center else np.zeros(p)
        Xc = X - self.x_mean_
        residual_eigenvalues = None
        if self.algorithm == "svd":
            U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
            if s[A - 1] <= rank_tolerance(n, p) * s[0]:
                raise rank_error(int(np.sum(s > rank_tolerance(n, p) * s[0])))
            T, P = U[:, :A] * s[:A], Vt[:A].T.copy()
            residual_eigenvalues = s[A:] ** 2 / (n - 1)
        elif self.algorithm == "nipals":
            T, P = nipals_pca(Xc, A)
        else:
            raise ValueError(f"algorithm must be 'svd' or 'nipals'; got {self.algorithm!r}.")
        flip_signs(P, T)
        self.x_loadings_ = P
        self.x_rotations_ = P
        self.x_scores_ = T
        total = (Xc * Xc).sum()
        ss = (T * T).sum(axis=0)
        self.explained_variance_ = ss / (n - 1)
        self.explained_variance_ratio_ = ss / total if total > 0 else np.zeros(A)
        self._fit_diagnostics(Xc, residual_eigenvalues)
        return self

    def transform(self, X):
        return self.scores(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.array([f"pc{i + 1}" for i in range(self.x_loadings_.shape[1])], dtype=object)
