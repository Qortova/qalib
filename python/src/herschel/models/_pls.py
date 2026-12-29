"""Partial least squares regression (NIPALS and SIMPLS) and principal component regression.

References
----------
Geladi P, Kowalski BR (1986) Partial least-squares regression: a tutorial. Anal Chim Acta 185:1-17.
Wold S, Sjöström M, Eriksson L (2001) PLS-regression: a basic tool of chemometrics. Chemom Intell
Lab Syst 58:109-130.
de Jong S (1993) SIMPLS: an alternative approach to partial least squares regression. Chemom
Intell Lab Syst 18:251-263.
Martens H, Næs T (1989) Multivariate Calibration. Wiley.
Wold S, Johansson E, Cocchi M (1993) PLS: partial least squares projections to latent structures.
In: Kubinyi H (ed) 3D QSAR in Drug Design. ESCOM. (VIP)
Chong IG, Jun CH (2005) Chemom Intell Lab Syst 78:103-112. (VIP)
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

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

#: Below this fraction of the initial X-Y covariance, none is considered left (decision D-012).
NO_COVARIANCE = 1e-10


def _no_covariance_warning(a: int) -> None:
    warnings.warn(
        f"X has no covariance with Y left after {a} component(s); the remaining components are "
        "principal components of the X residual and explain no Y.",
        UserWarning,
        stacklevel=3,
    )


def _residual_direction(E: np.ndarray, a: int, size: float) -> np.ndarray:
    """Dominant right singular vector of E, or an error if nothing is left of X (norm ``size``)."""
    _, s, Vt = np.linalg.svd(E, full_matrices=False)
    if s.size == 0 or s[0] <= rank_tolerance(*E.shape) * size:
        raise rank_error(a)
    return Vt[0].copy()


def nipals_pls(Xc: np.ndarray, Yc: np.ndarray, A: int):
    """NIPALS PLS (PLS1 when Y has one column, iterative PLS2 otherwise), with deflation.

    Returns W (X-weights, unit length), T (scores), P (X-loadings), Q (Y-loadings, m x A) and
    U (Y-scores).
    """
    n, p = Xc.shape
    m = Yc.shape[1]
    E, F = Xc.copy(), Yc.copy()
    W, P = np.zeros((p, A)), np.zeros((p, A))
    T, U = np.zeros((n, A)), np.zeros((n, A))
    Q = np.zeros((m, A))
    cov0 = np.linalg.norm(Xc.T @ Yc)
    warned = False
    for a in range(A):
        u = F[:, np.argmax((F * F).sum(axis=0))].copy()
        t = None
        if np.linalg.norm(E.T @ F) <= NO_COVARIANCE * cov0:
            if not warned:
                _no_covariance_warning(a)
                warned = True
            w = _residual_direction(E, a, np.linalg.norm(Xc))
            t = E @ w
            tt = t @ t
            pa = E.T @ t / tt
            q = F.T @ t / tt
            E -= np.outer(t, pa)
            F -= np.outer(t, q)
            W[:, a], T[:, a], P[:, a], Q[:, a], U[:, a] = w, t, pa, q, u
            continue
        for _ in range(NIPALS_MAX_ITER):
            w = E.T @ u
            nw = np.linalg.norm(w)
            if nw == 0:
                raise ConvergenceError(f"PLS component {a + 1}: X has no covariance with Y left.")
            w /= nw
            t_new = E @ w
            q = F.T @ t_new / (t_new @ t_new)
            if m == 1:
                t = t_new
                u = F[:, 0] / q[0] if q[0] != 0 else F[:, 0]
                break
            u = F @ q / (q @ q)
            done = t is not None and (
                np.linalg.norm(t_new - t) <= NIPALS_TOL * np.linalg.norm(t_new)
            )
            t = t_new
            if done:
                break
        else:
            raise ConvergenceError(f"NIPALS PLS did not converge for component {a + 1}.")
        tt = t @ t
        pa = E.T @ t / tt
        q = F.T @ t / tt
        E -= np.outer(t, pa)
        F -= np.outer(t, q)
        W[:, a], T[:, a], P[:, a], Q[:, a], U[:, a] = w, t, pa, q, u
    return W, T, P, Q, U


def simpls(Xc: np.ndarray, Yc: np.ndarray, A: int):
    """SIMPLS (de Jong 1993). Returns R (rotations), T (unit-length scores), P, Q and U."""
    n, p = Xc.shape
    m = Yc.shape[1]
    S = Xc.T @ Yc
    R, P, V = np.zeros((p, A)), np.zeros((p, A)), np.zeros((p, A))
    T, U = np.zeros((n, A)), np.zeros((n, A))
    Q = np.zeros((m, A))
    cov0 = np.linalg.norm(S)
    warned = False
    for a in range(A):
        if np.linalg.norm(S) <= NO_COVARIANCE * cov0:
            # No covariance left: the next rotation is the dominant direction of X projected
            # away from the previous loadings, so its score stays orthogonal to the others.
            if not warned:
                _no_covariance_warning(a)
                warned = True
            Va = V[:, :a]
            r = _residual_direction(Xc - (Xc @ Va) @ Va.T, a, np.linalg.norm(Xc))
        elif m == 1:
            r = S[:, 0].copy()
        else:
            _, evecs = np.linalg.eigh(S.T @ S)
            r = S @ evecs[:, -1]
        t = Xc @ r
        nt = np.linalg.norm(t)
        if nt == 0:
            raise ConvergenceError(f"SIMPLS component {a + 1}: X has no covariance with Y left.")
        t /= nt
        r /= nt
        pa = Xc.T @ t
        q = Yc.T @ t
        u = Yc @ q
        v = pa.copy()
        if a > 0:
            v -= V[:, :a] @ (V[:, :a].T @ pa)
            u -= T[:, :a] @ (T[:, :a].T @ u)
        v /= np.linalg.norm(v)
        S -= np.outer(v, v @ S)
        R[:, a], T[:, a], P[:, a], Q[:, a], U[:, a], V[:, a] = r, t, pa, q, u, v
    return R, T, P, Q, U


class _Regression(LatentVariableMixin, RegressorMixin, BaseEstimator):
    """Shared fitting, prediction and diagnostics for PLS and PCR."""

    def _validate_xy(self, X, y):
        X, y = validate_data(self, X, y, multi_output=True, y_numeric=True, dtype=np.float64)
        n = X.shape[0]
        if n < 2:
            name = type(self).__name__
            raise ValueError(f"{name} needs at least 2 samples; got n_samples = {n}.")
        self._y_1d = y.ndim == 1
        Y = y.reshape(-1, 1) if y.ndim == 1 else y
        return X, Y

    def _finish(self, X, Y, Xc, Ys, T, P, R, Q, y_scale, residual_eigenvalues=None):
        """Store coefficients and diagnostics; Ys is the centred (and scaled) Y."""
        self.x_scores_, self.x_loadings_, self.x_rotations_, self.y_loadings_ = T, P, R, Q
        B = R @ Q.T  # centred X -> centred, scaled Y
        coef = B * y_scale
        self.coef_ = coef.T
        self.intercept_ = self.y_mean_ - self.x_mean_ @ coef
        self._coef_components = (R, Q, y_scale)
        n = X.shape[0]
        ssx = (Xc * Xc).sum()
        ssy = (Ys * Ys).sum()
        tt = (T * T).sum(axis=0)
        ssx_a = tt * (P * P).sum(axis=0)
        ssy_a = tt * (Q * Q).sum(axis=0)
        self.explained_variance_x_ratio_ = ssx_a / ssx if ssx > 0 else np.zeros_like(ssx_a)
        self.explained_variance_y_ratio_ = ssy_a / ssy if ssy > 0 else np.zeros_like(ssy_a)
        self.explained_variance_ = tt / (n - 1)
        self._fit_diagnostics(Xc, residual_eigenvalues)

    def _fit_y_centring(self, Y):
        self.y_mean_ = Y.mean(axis=0) if self.center else np.zeros(Y.shape[1])
        Yc = Y - self.y_mean_
        if self.scale_y:
            sd = Yc.std(axis=0, ddof=1)
            y_scale = np.where(sd > 0, sd, 1.0)
        else:
            y_scale = np.ones(Y.shape[1])
        self.y_scale_ = y_scale
        return Yc / y_scale, y_scale

    def predict(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        Y = X @ self.coef_.T + self.intercept_
        return Y[:, 0] if self._y_1d else Y

    def predict_components(self, X) -> np.ndarray:
        """Predictions with 1, 2, ..., n_components components, shape (n, A, n_targets).

        Each slice equals the prediction of a model fitted with that many components, because
        the components are nested; cross-validation uses this to evaluate every A at once.
        """
        Xc = self._centre(X)
        R, Q, y_scale = self._coef_components
        T = Xc @ R  # (n, A)
        contrib = T[:, :, None] * Q.T[None, :, :]  # (n, A, m)
        return np.cumsum(contrib, axis=1) * y_scale + self.y_mean_

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = True
        return tags


class PLS(_Regression):
    """Partial least squares regression for one or more responses.

    Parameters
    ----------
    n_components : int, default=2
    algorithm : {"nipals", "simpls"}, default="nipals"
        Both give the same predictions for one response; they differ slightly for several.
    center : bool, default=True
        Centre X and Y on their calibration means (decision C-5).
    scale_y : bool, default=False
        Divide each centred response by its standard deviation (n - 1) before fitting.

    Attributes
    ----------
    x_weights_ : ndarray of shape (n_features, n_components)
        NIPALS X-weights W (unit length); for SIMPLS, the rotations R.
    x_loadings_, x_rotations_, x_scores_, y_loadings_, y_scores_ : ndarray
        P, R (with T = (X - mean) R), T, Q (n_targets x A) and U. NIPALS scores have their
        natural scale; SIMPLS scores have unit length (de Jong 1993). Signs follow C-6.
    coef_ : ndarray of shape (n_targets, n_features)
    intercept_ : ndarray of shape (n_targets,)
    explained_variance_x_ratio_, explained_variance_y_ratio_ : ndarray of shape (n_components,)
    """

    def __init__(self, n_components=2, algorithm="nipals", center=True, scale_y=False):
        self.n_components = n_components
        self.algorithm = algorithm
        self.center = center
        self.scale_y = scale_y

    def fit(self, X, y):
        X, Y = self._validate_xy(X, y)
        n, p = X.shape
        A = check_n_components(self, n, p)
        self.x_mean_ = X.mean(axis=0) if self.center else np.zeros(p)
        Xc = X - self.x_mean_
        Ys, y_scale = self._fit_y_centring(Y)
        if self.algorithm == "nipals":
            W, T, P, Q, U = nipals_pls(Xc, Ys, A)
            R = W @ np.linalg.inv(P.T @ W)
        elif self.algorithm == "simpls":
            R, T, P, Q, U = simpls(Xc, Ys, A)
            W = R.copy()
        else:
            raise ValueError(f"algorithm must be 'nipals' or 'simpls'; got {self.algorithm!r}.")
        flip_signs(P, W, R, T, U, Q)  # Q is (m, A): one column per component, like the others
        self.x_weights_, self.y_scores_ = W, U
        self._finish(X, Y, Xc, Ys, T, P, R, Q, y_scale)
        return self

    def vip(self) -> np.ndarray:
        """Variable importance in projection (decision C-16).

        ``VIP_j = sqrt(p · sum_a SSY_a (w_ja/||w_a||)² / sum_a SSY_a)``, with SSY_a the Y sum of
        squares explained by component a, summed over responses (Wold et al. 1993; Chong & Jun
        2005). Uses the X-weights W (NIPALS) or the rotations R (SIMPLS).
        """
        check_is_fitted(self)
        W = self.x_weights_ / np.linalg.norm(self.x_weights_, axis=0)
        T, Q = self.x_scores_, self.y_loadings_
        ssy = (T * T).sum(axis=0) * (Q * Q).sum(axis=0)
        if not ssy.sum() > 0:
            raise ValueError("VIP is undefined: the model explains none of the variance of y.")
        p = W.shape[0]
        return np.sqrt(p * (W * W) @ ssy / ssy.sum())


class PCR(_Regression):
    """Principal component regression: PCA scores, then least squares on the responses.

    Parameters
    ----------
    n_components : int, default=2
    center : bool, default=True
    scale_y : bool, default=False
    """

    def __init__(self, n_components=2, center=True, scale_y=False):
        self.n_components = n_components
        self.center = center
        self.scale_y = scale_y

    def fit(self, X, y):
        X, Y = self._validate_xy(X, y)
        n, p = X.shape
        A = check_n_components(self, n, p)
        self.x_mean_ = X.mean(axis=0) if self.center else np.zeros(p)
        Xc = X - self.x_mean_
        Ys, y_scale = self._fit_y_centring(Y)
        U_, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        if s[A - 1] <= rank_tolerance(n, p) * s[0]:
            raise rank_error(int(np.sum(s > rank_tolerance(n, p) * s[0])))
        T, P = U_[:, :A] * s[:A], Vt[:A].T.copy()
        flip_signs(P, T)
        Q = (Ys.T @ T) / (T * T).sum(axis=0)  # (m, A): least squares on orthogonal scores
        self._finish(X, Y, Xc, Ys, T, P, P, Q, y_scale, s[A:] ** 2 / (n - 1))
        return self
