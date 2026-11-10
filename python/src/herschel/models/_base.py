"""What every latent-variable model shares: centring, signs, scores, T², Q and their limits."""

from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .. import diagnostics
from .._base import check_X

#: Relative change in the score vector below which iterative NIPALS stops (decision D-010).
NIPALS_TOL = 1e-12
NIPALS_MAX_ITER = 500


class ConvergenceError(RuntimeError):
    """An iterative algorithm did not converge."""


def flip_signs(P: np.ndarray, *others: np.ndarray) -> None:
    """Make the largest-magnitude element of each column of P positive (decision C-6).

    Ties go to the lowest index. The same column signs are applied, in place, to the arrays in
    ``others`` (which must have one column per component).
    """
    idx = np.argmax(np.abs(P), axis=0)
    s = np.sign(P[idx, np.arange(P.shape[1])])
    s[s == 0] = 1.0
    P *= s
    for M in others:
        if M is not None:
            M *= s


def check_n_components(estimator, n: int, p: int) -> int:
    A = estimator.n_components
    if not isinstance(A, (int, np.integer)) or isinstance(A, bool) or A < 1:
        raise ValueError(f"n_components must be a positive integer; got {A!r}.")
    limit = min(n - int(bool(estimator.center)), p)
    if A > limit:
        raise ValueError(
            f"n_components = {A} is too many for n_samples = {n} and n_features = {p}; "
            f"at most {limit}."
        )
    return int(A)


class LatentVariableMixin:
    """Scores, T², Q, leverage and limits for a fitted model.

    Subclasses set ``x_mean_``, ``x_rotations_`` (R, with scores T = (X - mean) R),
    ``x_loadings_`` (P) and call ``_fit_diagnostics`` with the centred calibration data.
    """

    def _fit_diagnostics(self, Xc: np.ndarray) -> None:
        n = Xc.shape[0]
        T = Xc @ self.x_rotations_
        self.score_variance_ = (T * T).sum(axis=0) / (n - 1)  # decision C-3
        E = Xc - T @ self.x_loadings_.T
        sv = np.linalg.svd(E, compute_uv=False)
        self.residual_eigenvalues_ = sv**2 / (n - 1)
        self.n_calibration_ = n
        self.t2_calibration_ = self._t2(T)
        self.q_calibration_ = (E * E).sum(axis=1)

    def _centre(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        return X - self.x_mean_

    def _t2(self, T):
        return (T * T / self.score_variance_).sum(axis=1)

    def scores(self, X) -> np.ndarray:
        """Scores of the (preprocessed) spectra X: ``(X - mean) R``."""
        return self._centre(X) @ self.x_rotations_

    def hotelling_t2(self, X) -> np.ndarray:
        """Hotelling's T²: ``sum_a t_a² / s_a²`` with the calibration score variances."""
        return self._t2(self.scores(X))

    def q_residuals(self, X) -> np.ndarray:
        """Q, the squared norm of the part of each spectrum the model leaves unexplained."""
        Xc = self._centre(X)
        E = Xc - (Xc @ self.x_rotations_) @ self.x_loadings_.T
        return (E * E).sum(axis=1)

    def leverage(self, X) -> np.ndarray:
        """Leverage ``1/n + T²/(n - 1)`` (decision C-12)."""
        n = self.n_calibration_
        return 1.0 / n + self.hotelling_t2(X) / (n - 1)

    def t2_limit(self, confidence: float = 0.95, method: str = "f-new-observation") -> float:
        """T² confidence limit (decision C-9); see :func:`herschel.diagnostics.t2_limit`."""
        check_is_fitted(self)
        return diagnostics.t2_limit(self.n_calibration_, self.x_rotations_.shape[1],
                                    confidence, method)

    def q_limit(self, confidence: float = 0.95, method: str = "jackson-mudholkar") -> float:
        """Q confidence limit (decision C-10); see :func:`herschel.diagnostics.q_limit`."""
        check_is_fitted(self)
        limit, _ = diagnostics.q_limit(self.residual_eigenvalues_, self.q_calibration_,
                                       confidence, method)
        return limit
