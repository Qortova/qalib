"""Savitzky-Golay smoothing and differentiation.

The coefficients come from the least-squares fit of a polynomial of degree ``polyorder`` to a
window of ``window`` equally spaced points (Savitzky & Golay 1964, with the corrections of
Steinier, Termonia & Deltour 1972). Edge points use the same least-squares polynomial fitted to the
first or last full window and evaluated at the edge positions (Gorry 1990), or one of the padding
modes.

The whole operation is linear, so it is stored as an interior kernel plus two small edge
operators; this is exactly what the model file carries and what every runtime applies.

References
----------
Savitzky A, Golay MJE (1964) Anal Chem 36:1627-1639.
Steinier J, Termonia Y, Deltour J (1972) Anal Chem 44:1906-1909.
Gorry PA (1990) Anal Chem 62:570-573.
"""

from __future__ import annotations

from math import factorial

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .._axis import Axis
from .._base import AxisMixin, check_X

EDGE_MODES = ("interp", "mirror", "nearest", "truncate")


def _derivative_row(u: float, polyorder: int, deriv: int) -> np.ndarray:
    """Row vector D with D·c = d^deriv/du^deriv of sum_i c_i u^i, evaluated at u."""
    row = np.zeros(polyorder + 1)
    for i in range(deriv, polyorder + 1):
        row[i] = factorial(i) / factorial(i - deriv) * u ** (i - deriv)
    return row


def savgol_operators(window: int, polyorder: int, deriv: int, delta: float, edges: str):
    """The interior kernel and the left/right edge operators.

    Returns
    -------
    kernel : ndarray of shape (window,)
        ``out[i] = sum_m kernel[m] * x[i - h + m]`` for interior points, ``h = (window - 1) // 2``.
    edge_left, edge_right : ndarray of shape (h, window), or (0, window) for "truncate"
        ``out[i] = edge_left[i] @ x[:window]`` for ``i < h`` and
        ``out[p - h + i] = edge_right[i] @ x[p - window:]``.
    """
    h = (window - 1) // 2
    # Positions are scaled to [-1, 1]: in raw point numbers the columns span h**polyorder, and wide
    # windows with high orders lose all accuracy.
    u = np.arange(-h, h + 1, dtype=np.float64) / h
    J = np.vander(u, polyorder + 1, increasing=True)  # (window, polyorder+1)
    J_pinv = np.linalg.pinv(J)  # least-squares polynomial coefficients from the window values
    scale = 1.0 / (delta * h) ** deriv
    kernel = scale * _derivative_row(0.0, polyorder, deriv) @ J_pinv

    if edges == "truncate":
        empty = np.zeros((0, window))
        return kernel, empty, empty.copy()

    left = np.zeros((h, window))
    right = np.zeros((h, window))
    if edges == "interp":
        for i in range(h):
            left[i] = scale * _derivative_row((i - h) / h, polyorder, deriv) @ J_pinv
            right[i] = scale * _derivative_row((i + 1) / h, polyorder, deriv) @ J_pinv
    else:
        # Padding modes: apply the interior kernel to a padded window and fold the padded
        # positions back onto real points. Left edge output i uses positions i-h .. i+h.
        for i in range(h):
            for m in range(window):
                k = i - h + m  # position in the spectrum, possibly negative
                if k < 0:
                    k = -k if edges == "mirror" else 0
                left[i, k] += kernel[m]
        # The right edge is the mirror image: position j from the end.
        for i in range(h):
            for m in range(window):
                k = (window - h + i) + m - h  # position within the last window, possibly >= window
                if k > window - 1:
                    k = 2 * (window - 1) - k if edges == "mirror" else window - 1
                right[i, k] += kernel[m]
    return kernel, left, right


def apply_savgol(X: np.ndarray, kernel: np.ndarray, left: np.ndarray, right: np.ndarray):
    """Apply stored Savitzky-Golay operators to the rows of X."""
    n, p = X.shape
    w = kernel.size
    h = (w - 1) // 2
    # Interior: out[i] = sum_m kernel[m] x[i-h+m], i = h .. p-h-1
    windows = np.lib.stride_tricks.sliding_window_view(X, w, axis=1)  # (n, p-w+1, w)
    interior = windows @ kernel
    if left.shape[0] == 0:
        return interior
    out = np.empty((n, p))
    out[:, h : p - h] = interior
    out[:, :h] = X[:, :w] @ left.T
    out[:, p - h :] = X[:, p - w :] @ right.T
    return out


class SavitzkyGolay(AxisMixin, TransformerMixin, BaseEstimator):
    """Savitzky-Golay smoothing (``deriv=0``) or derivative.

    Parameters
    ----------
    window : int, default=11
        Odd number of points in the moving window.
    polyorder : int, default=2
        Degree of the fitted polynomial, less than ``window``.
    deriv : int, default=0
        Order of the derivative, at most ``polyorder``.
    delta : float or "axis", default=1.0
        Spacing used to scale derivatives (decision C-2): 1.0 gives derivatives per point;
        "axis" uses the axis spacing, giving derivatives per axis unit.
    edges : {"interp", "mirror", "nearest", "truncate"}, default="interp"
        Edge handling (decision C-1). "interp" evaluates the polynomial fitted to the first or
        last window; "mirror" reflects about the end point; "nearest" repeats the end value;
        "truncate" drops ``(window - 1) / 2`` points at each end.

    Attributes
    ----------
    kernel_, edge_left_, edge_right_ : ndarray
        The linear operators, as stored in the model file.
    """

    def __init__(self, window=11, polyorder=2, deriv=0, delta=1.0, edges="interp"):
        self.window = window
        self.polyorder = polyorder
        self.deriv = deriv
        self.delta = delta
        self.edges = edges

    def _check_params(self):
        w, k, d = self.window, self.polyorder, self.deriv
        for name, v in (("window", w), ("polyorder", k), ("deriv", d)):
            if not isinstance(v, (int, np.integer)) or isinstance(v, bool):
                raise ValueError(f"{name} must be an integer; got {v!r}.")
        if w < 3 or w % 2 == 0:
            raise ValueError(f"window must be an odd integer >= 3; got {w}.")
        if not 0 <= k < w:
            raise ValueError(f"polyorder must satisfy 0 <= polyorder < window; got {k}.")
        if not 0 <= d <= k:
            raise ValueError(f"deriv must satisfy 0 <= deriv <= polyorder; got {d}.")
        if self.edges not in EDGE_MODES:
            raise ValueError(f"edges must be one of {EDGE_MODES}; got {self.edges!r}.")
        if not (self.delta == "axis" or (np.isscalar(self.delta) and float(self.delta) != 0.0)):
            raise ValueError(f"delta must be a non-zero number or 'axis'; got {self.delta!r}.")

    def fit(self, X, y=None, *, axis=None):
        self._check_params()
        X = check_X(self, X, reset=True, min_features=self.window)
        ax = self._set_axis(axis, X.shape[1])
        if ax.unit != "index" and not ax.is_uniform(rtol=1e-3):
            raise ValueError(
                "Savitzky-Golay needs an evenly spaced axis; resample the spectra first."
            )
        if self.delta == "axis":
            delta = ax.mean_spacing()
        else:
            delta = float(self.delta)
        self.delta_ = delta
        self.kernel_, self.edge_left_, self.edge_right_ = savgol_operators(
            self.window, self.polyorder, self.deriv, delta, self.edges
        )
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        return apply_savgol(X, self.kernel_, self.edge_left_, self.edge_right_)

    def _kept(self, n_points: int) -> np.ndarray:
        h = (self.window - 1) // 2
        if self.edges == "truncate":
            return np.arange(h, n_points - h)
        return np.arange(n_points)

    def get_axis_out(self, axis=None) -> Axis:
        ax = super().get_axis_out(axis)
        return ax.take(self._kept(len(ax)))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", None)
        if input_features is None:
            input_features = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)[self._kept(self.n_features_in_)]
