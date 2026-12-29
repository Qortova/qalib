"""Region (variable) selection."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .._axis import Axis
from .._base import AxisMixin, check_X


def _to_ranges(indices: np.ndarray) -> list[list[int]]:
    """Sorted unique indices as half-open [start, stop) runs, the model file's representation."""
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) != 1)
    starts = np.concatenate(([indices[0]], indices[breaks + 1]))
    stops = np.concatenate((indices[breaks] + 1, [indices[-1] + 1]))
    return [[int(a), int(b)] for a, b in zip(starts, stops, strict=True)]


class RegionSelect(AxisMixin, TransformerMixin, BaseEstimator):
    """Keep the points inside one or more regions of the axis.

    Parameters
    ----------
    regions : list of (low, high) pairs, or None, default=None
        Bounds are inclusive at both ends (decision C-15), in axis units when an axis is given
        to ``fit`` and in column indices otherwise. A pair may be given in either order.
        Overlapping regions are merged; the kept points stay in axis order. None keeps all points.

    Attributes
    ----------
    indices_ : ndarray of int
        The kept columns.
    ranges_ : list of [start, stop)
        The same as half-open, zero-based index runs.
    """

    def __init__(self, regions=None):
        self.regions = regions

    def fit(self, X, y=None, *, axis=None):
        X = check_X(self, X, reset=True)
        p = X.shape[1]
        ax = self._set_axis(axis, p)
        if self.regions is None:
            keep = np.ones(p, dtype=bool)
        else:
            try:
                pairs = [tuple(float(v) for v in r) for r in self.regions]
            except (TypeError, ValueError):
                raise ValueError("regions must be a list of (low, high) pairs.") from None
            if not pairs or any(len(r) != 2 for r in pairs):
                raise ValueError("regions must be a non-empty list of (low, high) pairs.")
            v = ax.values
            span = abs(v[-1] - v[0]) if p > 1 else 1.0
            tol = 1e-9 * max(span, 1.0)  # absorbs rounding in stored axis values
            keep = np.zeros(p, dtype=bool)
            for lo, hi in pairs:
                lo, hi = min(lo, hi), max(lo, hi)
                keep |= (v >= lo - tol) & (v <= hi + tol)
        self.indices_ = np.flatnonzero(keep)
        if self.indices_.size == 0:
            raise ValueError("The regions select no points of the axis.")
        self.ranges_ = _to_ranges(self.indices_)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_X(self, X, reset=False)
        return X[:, self.indices_]

    def get_axis_out(self, axis=None) -> Axis:
        check_is_fitted(self)
        return super().get_axis_out(axis).take(self.indices_)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            input_features = getattr(self, "feature_names_in_", None)
        if input_features is None:
            input_features = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)[self.indices_]
