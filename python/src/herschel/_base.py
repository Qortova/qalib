"""Shared helpers for Herschel estimators."""

from __future__ import annotations

import numpy as np
from sklearn.utils.validation import validate_data

from ._axis import Axis, as_axis


def check_X(estimator, X, *, reset: bool, min_samples: int = 1, min_features: int = 1):
    """Validate spectra as a float64 2-D array, recording or checking ``n_features_in_``.

    ``validate_data`` already raises for fewer than one sample or one feature, with the messages
    scikit-learn's estimator checks expect; Herschel's own minimums are checked afterwards.
    """
    X = validate_data(estimator, X, reset=reset, dtype=np.float64)
    n, p = X.shape
    name = type(estimator).__name__
    if n < min_samples:
        raise ValueError(f"{name} needs at least {min_samples} samples; got n_samples = {n}.")
    if p < min_features:
        raise ValueError(f"{name} needs at least {min_features} points; got n_features = {p}.")
    return X


class AxisMixin:
    """Axis bookkeeping for transformers.

    Axis-aware transformers accept ``axis`` as a keyword argument of ``fit``; ``SpectralPipeline``
    passes it. Every transformer reports the axis of its output with ``get_axis_out``.
    """

    def _set_axis(self, axis, n_points: int) -> Axis:
        self.axis_in_ = as_axis(axis, n_points)
        return self.axis_in_

    def get_axis_out(self, axis=None) -> Axis:
        """The axis of this transformer's output, given the axis of its input."""
        if axis is None:
            axis = getattr(self, "axis_in_", None)
        if axis is None:
            axis = Axis.indices(self.n_features_in_)
        return as_axis(axis, self.n_features_in_)
