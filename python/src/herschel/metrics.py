"""Calibration and prediction figures of merit.

RMSEC, RMSECV and RMSEP are the same formula, ``sqrt(mean((ŷ - y)²))``, on calibration,
cross-validated or test predictions (decision C-17). SEC is the degrees-of-freedom-corrected
calibration error, with divisor n - A - 1. SEP is the bias-corrected standard error of prediction,
with divisor n - 1.
"""

from __future__ import annotations

import numpy as np


def _pair(y_true, y_pred):
    y = np.asarray(y_true, dtype=np.float64)
    yh = np.asarray(y_pred, dtype=np.float64)
    if y.shape != yh.shape:
        raise ValueError(f"y_true has shape {y.shape} but y_pred has shape {yh.shape}.")
    return y, yh


def rmse(y_true, y_pred) -> np.ndarray:
    """Root mean squared error per response (RMSEC, RMSECV or RMSEP)."""
    y, yh = _pair(y_true, y_pred)
    return np.sqrt(np.mean((yh - y) ** 2, axis=0))


rmsec = rmsecv = rmsep = rmse


def bias(y_true, y_pred) -> np.ndarray:
    """Mean of ``ŷ - y`` per response."""
    y, yh = _pair(y_true, y_pred)
    return np.mean(yh - y, axis=0)


def sep(y_true, y_pred) -> np.ndarray:
    """Bias-corrected standard error of prediction, ``sqrt(sum((e - bias)²) / (n - 1))``."""
    y, yh = _pair(y_true, y_pred)
    return np.std(yh - y, axis=0, ddof=1)


def sec(y_true, y_pred, n_components: int) -> np.ndarray:
    """Standard error of calibration, ``sqrt(sum((ŷ - y)²) / (n - A - 1))`` per response.

    The degrees-of-freedom-corrected companion of RMSEC (decision C-17): A components and the
    intercept are fitted to the n calibration samples. It is a separate, named statistic so that
    the two divisors are never confused.
    """
    y, yh = _pair(y_true, y_pred)
    df = y.shape[0] - int(n_components) - 1
    if df <= 0:
        raise ValueError(f"SEC needs n > A + 1; got n = {y.shape[0]}, A = {n_components}.")
    return np.sqrt(np.sum((yh - y) ** 2, axis=0) / df)


def r2(y_true, y_pred) -> np.ndarray:
    """Coefficient of determination ``1 - SSE/SST`` per response (Q² for cross-validated ŷ)."""
    y, yh = _pair(y_true, y_pred)
    sse = np.sum((yh - y) ** 2, axis=0)
    sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1.0 - sse / sst
