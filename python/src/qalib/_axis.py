"""The spectral axis: wavelengths, wavenumbers or plain column indices."""

from __future__ import annotations

import numpy as np

UNITS = ("nm", "um", "cm-1", "index")


class Axis:
    """A strictly monotonic spectral axis with a unit.

    Parameters
    ----------
    values : array-like of shape (n_points,)
        Axis positions, increasing or decreasing (wavenumber axes often decrease).
    unit : {"nm", "um", "cm-1", "index"}, default="nm"
    """

    __slots__ = ("_values", "unit")

    def __init__(self, values, unit: str = "nm"):
        v = np.array(values, dtype=np.float64, copy=True).ravel()
        if v.size == 0:
            raise ValueError("An axis needs at least one point.")
        if not np.all(np.isfinite(v)):
            raise ValueError("Axis values must be finite.")
        if v.size > 1:
            d = np.diff(v)
            if not (np.all(d > 0) or np.all(d < 0)):
                raise ValueError("Axis values must be strictly increasing or strictly decreasing.")
        if unit not in UNITS:
            raise ValueError(f"Unknown axis unit {unit!r}; expected one of {UNITS}.")
        v.setflags(write=False)
        self._values = v
        self.unit = unit

    @classmethod
    def indices(cls, n_points: int) -> Axis:
        """An axis of column indices 0..n_points-1."""
        return cls(np.arange(n_points, dtype=np.float64), unit="index")

    @property
    def values(self) -> np.ndarray:
        return self._values

    def __len__(self) -> int:
        return self._values.size

    def __repr__(self) -> str:
        v = self._values
        return f"Axis({v[0]:g}..{v[-1]:g}, n={v.size}, unit={self.unit!r})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Axis):
            return NotImplemented
        return self.unit == other.unit and np.array_equal(self._values, other._values)

    __hash__ = None  # mutable-looking container semantics; not hashable

    def mean_spacing(self) -> float:
        """Signed mean spacing between consecutive points (0 for a single point)."""
        v = self._values
        return 0.0 if v.size < 2 else float((v[-1] - v[0]) / (v.size - 1))

    def is_uniform(self, rtol: float = 1e-6) -> bool:
        """True if every spacing equals the mean spacing within ``rtol`` of it."""
        v = self._values
        if v.size < 3:
            return True
        h = self.mean_spacing()
        return bool(np.max(np.abs(np.diff(v) - h)) <= rtol * abs(h))

    def take(self, indices) -> Axis:
        """The axis restricted to ``indices`` (kept in the given order)."""
        return Axis(self._values[np.asarray(indices, dtype=np.intp)], unit=self.unit)


def as_axis(axis, n_points: int) -> Axis:
    """Normalise ``axis`` (None, Axis or array-like) to an Axis of length ``n_points``."""
    if axis is None:
        return Axis.indices(n_points)
    if not isinstance(axis, Axis):
        axis = Axis(axis, unit="nm")
    if len(axis) != n_points:
        raise ValueError(
            f"The axis has {len(axis)} points but the spectra have n_features = {n_points}."
        )
    return axis
