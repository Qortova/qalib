"""The reference runtime: load a model file and apply it to spectra (docs/model-format.md).

NumPy only, so it can run where SciPy and scikit-learn are not installed. Every other runtime
is tested against this one through the golden files.

    >>> m = herschel.runtime.load("fat.herschel")
    >>> r = m.apply(spectra, axis=wavelengths)
    >>> r.predictions, r.t2, r.q, r.outlier()
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._format import (
    CONSTANT_TOL,
    FORMAT,
    FORMAT_MAJOR,
    MAX_DEPTH,
    MAX_INTEGER,
    ModelFileError,
    decode_array,
    verify,
)

__all__ = ["Model", "ModelFileError", "Result", "load", "loads"]

UNITS = ("nm", "um", "cm-1", "index")
TOP_LEVEL = {"sha256", "format", "format_version", "model_id", "created", "producer", "axis",
             "steps", "model", "limits", "metadata", "extensions"}


# ---------------------------------------------------------------------- parsing helpers


def _no_constants(name):
    raise ModelFileError("MALFORMED", f"{name} is not allowed in a model file.")


def _parse_float(text):
    v = float(text)
    if not math.isfinite(v):
        raise ModelFileError("MALFORMED", "A number is outside the range of a double.")
    return v


def _parse_int(text):
    if len(text) > 300:  # near the largest double, and below Python's own limit on digits
        _parse_float(text)
    return int(text)


def _check_depth(doc):
    stack = [(doc, 0)]
    while stack:
        v, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ModelFileError("MALFORMED", f"Values are nested more than {MAX_DEPTH} deep.")
        if isinstance(v, (dict, list)):
            stack.extend((c, depth + 1) for c in (v.values() if isinstance(v, dict) else v))


def _no_duplicates(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ModelFileError("MALFORMED", f"Duplicate member {k!r}.")
        obj[k] = v
    return obj


def _members(obj, name, required, optional=()):
    if not isinstance(obj, dict):
        raise ModelFileError("MALFORMED", f"{name} must be an object.")
    unknown = set(obj) - set(required) - set(optional)
    if unknown:
        raise ModelFileError("UNKNOWN_MEMBER", f"{name} has unknown member(s) {sorted(unknown)}.")
    missing = [k for k in required if k not in obj]
    if missing:
        raise ModelFileError("MALFORMED", f"{name} is missing {missing}.")


def _int(v, name, minimum=0):
    if not isinstance(v, int) or isinstance(v, bool) or not minimum <= v <= MAX_INTEGER:
        raise ModelFileError("MALFORMED", f"{name} must be an integer from {minimum} to "
                                          f"{MAX_INTEGER}.")
    return v


def _num(v, name):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        raise ModelFileError("MALFORMED", f"{name} must be a number.")
    return float(v)


def _str(v, name):
    if not isinstance(v, str):
        raise ModelFileError("MALFORMED", f"{name} must be a string.")
    return v


def _arr(obj, key, name, shape):
    a = decode_array(obj[key], f"{name}.{key}")
    if a.shape != tuple(shape):
        raise ModelFileError("MALFORMED", f"{name}.{key} has shape {list(a.shape)}; expected "
                                          f"{list(shape)}.")
    return a


# ---------------------------------------------------------------------- steps


def _rowwise_sd(X, ddof):
    mean = X.mean(axis=1, keepdims=True)
    sd = np.sqrt(((X - mean) ** 2).sum(axis=1, keepdims=True) / (X.shape[1] - ddof))
    flat = sd <= CONSTANT_TOL * np.maximum(np.abs(mean), 1.0)
    return mean, np.where(flat, 1.0, sd), flat


def _parse_step(s, i, n_in):
    name = f"steps[{i}]"
    if not isinstance(s, dict) or "type" not in s:
        raise ModelFileError("MALFORMED", f"{name} must be an object with a type.")
    t = _str(s["type"], f"{name}.type")
    common = ("type", "n_in", "n_out")
    if t == "center":
        _members(s, name, (*common, "mean"))
    elif t == "autoscale":
        _members(s, name, (*common, "mean", "scale"))
    elif t == "snv":
        _members(s, name, (*common, "ddof"))
    elif t == "msc":
        _members(s, name, (*common, "reference"))
    elif t == "savgol":
        _members(s, name, (*common, "window", "polyorder", "deriv", "delta", "edges", "kernel",
                           "edge_left", "edge_right"))
    elif t == "detrend":
        _members(s, name, (*common, "order", "basis"))
    elif t == "region":
        _members(s, name, (*common, "ranges"))
    else:
        raise ModelFileError("UNKNOWN_TYPE", f"{name} has unknown type {t!r}.")
    if _int(s["n_in"], f"{name}.n_in", 1) != n_in:
        raise ModelFileError("MALFORMED", f"{name}.n_in is {s['n_in']}; expected {n_in}.")
    n_out = _int(s["n_out"], f"{name}.n_out", 1)
    step = {"type": t}
    if t == "center":
        step["mean"] = _arr(s, "mean", name, [n_in])
    elif t == "autoscale":
        step["mean"] = _arr(s, "mean", name, [n_in])
        step["scale"] = _arr(s, "scale", name, [n_in])
        if np.any(step["scale"] == 0):
            raise ModelFileError("MALFORMED", f"{name}.scale contains zeros.")
    elif t == "snv":
        ddof = _int(s["ddof"], f"{name}.ddof")
        if ddof not in (0, 1) or n_in - ddof < 1:
            raise ModelFileError("MALFORMED", f"{name}.ddof must be 0 or 1 and below n_in.")
        step["ddof"] = ddof
    elif t == "msc":
        ref = _arr(s, "reference", name, [n_in])
        rc = ref - ref.mean()
        if not (rc @ rc) > 0:
            raise ModelFileError("MALFORMED", f"{name}.reference is constant.")
        step["reference"] = ref
    elif t == "savgol":
        w = _int(s["window"], f"{name}.window", 3)
        if w % 2 == 0:
            raise ModelFileError("MALFORMED", f"{name}.window must be odd.")
        for k in ("polyorder", "deriv"):
            _int(s[k], f"{name}.{k}")
        _num(s["delta"], f"{name}.delta")
        _str(s["edges"], f"{name}.edges")
        step["kernel"] = _arr(s, "kernel", name, [w])
        left = decode_array(s["edge_left"], f"{name}.edge_left")
        h = left.shape[0] if left.ndim == 2 else -1
        if h not in (0, (w - 1) // 2) or left.shape != (h, w):
            raise ModelFileError(
                "MALFORMED", f"{name}.edge_left must have shape [0 or {(w - 1) // 2}, {w}]."
            )
        step["edge_left"] = left
        step["edge_right"] = _arr(s, "edge_right", name, [h, w])
        if n_in < w:
            raise ModelFileError("MALFORMED", f"{name}.window is larger than n_in.")
        expected = n_in if h else n_in - (w - 1)
        if n_out != expected:
            raise ModelFileError("MALFORMED", f"{name}.n_out is {n_out}; expected {expected}.")
    elif t == "detrend":
        order = _int(s["order"], f"{name}.order")
        step["basis"] = _arr(s, "basis", name, [n_in, order + 1])
    elif t == "region":
        ranges = s["ranges"]
        if not isinstance(ranges, list) or not ranges:
            raise ModelFileError("MALFORMED", f"{name}.ranges must be a non-empty list.")
        idx, last = [], 0
        for r in ranges:
            if not (isinstance(r, list) and len(r) == 2):
                raise ModelFileError("MALFORMED", f"{name}.ranges entries must be [start, stop].")
            a, b = _int(r[0], f"{name}.ranges"), _int(r[1], f"{name}.ranges")
            if not (last <= a < b <= n_in):
                raise ModelFileError("MALFORMED", f"{name}.ranges must be sorted, disjoint and "
                                                  f"within 0..{n_in}.")
            idx.append(np.arange(a, b))
            last = b
        step["indices"] = np.concatenate(idx)
        if n_out != step["indices"].size:
            raise ModelFileError("MALFORMED", f"{name}.n_out does not match its ranges.")
    if t not in ("savgol", "region") and n_out != n_in:
        raise ModelFileError("MALFORMED", f"{name}.n_out must equal n_in.")
    return step, n_out


def _apply_step(step, X):
    t = step["type"]
    if t == "center":
        return X - step["mean"]
    if t == "autoscale":
        return (X - step["mean"]) / step["scale"]
    if t == "snv":
        mean, sd, _ = _rowwise_sd(X, step["ddof"])
        return (X - mean) / sd
    if t == "msc":
        ref = step["reference"]
        rc = ref - ref.mean()
        xm = X.mean(axis=1)
        b = (X - xm[:, None]) @ rc / (rc @ rc)
        _, _, flat = _rowwise_sd(X, 0)
        flat = flat[:, 0]
        if np.any((b == 0.0) & ~flat):
            rows = np.flatnonzero((b == 0.0) & ~flat).tolist()[:10]
            raise ModelFileError("DEGENERATE_SPECTRUM", f"MSC slope is zero for rows {rows}.")
        a = np.where(flat, xm, xm - b * ref.mean())
        b = np.where(flat, 1.0, b)
        return (X - a[:, None]) / b[:, None]
    if t == "savgol":
        k, left, right = step["kernel"], step["edge_left"], step["edge_right"]
        w = k.size
        c = (w - 1) // 2
        interior = np.lib.stride_tricks.sliding_window_view(X, w, axis=1) @ k
        if left.shape[0] == 0:
            return interior
        n = X.shape[1]
        out = np.empty_like(X)
        out[:, c : n - c] = interior
        out[:, :c] = X[:, :w] @ left.T
        out[:, n - c :] = X[:, n - w :] @ right.T
        return out
    if t == "detrend":
        B = step["basis"]
        return X - (X @ B) @ B.T
    if t == "region":
        return X[:, step["indices"]]
    raise AssertionError(t)


# ---------------------------------------------------------------------- results


@dataclass(frozen=True)
class Result:
    """What a model gives for each spectrum.

    ``predictions`` is (n, m) for regression and, for PLS-DA, the predicted class indicators
    (n, k); ``classes`` holds the predicted labels for PLS-DA and is None otherwise. PCA models
    have no predictions. ``t2_limit`` and ``q_limit`` are the default limit set's;
    ``limit_sets`` maps every set's name to its ``{"t2": {...}, "q": {...}}`` limits.
    """

    predictions: np.ndarray | None
    classes: np.ndarray | None
    scores: np.ndarray
    t2: np.ndarray
    q: np.ndarray
    leverage: np.ndarray
    t2_limit: dict
    q_limit: dict
    limit_sets: dict
    default_limits: str

    def _limits(self, key, confidence, limits):
        table = self.limit_sets[limits or self.default_limits][key]
        c = min(table) if confidence is None else confidence
        if c not in table:
            raise KeyError(f"No limit at confidence {c}; the set has {sorted(table)}.")
        return table[c]

    def t2_reduced(self, confidence=None, limits=None):
        """T² divided by its limit (lowest confidence and default set unless given)."""
        return self.t2 / self._limits("t2", confidence, limits)

    def q_reduced(self, confidence=None, limits=None):
        lim = self._limits("q", confidence, limits)
        return self.q / lim if lim > 0 else np.where(self.q > 0, np.inf, 0.0)

    def outlier(self, confidence=None, limits=None):
        """True where T² or Q exceeds its limit."""
        return (self.t2_reduced(confidence, limits) > 1) | (self.q_reduced(confidence, limits) > 1)


# ---------------------------------------------------------------------- the model


class Model:
    """A verified, parsed model file. Immutable; safe to share between threads."""

    def __init__(self, doc: dict, sha256: str):
        _members(doc, "the file", ("sha256", "format", "format_version", "model_id", "created",
                                   "producer", "axis", "steps", "model", "limits", "metadata",
                                   "extensions"),
                 optional=())  # unknown top-level members are filtered out by loads()
        self.sha256 = sha256
        self.model_id = _str(doc["model_id"], "model_id")
        self.created = _str(doc["created"], "created")
        self.producer = doc["producer"] if isinstance(doc["producer"], dict) else {}
        self.metadata = doc["metadata"] if isinstance(doc["metadata"], dict) else {}
        self.format_version = doc["format_version"]

        ax = doc["axis"]
        _members(ax, "axis", ("unit", "values", "match_tolerance"))
        self.axis_unit = _str(ax["unit"], "axis.unit")
        if self.axis_unit not in UNITS:
            raise ModelFileError("MALFORMED", f"axis.unit {self.axis_unit!r} is not in {UNITS}.")
        values = decode_array(ax["values"], "axis.values")
        if values.ndim != 1 or values.size == 0:
            raise ModelFileError("MALFORMED", "axis.values must be a non-empty vector.")
        d = np.diff(values)
        if values.size > 1 and not (np.all(d > 0) or np.all(d < 0)):
            raise ModelFileError("MALFORMED", "axis.values must be strictly monotonic.")
        self.axis = values
        self.match_tolerance = _num(ax["match_tolerance"], "axis.match_tolerance")
        if self.match_tolerance < 0:
            raise ModelFileError("MALFORMED", "axis.match_tolerance must not be negative.")

        if not isinstance(doc["steps"], list):
            raise ModelFileError("MALFORMED", "steps must be an array.")
        n = values.size
        self._steps = []
        for i, s in enumerate(doc["steps"]):
            step, n = _parse_step(s, i, n)
            self._steps.append(step)
        self._parse_model(doc["model"], n)
        self._parse_limits(doc["limits"])

    # -------------------------------------------------------------- model and limits

    def _parse_model(self, m, p):
        if not isinstance(m, dict) or "type" not in m:
            raise ModelFileError("MALFORMED", "model must be an object with a type.")
        t = _str(m["type"], "model.type")
        base = ("type", "algorithm", "n_components", "n_calibration", "x_mean", "rotations",
                "loadings", "score_variance")
        if t == "pca":
            _members(m, "model", base)
        elif t in ("pls", "pcr"):
            _members(m, "model", (*base, "coefficients", "intercept", "responses"))
        elif t == "plsda":
            _members(m, "model", (*base, "coefficients", "intercept", "classes"))
        else:
            raise ModelFileError("UNKNOWN_TYPE", f"model has unknown type {t!r}.")
        self.type = t
        self.algorithm = _str(m["algorithm"], "model.algorithm")
        A = self.n_components = _int(m["n_components"], "model.n_components", 1)
        self.n_calibration = _int(m["n_calibration"], "model.n_calibration", 2)
        self._x_mean = _arr(m, "x_mean", "model", [p])
        self._R = _arr(m, "rotations", "model", [p, A])
        self._P = _arr(m, "loadings", "model", [p, A])
        self._sv = _arr(m, "score_variance", "model", [A])
        if not np.all(self._sv > 0):
            raise ModelFileError("MALFORMED", "model.score_variance must be positive.")
        self.responses = self.classes = None
        if t != "pca":
            labels_key = "classes" if t == "plsda" else "responses"
            labels = m[labels_key]
            strings = isinstance(labels, list) and all(isinstance(x, str) for x in labels)
            if not (strings and labels):
                raise ModelFileError("MALFORMED", f"model.{labels_key} must be a list of strings.")
            k = len(labels)
            if t == "plsda" and k < 2:
                raise ModelFileError("MALFORMED", "model.classes needs at least 2 classes.")
            self._B = _arr(m, "coefficients", "model", [p, k])
            self._b0 = _arr(m, "intercept", "model", [k])
            if t == "plsda":
                self.classes = list(labels)
            else:
                self.responses = list(labels)

    def _parse_limits(self, lim):
        _members(lim, "limits", ("sets", "parameters"))
        sets = lim["sets"]
        if not isinstance(sets, list) or not sets:
            raise ModelFileError("MALFORMED", "limits.sets must be a non-empty list.")
        self.limit_sets = {}
        self.limit_methods = {}
        self.limit_notes = {}
        for i, st in enumerate(sets):
            name = f"limits.sets[{i}]"
            _members(st, name, ("name", "t2", "q", "notes"))
            set_name = _str(st["name"], f"{name}.name")
            if not set_name or set_name in self.limit_sets:
                raise ModelFileError("MALFORMED", f"{name}.name must be non-empty and unique.")
            out = {}
            for key in ("t2", "q"):
                entries = st[key]
                if not isinstance(entries, list) or not entries:
                    raise ModelFileError("MALFORMED", f"{name}.{key} must be a non-empty list.")
                levels = {}
                for j, e in enumerate(entries):
                    en = f"{name}.{key}[{j}]"
                    _members(e, en, ("confidence", "method", "value"))
                    c = _num(e["confidence"], f"{en}.confidence")
                    if not 0 < c < 1 or (levels and c <= max(levels)):
                        raise ModelFileError("MALFORMED", f"{name}.{key} confidences must "
                                                          "increase within (0, 1).")
                    levels[c] = (_num(e["value"], f"{en}.value"), _str(e["method"], f"{en}.method"))
                out[key] = levels
            if set(out["t2"]) != set(out["q"]):
                raise ModelFileError("MALFORMED", f"{name}: t2 and q must list the same levels.")
            self.limit_sets[set_name] = {k: {c: v for c, (v, _) in out[k].items()}
                                         for k in ("t2", "q")}
            self.limit_methods[set_name] = {k: {c: mth for c, (_, mth) in out[k].items()}
                                            for k in ("t2", "q")}
            self.limit_notes[set_name] = _str(st["notes"], f"{name}.notes")
        self.default_limits = _str(sets[0]["name"], "limits.sets[0].name")
        self.t2_limit = dict(self.limit_sets[self.default_limits]["t2"])
        self.q_limit = dict(self.limit_sets[self.default_limits]["q"])
        if not isinstance(lim["parameters"], dict):
            raise ModelFileError("MALFORMED", "limits.parameters must be an object.")
        self.limit_parameters = lim["parameters"]

    # -------------------------------------------------------------- applying

    @property
    def n_points(self) -> int:
        return self.axis.size

    def preprocess(self, spectra, axis=None, check_axis: bool = True) -> np.ndarray:
        """The spectra after the model's preprocessing steps (§10, steps 1-4)."""
        X = np.array(spectra, dtype=np.float64, ndmin=2, copy=True)
        if X.ndim != 2:
            raise ModelFileError("SHAPE_MISMATCH", "Spectra must be a 2-D array, one per row.")
        if not np.all(np.isfinite(X)):
            raise ModelFileError("NON_FINITE_INPUT", "The spectra contain NaN or infinite values.")
        if X.shape[1] != self.n_points:
            raise ModelFileError("SHAPE_MISMATCH", f"Spectra have {X.shape[1]} points; the model "
                                                   f"expects {self.n_points}.")
        if axis is None:
            if check_axis:
                raise ModelFileError("AXIS_MISMATCH", "No axis given; pass the spectra's axis or "
                                                      "turn the axis check off explicitly.")
        else:
            a = np.asarray(axis, dtype=np.float64).ravel()
            if a.size != self.n_points or not np.all(np.isfinite(a)) or (
                np.max(np.abs(a - self.axis)) > self.match_tolerance
            ):
                raise ModelFileError("AXIS_MISMATCH", "The spectra's axis does not match the "
                                                      "model's.")
        for step in self._steps:
            X = _apply_step(step, X)
        return X

    def apply(self, spectra, axis=None, check_axis: bool = True) -> Result:
        """Predictions (or classes), scores, T², Q, leverage and limits for each spectrum."""
        X = self.preprocess(spectra, axis, check_axis)
        Xc = X - self._x_mean
        T = Xc @ self._R
        t2 = (T * T / self._sv).sum(axis=1)
        E = Xc - T @ self._P.T
        q = (E * E).sum(axis=1)
        n = self.n_calibration
        lev = 1.0 / n + t2 / (n - 1)
        pred = classes = None
        if self.type != "pca":
            pred = X @ self._B + self._b0
            if self.type == "plsda":
                classes = np.asarray(self.classes, dtype=object)[np.argmax(pred, axis=1)]
        sets = {k: {"t2": dict(v["t2"]), "q": dict(v["q"])} for k, v in self.limit_sets.items()}
        return Result(pred, classes, T, t2, q, lev, dict(self.t2_limit), dict(self.q_limit),
                      sets, self.default_limits)


def loads(data: bytes) -> Model:
    """Verify and parse a model file's bytes."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("loads() takes the file's bytes.")
    data = bytes(data)
    verify(data)
    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates,
                         parse_constant=_no_constants, parse_float=_parse_float,
                         parse_int=_parse_int)
    except UnicodeDecodeError:
        raise ModelFileError("MALFORMED", "The file is not valid UTF-8.") from None
    except json.JSONDecodeError as e:
        raise ModelFileError("MALFORMED", f"Invalid JSON: {e}.") from None
    except RecursionError:
        raise ModelFileError(
            "MALFORMED", f"Values are nested more than {MAX_DEPTH} deep."
        ) from None
    _check_depth(doc)
    if not isinstance(doc, dict):
        raise ModelFileError("MALFORMED", "The file is not a JSON object.")
    if doc.get("format") != FORMAT:
        raise ModelFileError("MALFORMED", f"format must be {FORMAT!r}.")
    version = doc.get("format_version")
    parts = version.split(".") if isinstance(version, str) else []
    if len(parts) != 2 or not all(p.isascii() and p.isdigit() for p in parts):
        raise ModelFileError("MALFORMED", "format_version must be 'MAJOR.MINOR'.")
    if int(parts[0]) != FORMAT_MAJOR:
        raise ModelFileError("UNSUPPORTED_VERSION", f"Format {version} is not supported; this "
                                                    f"runtime reads major version {FORMAT_MAJOR}.")
    known = {k: v for k, v in doc.items() if k in TOP_LEVEL}  # newer minor versions may add more
    return Model(known, doc["sha256"])


def load(path) -> Model:
    """Verify and parse a model file."""
    return loads(Path(path).read_bytes())
