"""Writing model files (docs/model-format.md) from fitted pipelines."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.utils.validation import check_is_fitted

from . import __version__
from ._format import DIGEST_END, DIGEST_START, FORMAT, FORMAT_VERSION, encode_array, seal
from .diagnostics import CV_METHOD
from .models import PCA, PCR, PLS, PLSDA
from .pipeline import SpectralPipeline
from .preprocessing import MSC, SNV, Autoscale, Detrend, MeanCenter, RegionSelect, SavitzkyGolay


def _step(est, n_in: int) -> tuple[dict, int]:
    if isinstance(est, MeanCenter):
        d = {"type": "center", "mean": encode_array(est.mean_)}
    elif isinstance(est, Autoscale):
        d = {"type": "autoscale", "mean": encode_array(est.mean_),
             "scale": encode_array(est.scale_)}
    elif isinstance(est, SNV):
        d = {"type": "snv", "ddof": int(est.ddof)}
    elif isinstance(est, MSC):
        d = {"type": "msc", "reference": encode_array(est.reference_)}
    elif isinstance(est, SavitzkyGolay):
        d = {"type": "savgol", "window": int(est.window), "polyorder": int(est.polyorder),
             "deriv": int(est.deriv), "delta": float(est.delta_), "edges": est.edges,
             "kernel": encode_array(est.kernel_), "edge_left": encode_array(est.edge_left_),
             "edge_right": encode_array(est.edge_right_)}
    elif isinstance(est, Detrend):
        d = {"type": "detrend", "order": int(est.order), "basis": encode_array(est.basis_)}
    elif isinstance(est, RegionSelect):
        d = {"type": "region", "ranges": [list(r) for r in est.ranges_]}
    else:
        raise TypeError(f"{type(est).__name__} cannot be saved in a model file.")
    n_out = len(est.get_axis_out(np.arange(n_in, dtype=float)))
    return {"type": d.pop("type"), "n_in": n_in, "n_out": n_out, **d}, n_out


def _model(m, responses) -> dict:
    base = {
        "n_components": int(m.x_rotations_.shape[1]),
        "n_calibration": int(m.n_calibration_),
        "x_mean": encode_array(m.x_mean_),
        "rotations": encode_array(m.x_rotations_),
        "loadings": encode_array(m.x_loadings_),
        "score_variance": encode_array(m.score_variance_),
    }
    if isinstance(m, PCA):
        return {"type": "pca", "algorithm": m.algorithm, **base}
    if isinstance(m, PLSDA):
        return {"type": "plsda", "algorithm": m.algorithm, **base,
                "coefficients": encode_array(m.pls_.coef_.T),
                "intercept": encode_array(m.pls_.intercept_),
                "classes": [str(c) for c in m.classes_]}
    if isinstance(m, (PLS, PCR)):
        k = m.coef_.shape[0]
        if responses is None:
            responses = ["y"] if k == 1 else [f"y{i + 1}" for i in range(k)]
        if len(responses) != k:
            raise ValueError(f"{len(responses)} response names for a model with {k} responses.")
        return {"type": "pcr" if isinstance(m, PCR) else "pls",
                "algorithm": getattr(m, "algorithm", "svd"), **base,
                "coefficients": encode_array(m.coef_.T),
                "intercept": encode_array(m.intercept_),
                "responses": [str(r) for r in responses]}
    raise TypeError(f"{type(m).__name__} cannot be saved in a model file.")


def _limit_sets(pipeline, levels) -> list:
    sets = [{
        "name": "theoretical",
        "t2": [{"confidence": c, "method": pipeline.t2_method,
                "value": float(pipeline.t2_limit_[c])} for c in levels],
        "q": [{"confidence": c, "method": pipeline.q_method_[c],
               "value": float(pipeline.q_limit_[c])} for c in levels],
        "notes": "",
    }]
    if getattr(pipeline, "cv_t2_limit_", None) is not None:
        n = int(pipeline.cv_t2_.size)
        sets.append({
            "name": "cross-validated",
            "t2": [{"confidence": c, "method": CV_METHOD,
                    "value": float(pipeline.cv_t2_limit_[c])} for c in levels],
            "q": [{"confidence": c, "method": CV_METHOD,
                   "value": float(pipeline.cv_q_limit_[c])} for c in levels],
            "notes": (f"{n} cross-validated values from {pipeline.limits_cv_description_}; each "
                      "limit is the ceil(c(N+1))-th smallest"),
        })
    return sets


def dumps_model(pipeline: SpectralPipeline, *, metadata: dict | None = None,
                match_tolerance: float | None = None, model_id: str | None = None,
                created: str | None = None) -> bytes:
    """The model file's bytes for a fitted SpectralPipeline.

    Parameters
    ----------
    metadata : dict, optional
        Free-form, JSON-serialisable description. ``metadata["responses"]``, a list of
        ``{"name", "unit"}``, also names the model's responses.
    match_tolerance : float, optional
        Allowed axis difference at run time, in axis units; by default 1e-6 of the mean axis
        spacing (decision C-14).
    model_id, created : str, optional
        Fixed values for reproducible files (golden tests); by default a random UUID and now.
    """
    if not isinstance(pipeline, SpectralPipeline):
        raise TypeError("dumps_model takes a fitted SpectralPipeline.")
    check_is_fitted(pipeline)
    metadata = dict(metadata or {})
    ax = pipeline.axis_
    if match_tolerance is None:
        spacing = abs(ax.mean_spacing()) or 1.0
        match_tolerance = 1e-6 * spacing
    steps, n = [], len(ax)
    for _, est in pipeline.steps_:
        d, n = _step(est, n)
        steps.append(d)
    names = None
    if isinstance(metadata.get("responses"), list):
        names = [r["name"] if isinstance(r, dict) else str(r) for r in metadata["responses"]]
    model = pipeline.model_
    levels = sorted(pipeline.t2_limit_)
    lam = model.residual_eigenvalues_
    q_cal = model.q_calibration_
    body = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "model_id": model_id or str(uuid.uuid4()),
        "created": created or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "producer": {"name": "herschel", "version": __version__},
        "axis": {"unit": ax.unit, "values": encode_array(ax.values),
                 "match_tolerance": float(match_tolerance)},
        "steps": steps,
        "model": _model(model, names),
        "limits": {
            "sets": _limit_sets(pipeline, levels),
            "parameters": {
                "n_calibration": int(model.n_calibration_),
                "n_components": int(model.x_rotations_.shape[1]),
                "theta": [float((lam**k).sum()) for k in (1, 2, 3)],
                "q_mean": float(q_cal.mean()),
                "q_variance": float(q_cal.var(ddof=1)) if q_cal.size > 1 else 0.0,
            },
        },
        "metadata": metadata,
        "extensions": {},
    }
    return seal(body)


def save_model(pipeline: SpectralPipeline, path, **kwargs) -> str:
    """Write a fitted SpectralPipeline to a model file; returns its SHA-256 digest."""
    data = dumps_model(pipeline, **kwargs)
    Path(path).write_bytes(data)
    return data[DIGEST_START:DIGEST_END].decode("ascii")
