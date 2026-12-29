"""SpectralPipeline: preprocessing, a model and its confidence limits in one estimator."""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted, validate_data

from ._axis import Axis, as_axis
from .diagnostics import CV_METHOD, cv_limit, q_limit
from .models import PLS


@dataclass(frozen=True)
class Diagnostics:
    """Diagnostics of a set of spectra against a fitted pipeline.

    ``t2_limit`` and ``q_limit`` map each confidence level to its limit, from the limit set
    named in ``limits`` ("theoretical" or "cross-validated"). ``t2_reduced`` and ``q_reduced``
    are T²/limit and Q/limit at the first (lowest) confidence level, and ``outlier`` is True where
    either exceeds 1.
    """

    scores: np.ndarray
    t2: np.ndarray
    q: np.ndarray
    leverage: np.ndarray
    t2_limit: dict
    q_limit: dict
    t2_method: str
    q_method: str
    limits: str = "theoretical"

    @property
    def confidence(self) -> float:
        return min(self.t2_limit)

    @property
    def t2_reduced(self) -> np.ndarray:
        return self.t2 / self.t2_limit[self.confidence]

    @property
    def q_reduced(self) -> np.ndarray:
        lim = self.q_limit[self.confidence]
        return self.q / lim if lim > 0 else np.where(self.q > 0, np.inf, 0.0)

    @property
    def outlier(self) -> np.ndarray:
        return (self.t2_reduced > 1) | (self.q_reduced > 1)


def _takes_axis(step) -> bool:
    return "axis" in inspect.signature(step.fit).parameters


def _model_has(name):
    def check(self):
        model = self.model if hasattr(self.model, "fit") else PLS()
        return hasattr(model, name)

    return check


class SpectralPipeline(BaseEstimator):
    """Preprocessing steps, a latent-variable model and its T² and Q limits.

    Parameters
    ----------
    steps : list of (name, transformer), default=()
        Applied in order. Steps whose ``fit`` takes ``axis`` receive the axis as it stands after
        the previous steps.
    model : PCA, PLS, PCR or PLSDA, default=None
        None means ``PLS(n_components=2)``.
    axis : Axis or array-like, default=None
        The spectra's axis; None means column indices.
    confidence : tuple of float, default=(0.95, 0.99)
        Confidence levels of the stored limits (decision C-11).
    t2_method : str, default="f-new-observation"
        T² limit for new spectra (decision C-9).
    q_method : str, default="jackson-mudholkar"
        Q limit (decision C-10).
    limits_cv : cross-validation splitter, default=None
        If given, a second set of limits is fitted from cross-validated T² and Q values: each
        spectrum's values come from a pipeline fitted without it, and each limit is an order
        statistic of them (decision C-18). The theoretical limits stay the default.

    Parameters of the steps and the model are set with ``<step name>__<param>`` and
    ``model__<param>``, as in scikit-learn.

    Attributes
    ----------
    steps_ : list of (name, transformer)
        The fitted steps (clones of ``steps``).
    model_ : the fitted model
    axis_ : Axis
        The input axis; ``model_axis_`` is the axis the model sees after the steps.
    t2_limit_, q_limit_ : dict
        Theoretical limits per confidence level; ``q_method_`` gives the Q method actually used
        per level (decision D-013).
    cv_t2_, cv_q_ : ndarray or None
        Cross-validated T² and Q values, when ``limits_cv`` is set.
    cv_t2_limit_, cv_q_limit_ : dict or None
        The cross-validated limits per confidence level.
    """

    def __init__(self, steps=(), model=None, axis=None, confidence=(0.95, 0.99),
                 t2_method="f-new-observation", q_method="jackson-mudholkar", limits_cv=None):
        self.steps = steps
        self.model = model
        self.axis = axis
        self.confidence = confidence
        self.t2_method = t2_method
        self.q_method = q_method
        self.limits_cv = limits_cv

    # ------------------------------------------------------------------ parameters

    def get_params(self, deep=True):
        params = super().get_params(deep=False)
        if not deep:
            return params
        for name, step in self._named_steps():
            params[name] = step
            if hasattr(step, "get_params"):
                for key, value in step.get_params(deep=True).items():
                    params[f"{name}__{key}"] = value
        if hasattr(self.model, "get_params"):
            for key, value in self.model.get_params(deep=True).items():
                params[f"model__{key}"] = value
        return params

    def _named_steps(self):
        """The (name, step) pairs of ``steps``, or none if ``steps`` is not such a list yet."""
        if self.steps is None or isinstance(self.steps, (str, bytes)):
            return []
        try:
            pairs = list(self.steps)
        except TypeError:
            return []
        if all(isinstance(s, tuple) and len(s) == 2 and isinstance(s[0], str) for s in pairs):
            return pairs
        return []

    def set_params(self, **params):
        own = {k: params.pop(k) for k in list(params) if k in self._get_param_names()}
        if own:
            super().set_params(**own)
        names = [n for n, _ in self._named_steps()]
        nested = {}
        for key, value in params.items():
            head, _, rest = key.partition("__")
            if head in names and not rest:
                self.steps = [(n, value if n == head else s) for n, s in self.steps]
            elif head in names or head == "model":
                nested.setdefault(head, {})[rest] = value
            else:
                raise ValueError(f"Invalid parameter {key!r} for {type(self).__name__}.")
        for head, sub in nested.items():
            if head == "model":
                if self.model is None:
                    self.model = PLS()
                self.model.set_params(**sub)
            else:
                dict(self.steps)[head].set_params(**sub)
        return self

    # ------------------------------------------------------------------ fitting

    def _check_steps(self):
        if self.steps is not None and len(list(self.steps)) and not self._named_steps():
            raise ValueError("steps must be a list of (name, transformer) pairs.")
        names = [n for n, _ in self._named_steps()]
        if len(set(names)) != len(names):
            raise ValueError(f"Step names must be unique; got {names}.")
        bad = [n for n in names if n == "model" or "__" in n]
        if bad:
            raise ValueError(f"Invalid step names {bad}: 'model' and '__' are reserved.")

    def fit(self, X, y=None, groups=None):
        """Fit the steps, the model and its limits; ``groups`` reaches ``limits_cv`` only."""
        X0, y = self._fit_steps_and_model(X, y)
        model = self.model_
        levels = self._levels()
        self.t2_limit_ = {c: model.t2_limit(c, self.t2_method) for c in levels}
        self.q_limit_, self.q_method_ = {}, {}
        for c in levels:
            self.q_limit_[c], self.q_method_[c] = q_limit(
                model.residual_eigenvalues_, model.q_calibration_, c, self.q_method
            )
        self.cv_t2_ = self.cv_q_ = self.cv_t2_limit_ = self.cv_q_limit_ = None
        if self.limits_cv is not None:
            self._fit_cv_limits(X0, y, groups, levels)
        return self

    def _levels(self):
        levels = tuple(sorted(float(c) for c in self.confidence))
        if not levels:
            raise ValueError("confidence needs at least one level.")
        return levels

    def _fit_fold(self, X, y=None):
        """Fit for one cross-validation fold: the steps and the model, without any limits."""
        self._fit_steps_and_model(X, y, fold=True)
        return self

    def _fit_steps_and_model(self, X, y, fold=False):
        self._check_steps()
        X = validate_data(self, X, reset=True, dtype=np.float64)
        if y is not None:
            y = np.asarray(y)
        X0 = X
        ax = as_axis(self.axis, X.shape[1])
        self.axis_ = ax
        fitted = []
        for name, step in self.steps or ():
            est = clone(step)
            if _takes_axis(est):
                est.fit(X, y, axis=ax)
            else:
                est.fit(X, y)
            X = est.transform(X)
            ax = est.get_axis_out(ax) if hasattr(est, "get_axis_out") else Axis.indices(X.shape[1])
            fitted.append((name, est))
        self.steps_ = fitted
        self.model_axis_ = ax
        model = clone(self.model) if self.model is not None else PLS()
        if fold and hasattr(model, "_skip_residual_eigenvalues"):
            model._skip_residual_eigenvalues = True
        if y is None and not hasattr(model, "transform"):
            raise ValueError(
                f"{type(model).__name__} requires y to be passed, but the target y is None."
            )
        if y is None:
            model.fit(X)
        else:
            model.fit(X, y)
        self.model_ = model
        return X0, y

    def _fit_cv_limits(self, X, y, groups, levels):
        inner = clone(self).set_params(limits_cv=None)
        t2, q = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the final fit has already warned
            for train, test in self.limits_cv.split(X, y, groups):
                fold = clone(inner)._fit_fold(X[train], None if y is None else y[train])
                Xp = fold._preprocess(X[test])
                t2.append(fold.model_.hotelling_t2(Xp))
                q.append(fold.model_.q_residuals(Xp))
        self.cv_t2_ = np.concatenate(t2)
        self.cv_q_ = np.concatenate(q)
        self.cv_t2_limit_ = {c: cv_limit(self.cv_t2_, c) for c in levels}
        self.cv_q_limit_ = {c: cv_limit(self.cv_q_, c) for c in levels}
        self.limits_cv_description_ = repr(self.limits_cv)

    def _preprocess(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64)
        for _, est in self.steps_:
            X = est.transform(X)
        return X

    def preprocess(self, X) -> np.ndarray:
        """Apply the fitted preprocessing steps only."""
        return self._preprocess(X)

    # ------------------------------------------------------------------ model methods

    @available_if(_model_has("predict"))
    def predict(self, X):
        Xp = self._preprocess(X)
        return self.model_.predict(Xp)

    @available_if(_model_has("predict_components"))
    def predict_components(self, X):
        """Predictions for 1..n_components components, shape (n, A, n_targets)."""
        Xp = self._preprocess(X)
        return self.model_.predict_components(Xp)

    @available_if(_model_has("decision_function"))
    def decision_function(self, X):
        Xp = self._preprocess(X)
        return self.model_.decision_function(Xp)

    @available_if(_model_has("transform"))
    def transform(self, X):
        Xp = self._preprocess(X)
        return self.model_.transform(Xp)

    @available_if(_model_has("transform"))
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    @available_if(_model_has("score"))
    def score(self, X, y):
        Xp = self._preprocess(X)
        return self.model_.score(Xp, y)

    @property
    def classes_(self):
        check_is_fitted(self)
        return self.model_.classes_

    def scores(self, X) -> np.ndarray:
        Xp = self._preprocess(X)
        return self.model_.scores(Xp)

    def diagnose(self, X, limits: str = "theoretical") -> Diagnostics:
        """Scores, T², Q, leverage and limits for new spectra.

        ``limits`` chooses the limit set: "theoretical" (the default) or "cross-validated"
        (needs ``limits_cv``).
        """
        Xp = self._preprocess(X)
        m = self.model_
        if limits == "theoretical":
            t2_lim, q_lim = dict(self.t2_limit_), dict(self.q_limit_)
            t2_method, q_method = self.t2_method, self.q_method_[min(self.q_method_)]
        elif limits == "cross-validated":
            if self.cv_t2_limit_ is None:
                raise ValueError("No cross-validated limits: fit with limits_cv set.")
            t2_lim, q_lim = dict(self.cv_t2_limit_), dict(self.cv_q_limit_)
            t2_method = q_method = CV_METHOD
        else:
            raise ValueError(f"limits must be 'theoretical' or 'cross-validated'; got {limits!r}.")
        return Diagnostics(
            scores=m.scores(Xp), t2=m.hotelling_t2(Xp), q=m.q_residuals(Xp),
            leverage=m.leverage(Xp), t2_limit=t2_lim, q_limit=q_lim,
            t2_method=t2_method, q_method=q_method, limits=limits,
        )

    def diagnose_calibration(self) -> Diagnostics:
        """Diagnostics of the calibration samples, with the Beta-based T² limit (decision C-9)."""
        check_is_fitted(self)
        m = self.model_
        t2 = m.t2_calibration_
        n = m.n_calibration_
        return Diagnostics(
            scores=m.x_scores_, t2=t2, q=m.q_calibration_,
            leverage=1.0 / n + t2 / (n - 1),
            t2_limit={c: m.t2_limit(c, "beta-calibration") for c in self.t2_limit_},
            q_limit=dict(self.q_limit_), t2_method="beta-calibration",
            q_method=self.q_method_[min(self.q_method_)],
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        model = self.model if hasattr(self.model, "__sklearn_tags__") else PLS()
        mt = model.__sklearn_tags__()
        tags.estimator_type = mt.estimator_type
        tags.target_tags = mt.target_tags
        tags.classifier_tags = mt.classifier_tags
        tags.regressor_tags = mt.regressor_tags
        tags.transformer_tags = mt.transformer_tags
        steps = self._named_steps()
        if steps and hasattr(steps[0][1], "__sklearn_tags__"):
            tags.input_tags = steps[0][1].__sklearn_tags__().input_tags
        return tags
