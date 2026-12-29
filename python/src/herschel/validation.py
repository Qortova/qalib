"""Cross-validation splits, RMSECV per number of components, and choosing that number.

Split rules follow decision C-7; selection rules decision C-8.

References
----------
Haaland DM, Thomas EV (1988) Anal Chem 60:1193-1202. (F-test, α = 0.25)
van der Voet H (1994) Chemom Intell Lab Syst 25:313-323. (randomisation test)
Hastie T, Tibshirani R, Friedman J (2009) The Elements of Statistical Learning, 2nd ed., §7.10.
(one-standard-error rule)
Mevik BH, Cederkvist HR (2004) J Chemometrics 18:422-429. (MSEP estimates)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.base import clone, is_classifier

# ---------------------------------------------------------------------- splitters


def _units(n: int, groups):
    """Sample indices grouped into units: one per sample, or one per group (first appearance)."""
    if groups is None:
        return [np.array([i]) for i in range(n)]
    g = np.asarray(groups)
    if g.shape[0] != n:
        raise ValueError(f"groups has {g.shape[0]} entries for {n} samples.")
    _, first, inverse = np.unique(g, return_index=True, return_inverse=True)
    order = np.argsort(first)
    return [np.flatnonzero(inverse == k) for k in order]


def _block_sizes(n_units: int, k: int):
    """Sizes of k contiguous blocks; the first n mod k blocks get one extra unit."""
    base, extra = divmod(n_units, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


class _Splitter:
    n_repeats = 1

    def _check(self, n_units):
        k = self.n_splits
        if not isinstance(k, (int, np.integer)) or k < 2:
            raise ValueError(f"n_splits must be an integer >= 2; got {k!r}.")
        if k > n_units:
            raise ValueError(f"n_splits = {k} is more than the {n_units} samples or groups.")

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats

    def _folds(self, units, assignment, n_folds):
        all_idx = np.arange(sum(u.size for u in units))
        for f in range(n_folds):
            test = np.sort(np.concatenate([units[i] for i in np.flatnonzero(assignment == f)]))
            yield np.setdiff1d(all_idx, test, assume_unique=True), test

    def split(self, X, y=None, groups=None):
        units = _units(len(X), groups)
        self._check(len(units))
        for assignment in self._assignments(len(units)):
            yield from self._folds(units, assignment, self.n_splits)

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({args})"


class ContiguousBlocks(_Splitter):
    """Consecutive blocks of samples (or groups) in the given order."""

    def __init__(self, n_splits: int = 10):
        self.n_splits = n_splits

    def _assignments(self, n_units):
        yield np.repeat(np.arange(self.n_splits), _block_sizes(n_units, self.n_splits))


class Interleaved(_Splitter):
    """Sample (or group) i goes to fold i mod n_splits."""

    def __init__(self, n_splits: int = 10):
        self.n_splits = n_splits

    def _assignments(self, n_units):
        yield np.arange(n_units) % self.n_splits


class RandomSubsets(_Splitter):
    """A seeded random partition into n_splits folds, repeated n_repeats times.

    Each repeat shuffles the samples (or groups) with NumPy's PCG64 generator and cuts them into
    contiguous blocks with the same sizes as ContiguousBlocks.
    """

    def __init__(self, n_splits: int = 10, n_repeats: int = 1, seed: int = 0):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.seed = seed

    def _assignments(self, n_units):
        if not isinstance(self.n_repeats, (int, np.integer)) or self.n_repeats < 1:
            raise ValueError(f"n_repeats must be a positive integer; got {self.n_repeats!r}.")
        rng = np.random.Generator(np.random.PCG64(self.seed))
        blocks = np.repeat(np.arange(self.n_splits), _block_sizes(n_units, self.n_splits))
        for _ in range(self.n_repeats):
            assignment = np.empty(n_units, dtype=int)
            assignment[rng.permutation(n_units)] = blocks
            yield assignment


class LeaveOneOut(_Splitter):
    """One sample (or one group) out at a time."""

    def get_n_splits(self, X=None, y=None, groups=None):
        if X is None:
            raise ValueError("LeaveOneOut needs X to know the number of splits.")
        return len(_units(len(X), groups))

    def split(self, X, y=None, groups=None):
        units = _units(len(X), groups)
        if len(units) < 2:
            raise ValueError("LeaveOneOut needs at least 2 samples or groups.")
        yield from self._folds(units, np.arange(len(units)), len(units))

    def __repr__(self):
        return "LeaveOneOut()"


# ---------------------------------------------------------------------- cross-validation


@dataclass(frozen=True)
class CVResult:
    """Cross-validation of 1..A components.

    Arrays are indexed [component - 1, response]; ``predictions`` is
    [repeat, sample, component - 1, response] and ``fold_mse`` [fold, component - 1, response].
    ``rmsecv0`` is the RMSECV of predicting the training mean (no components).
    """

    n_components: np.ndarray
    press: np.ndarray
    rmsecv: np.ndarray
    bias: np.ndarray
    r2: np.ndarray
    rmsecv0: np.ndarray
    predictions: np.ndarray
    fold_mse: np.ndarray
    y: np.ndarray
    cv: str


def _set_components(est, A):
    params = est.get_params(deep=True)
    key = "model__n_components" if "model__n_components" in params else "n_components"
    est.set_params(**{key: A})
    return est


def cross_validate_components(estimator, X, y, cv=None, max_components=None, groups=None):
    """RMSECV and related figures for every number of components up to ``max_components``.

    The whole estimator (preprocessing included) is refitted in each fold (decision C-7). One fit
    per fold gives every number of components at once, because components are nested.
    RMSECV is ``sqrt(PRESS / n)``; with repeated random subsets, PRESS is averaged over repeats.
    """
    if is_classifier(estimator):
        raise TypeError("cross_validate_components is for regression models.")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Y = y.reshape(-1, 1) if y.ndim == 1 else y
    n = X.shape[0]
    if Y.shape[0] != n:
        raise ValueError(f"X has {n} samples but y has {Y.shape[0]}.")
    cv = ContiguousBlocks(10) if cv is None else cv
    if max_components is None:
        params = estimator.get_params(deep=True)
        max_components = params.get("model__n_components", params.get("n_components"))
    A = int(max_components)
    reps = getattr(cv, "n_repeats", 1)
    splits = list(cv.split(X, y, groups))
    per_rep = len(splits) // reps
    pred = np.full((reps, n, A, Y.shape[1]), np.nan)
    pred0 = np.full((reps, n, Y.shape[1]), np.nan)
    fold_mse = np.empty((len(splits), A, Y.shape[1]))
    for f, (train, test) in enumerate(splits):
        r = f // per_rep
        est = _set_components(clone(estimator), A)
        getattr(est, "_fit_fold", est.fit)(X[train], y[train])  # a pipeline skips its limits
        pc = est.predict_components(X[test])
        pred[r, test] = pc
        pred0[r, test] = Y[train].mean(axis=0)
        fold_mse[f] = np.mean((pc - Y[test][:, None, :]) ** 2, axis=0)
    if np.isnan(pred).any():
        raise ValueError("The splits do not leave every sample out exactly once per repeat.")
    err = pred - Y[None, :, None, :]
    press = np.mean(np.sum(err**2, axis=1), axis=0)  # (A, m), averaged over repeats
    press0 = np.mean(np.sum((pred0 - Y[None]) ** 2, axis=1), axis=0)
    sst = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
    return CVResult(
        n_components=np.arange(1, A + 1), press=press, rmsecv=np.sqrt(press / n),
        bias=np.mean(err, axis=(0, 1)), r2=1.0 - press / sst, rmsecv0=np.sqrt(press0 / n),
        predictions=pred, fold_mse=fold_mse, y=Y, cv=repr(cv),
    )


# ---------------------------------------------------------------------- selection

RULES = ("onesigma", "min", "first-local-min", "haaland-thomas", "randomization")


def select_n_components(result: CVResult, rule: str = "onesigma", response=None,
                        alpha=None, n_permutations: int = 999, seed: int = 0) -> int:
    """Choose a number of components from a cross-validation result (decision C-8).

    Parameters
    ----------
    rule : str
        "onesigma": fewest components whose CV mean squared error is within one standard error
        of the minimum; the standard error comes from the fold-level errors (Hastie, Tibshirani
        & Friedman 2009).
        "min": the minimum RMSECV. "first-local-min": the first component count after which
        RMSECV rises.
        "haaland-thomas": fewest components with ``PRESS(a)/PRESS_min < F(1-α; n, n)``,
        α = 0.25 by default (Haaland & Thomas 1988).
        "randomization": fewest components whose squared CV errors are not significantly larger
        than those at the minimum, by a paired sign-flip randomisation test, α = 0.05 by
        default (van der Voet 1994).
    response : int or None
        Use one response; None sums the errors over all responses.
    """
    sl = slice(None) if response is None else slice(response, response + 1)
    press = result.press[:, sl].sum(axis=1)
    a_min = int(np.argmin(press))
    if rule == "min":
        return a_min + 1
    if rule == "first-local-min":
        rises = np.flatnonzero(np.diff(press) > 0)
        return int(rises[0]) + 1 if rises.size else len(press)
    if rule == "onesigma":
        fm = result.fold_mse[:, :, sl].sum(axis=2)  # (folds, A)
        se = fm[:, a_min].std(ddof=1) / np.sqrt(fm.shape[0])
        mse = fm.mean(axis=0)
        return int(np.flatnonzero(mse <= mse[a_min] + se)[0]) + 1
    n = result.y.shape[0]
    if rule == "haaland-thomas":
        cutoff = stats.f.ppf(1.0 - (0.25 if alpha is None else alpha), n, n)
        return int(np.flatnonzero(press / press[a_min] < cutoff)[0]) + 1
    if rule == "randomization":
        a_lvl = 0.05 if alpha is None else alpha
        e2 = ((result.predictions[..., sl] - result.y[None, :, None, sl]) ** 2).sum(-1).mean(0)
        rng = np.random.Generator(np.random.PCG64(seed))
        signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
        for a in range(a_min + 1):
            d = e2[:, a] - e2[:, a_min]
            observed = d.mean()
            if observed <= 0:
                return a + 1
            p_value = (1 + np.sum((signs @ d) / n >= observed)) / (n_permutations + 1)
            if p_value > a_lvl:
                return a + 1
        return a_min + 1
    raise ValueError(f"Unknown rule {rule!r}; expected one of {RULES}.")
