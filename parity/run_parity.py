"""Parity reports: Herschel against scikit-learn, R pls, R mdatools and published results.

    python parity/run_parity.py            (from the repository root, with the python/ venv)

Needs R with the packages pls and mdatools, and the datasets in .cache/datasets/ (see
datasets/registry.json; parity/r/export_datasets.R exports the R-bundled ones). Writes one report
per dataset to parity/reports/ and a summary to parity/reports/README.md.

The open implementations are black boxes: they are run, never read (decision D-003).
Tolerances are decisions T-2 (same algorithm and conventions: 1e-6 of the quantity's scale) and
T-3 (published results: the digits published).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy
import sklearn
import herschel as hs
from herschel import diagnostics
from herschel.models import PCA, PCR, PLS
from herschel.preprocessing import MSC
from herschel.validation import (
    ContiguousBlocks,
    Interleaved,
    LeaveOneOut,
    cross_validate_components,
)
from sklearn.cross_decomposition import PLSRegression

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "datasets"
WORK = ROOT / ".cache" / "parity"
REPORTS = ROOT / "parity" / "reports"
T2_TOL = 1e-6


# ---------------------------------------------------------------------- environment


def rscript() -> str:
    found = os.environ.get("HERSCHEL_RSCRIPT") or shutil.which("Rscript")
    if not found:
        cands = sorted(glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Programs\R\R-*\bin\Rscript.exe")))
        cands += sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"))
        found = cands[-1] if cands else None
    if not found:
        sys.exit("Rscript not found; set HERSCHEL_RSCRIPT.")
    return found


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------------- datasets


def csv(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2)


def load_tecator():
    path = CACHE / "tecator" / "tecator.txt"
    text = path.read_text(encoding="latin-1").splitlines()
    marks = [i for i, line in enumerate(text) if line.strip() == "extrapolation_examples=25"]
    tokens = " ".join(text[marks[-1] + 1:]).split()
    values = np.array([float(t) for t in tokens])
    if values.size != 240 * 125:
        raise ValueError(f"Unexpected Tecator size {values.size}")
    data = values.reshape(240, 125)
    return {"X": data[:, :100], "pcs": data[:, 100:122], "Y": data[:, 122:],
            "axis": np.linspace(850, 1050, 100), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_gasoline():
    d = CACHE / "gasoline"
    return {"X": csv(d / "NIR.csv"), "y": csv(d / "octane.csv")[:, 0],
            "axis": csv(d / "wavelength.csv")[:, 0]}


def load_mango():
    path = CACHE / "mango" / "MangoDMC_NIR_Data_v3.csv"
    with path.open(encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split(",")
        rows = [line.rstrip("\n").split(",") for line in f]
    first = head.index("DM") + 1
    return {"set": np.array([r[0] for r in rows]), "season": np.array([r[1] for r in rows]),
            "y": np.array([float(r[first - 1]) for r in rows]),
            "X": np.array([[float(v) for v in r[first:]] for r in rows]),
            "axis": np.array([float(h) for h in head[first:]]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


TOBACCO_ORIGINS = {"\u5df4\u897f": "Brazil", "\u6d25\u5df4\u5e03\u97e6": "Zimbabwe",
                   "\u7f8e\u56fd": "USA", "\u8d5e\u6bd4\u4e9a": "Zambia",
                   "\u963f\u6839\u5ef7": "Argentina", "\u5766\u6851\u5c3c\u4e9a": "Tanzania"}


def load_tobacco():
    import openpyxl  # parity-only dependency

    d = CACHE / "tobacco"
    spec = list(openpyxl.load_workbook(d / "Raw-nir-spectra-data.xlsx", read_only=True,
                                       data_only=True).worksheets[0].iter_rows(values_only=True))
    chem = list(openpyxl.load_workbook(d / "13-Chemical-Components-data.xlsx", read_only=True,
                                       data_only=True).worksheets[0].iter_rows(values_only=True))
    responses = [str(h) for h in chem[0][1:]]
    values = {int(r[0]): [float(v) for v in r[1:]] for r in chem[1:] if r[0] is not None}
    ids = [int(r[0]) for r in spec[1:]]
    return {"X": np.array([[float(v) for v in r[4:]] for r in spec[1:]]),
            "axis": np.array([float(v) for v in spec[0][4:]]),
            "year": np.array([int(r[1]) for r in spec[1:]]),
            "origin": np.array([TOBACCO_ORIGINS.get(r[2], "other") for r in spec[1:]]),
            "Y": np.array([values[i] for i in ids]), "responses": responses,
            "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                       for f in sorted(d.glob("*.xlsx"))}}


def load_simdata():
    d = CACHE / "simdata"
    return {k: csv(d / f"{k}.csv") for k in ("spectra_c", "spectra_t", "conc_c", "conc_t")} | {
        "axis": csv(d / "wavelength.csv")[:, 0]}


# ---------------------------------------------------------------------- comparisons


@dataclass
class Row:
    quantity: str
    against: str
    diff: float | None
    tol: str
    verdict: str
    note: str = ""


@dataclass
class Report:
    name: str
    title: str
    setup: list[str]
    rows: list[Row] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    sections: list[tuple[str, list[str]]] = field(default_factory=list)

    def compare(self, quantity, against, ours, theirs, note=""):
        ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
        if ours.shape != theirs.shape:
            raise ValueError(f"{quantity}: shapes {ours.shape} vs {theirs.shape}")
        scale = max(np.abs(theirs).max(), 1e-300)
        d = float(np.abs(ours - theirs).max() / scale)
        verdict = "agrees" if d <= T2_TOL else "DIFFERS"
        self.rows.append(Row(quantity, against, d, "1e-6", verdict, note))
        return d

    def convention(self, quantity, against, ours, theirs, note=""):
        ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
        d = float(np.abs(ours - theirs).max() / max(np.abs(theirs).max(), 1e-300))
        verdict = "agrees" if d <= T2_TOL else "convention differs"
        self.rows.append(Row(quantity, against, d, "1e-6", verdict, note))
        return d

    def published(self, quantity, source, ours, published, digits, note=""):
        ours, published = np.asarray(ours, float), np.asarray(published, float)
        half_unit = 0.5 * 10.0 ** (np.floor(np.log10(np.abs(published))) - (digits - 1))
        ok = bool(np.all(np.abs(ours - published) <= half_unit * (1 + 1e-9)))
        d = float(np.max(np.abs(ours - published) / np.abs(published)))
        self.rows.append(Row(quantity, source, d, f"{digits} significant digits",
                             "agrees" if ok else "DIFFERS", note))
        return ok

    def markdown(self, env: dict) -> str:
        lines = [f"# Parity: {self.title}", "", f"Generated by `parity/run_parity.py` at Herschel "
                 f"commit `{env['commit']}`. Environment: " + ", ".join(
                     f"{k} {v}" for k, v in env.items() if k != "commit") + ".", ""]
        lines += ["## Setup", ""] + [f"- {s}" for s in self.setup] + [""]
        lines += ["## Results", "",
                  "Differences are the largest absolute difference divided by the largest "
                  "magnitude of the reference quantity, except for published results, where they "
                  "are relative per value.", "",
                  "| Quantity | Compared with | Largest difference | Tolerance | Verdict | Note |",
                  "|---|---|---|---|---|---|"]
        for r in self.rows:
            d = "" if r.diff is None else f"{r.diff:.1e}"
            lines.append(f"| {r.quantity} | {r.against} | {d} | {r.tol} | {r.verdict} | {r.note} |")
        for title, body in self.sections:
            lines += ["", f"## {title}", "", *body]
        if self.notes:
            lines += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        return "\n".join(lines) + "\n"


class Segments:
    """Cross-validation with given test segments (to reuse exactly the splits R used)."""

    n_repeats = 1

    def __init__(self, tests):
        self.tests = [np.sort(np.asarray(t, int)) for t in tests]

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.tests)

    def split(self, X, y=None, groups=None):
        n = len(X)
        for t in self.tests:
            yield np.setdiff1d(np.arange(n), t), t

    def __repr__(self):
        return f"Segments({len(self.tests)})"


def r_segments(path: Path):
    s = csv(path).astype(int)
    return [s[s[:, 1] == k, 0] - 1 for k in np.unique(s[:, 1])]


def by_component(path: Path, n: int, m: int, A: int) -> np.ndarray:
    """Read a component-major R matrix into (A, n, m)."""
    a = csv(path)
    return a.reshape(n, A, m).transpose(1, 0, 2)


def rmse_table(path: Path, A: int, m: int) -> np.ndarray:
    a = csv(path)
    if a.shape == (1, A) and m == 1:
        a = a.T
    return a.reshape(A, m)


def run_r(work: Path, Xcal, Ycal, Xtest, settings: dict):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    np.savetxt(work / "Xcal.csv", Xcal, delimiter=",", fmt="%.17g")
    np.savetxt(work / "Xtest.csv", Xtest, delimiter=",", fmt="%.17g")
    if Ycal is not None:
        np.savetxt(work / "Ycal.csv", np.atleast_2d(Ycal.T).T, delimiter=",", fmt="%.17g")
    (work / "settings.csv").write_text("".join(f"{k},{v}\n" for k, v in settings.items()))
    subprocess.run([rscript(), str(ROOT / "parity" / "r" / "compare.R"), str(work)], check=True,
                   capture_output=True, text=True)
    return work / "r"


def imhof_sf(x: float, lam: np.ndarray) -> float:
    """P(Q > x) for Q = sum(λ_j z_j²), z_j independent standard normal (Imhof 1961).

    Imhof JP (1961) Computing the distribution of quadratic forms in normal variables.
    Biometrika 48:419-426. Numerical integration of the inversion formula; exact up to
    quadrature error.
    """
    from scipy.integrate import quad

    def integrand(u):
        theta = 0.5 * np.sum(np.arctan(lam * u)) - 0.5 * x * u
        rho = np.exp(0.25 * np.sum(np.log1p((lam * u) ** 2)))
        return np.sin(theta) / (u * rho)

    val, _ = quad(integrand, 0, np.inf, limit=2000, epsabs=1e-12, epsrel=1e-10)
    return 0.5 + val / np.pi


def imhof_quantile(p: float, lam: np.ndarray) -> float:
    from scipy.optimize import brentq

    lam = lam[lam > 0]
    # Quantiles scale with the eigenvalues, so integrate with them normalised to sum 1: very
    # small eigenvalues (derivative spectra) otherwise make the integrand too slow to decay.
    scale = lam.sum()
    lam = lam / scale
    sd = np.sqrt(2 * (lam**2).sum())
    hi = 1 + 10 * sd
    while imhof_sf(hi, lam) > 1 - p:
        hi += 10 * sd
    q = brentq(lambda x: (1 - imhof_sf(x, lam)) - p, 1e-12, hi, xtol=1e-12, rtol=1e-12)
    return float(q * scale)


def regression_block(rep: Report, Xcal, Ycal, Xtest, A, k, r: Path, loo=False):
    """PLS (three R algorithms, NIPALS, SIMPLS), PCR, CV, and scikit-learn."""
    Y = Ycal.reshape(len(Ycal), -1)
    m, n_t, p = Y.shape[1], Xtest.shape[0], Xcal.shape[1]
    ours = {}
    for alg in ("nipals", "simpls"):
        coefs, preds = [], []
        for a in range(1, A + 1):
            mod = PLS(a, algorithm=alg).fit(Xcal, Y)
            coefs.append(mod.coef_.T)
            preds.append(mod.predict(Xtest))
        ours[alg] = (np.array(coefs), np.array(preds))
    for r_alg, ours_alg in (("oscorespls", "nipals"), ("simpls", "simpls"), ("kernelpls", "nipals")):
        rc = by_component(r / f"coef_{r_alg}.csv", p, m, A)
        rp = by_component(r / f"pred_{r_alg}.csv", n_t, m, A)
        note = "" if m == 1 or r_alg != "kernelpls" else "kernel PLS equals NIPALS PLS2"
        d = rep.compare(f"PLS {ours_alg} coefficients, 1..{A} comp.", f"R pls `{r_alg}`",
                        ours[ours_alg][0], rc, note)
        if d > T2_TOL and r_alg == "simpls" and m == 1:
            # For one response SIMPLS equals NIPALS mathematically, so NIPALS is the exact answer.
            exact_r = by_component(r / "coef_oscorespls.csv", p, m, A)
            per_a = [float(np.abs(ours["simpls"][0][a] - rc[a]).max() / np.abs(rc[a]).max())
                     for a in range(A)]
            ok_to = max([a + 1 for a in range(A) if per_a[a] <= T2_TOL], default=0)
            sc = np.abs(exact_r[-1]).max()
            dev_ours = float(np.abs(ours["simpls"][0][-1] - ours["nipals"][0][-1]).max() / sc)
            dev_r = float(np.abs(rc[-1] - exact_r[-1]).max() / sc)
            row = rep.rows[-1]
            row.verdict = "conditioning"
            row.note = (f"within 1e-6 up to {ok_to} components. For one response SIMPLS equals "
                        f"NIPALS, the exact answer: at {A} components Herschel's SIMPLS is "
                        f"{dev_ours:.1e} from it, R's {dev_r:.1e}. Coefficients reach "
                        f"{np.abs(rc[-1]).max():.0f} there")
        rep.compare(f"PLS {ours_alg} test predictions, 1..{A} comp.", f"R pls `{r_alg}`", ours[ours_alg][1], rp)
    pc = np.array([PCR(a).fit(Xcal, Y).coef_.T for a in range(1, A + 1)])
    pp = np.array([PCR(a).fit(Xcal, Y).predict(Xtest) for a in range(1, A + 1)])
    rep.compare(f"PCR coefficients, 1..{A} comp.", "R pls `pcr` (svdpc)", pc, by_component(r / "coef_pcr.csv", p, m, A))
    rep.compare(f"PCR test predictions, 1..{A} comp.", "R pls `pcr` (svdpc)", pp,
                by_component(r / "pred_pcr.csv", n_t, m, A))
    sk = np.array([PLSRegression(a, scale=False, tol=1e-14, max_iter=2000).fit(Xcal, Y).predict(Xtest)
                   .reshape(n_t, m) for a in range(1, A + 1)])
    rep.compare(f"PLS nipals test predictions, 1..{A} comp.", "scikit-learn `PLSRegression`", ours["nipals"][1], sk)

    # Cross-validation: first R's own segments (algorithm parity), then Herschel's split rules.
    for rtype, splitter in (("consecutive", ContiguousBlocks(k)), ("interleaved", Interleaved(k))):
        seg = r_segments(r / f"segments_{rtype}.csv")
        same = sorted(map(tuple, seg)) == sorted(tuple(t) for _, t in splitter.split(Xcal))
        for model, rfile in ((PLS(A), f"rmsecv_pls_{rtype}.csv"), (PCR(A), f"rmsecv_pcr_{rtype}.csv")):
            name = type(model).__name__
            res = cross_validate_components(model, Xcal, Y, cv=Segments(seg))
            rep.compare(f"{name} RMSECV, R's {rtype} segments (k={k})", f"R pls `{rtype}`", res.rmsecv,
                        rmse_table(r / rfile, A, m))
            own = cross_validate_components(model, Xcal, Y, cv=splitter).rmsecv
            rep.convention(f"{name} RMSECV, Herschel's `{type(splitter).__name__}({k})`",
                           f"R pls `{rtype}`", own, rmse_table(r / rfile, A, m),
                           "same splits" if same else "different splits; see notes")
        if not same:
            sizes = sorted(len(t) for t in seg)
            ours_sizes = sorted(len(t) for _, t in splitter.split(Xcal))
            rep.notes.append(f"R's `{rtype}` segments for n = {len(Xcal)}, k = {k} differ from "
                             f"Herschel's `{type(splitter).__name__}` (decision C-7). Segment sizes: R "
                             f"{sizes}, Herschel {ours_sizes}. First R segment: "
                             f"{(seg[0] + 1).tolist()} (1-based).")
    if loo:
        res = cross_validate_components(PLS(A), Xcal, Y, cv=LeaveOneOut())
        rl = rmse_table(r / "rmsecv_pls_loo.csv", A + 1, m)
        rep.compare(f"PLS RMSECV, leave-one-out, 1..{A} comp.", "R pls `LOO`", res.rmsecv, rl[1:])
        return res
    return None


def diagnostics_block(rep: Report, Xcal, Xtest, Ap, r: Path, Ycal=None, A=None):
    n = Xcal.shape[0]
    t2c, qc = csv(r / "pca_T2_cal.csv"), csv(r / "pca_Q_cal.csv")
    t2t, qt = csv(r / "pca_T2_test.csv"), csv(r / "pca_Q_test.csv")
    ours = [PCA(a).fit(Xcal) for a in range(1, Ap + 1)]
    rep.compare(f"PCA T², calibration, 1..{Ap} comp.", "mdatools `pca`",
                np.column_stack([m.hotelling_t2(Xcal) for m in ours]), t2c)
    rep.compare(f"PCA Q, calibration, 1..{Ap} comp.", "mdatools `pca`",
                np.column_stack([m.q_residuals(Xcal) for m in ours]), qc)
    rep.compare(f"PCA T², test, 1..{Ap} comp.", "mdatools `pca`",
                np.column_stack([m.hotelling_t2(Xtest) for m in ours]), t2t)
    rep.compare(f"PCA Q, test, 1..{Ap} comp.", "mdatools `pca`",
                np.column_stack([m.q_residuals(Xtest) for m in ours]), qt)
    ev = csv(r / "pca_eigenvals.csv")[:, 0]
    rep.compare(f"PCA eigenvalues, 1..{Ap}", "mdatools `pca`",
                ours[-1].explained_variance_, ev[:Ap])
    undefined = [a for a, m in enumerate(ours, 1) if diagnostics.q_limit(
        m.residual_eigenvalues_, None, 0.95)[1] != "jackson-mudholkar"]
    for lt in ("jm", "chisq"):
        lim = csv(r / f"limits_{lt}.csv")
        t2_ours = [diagnostics.t2_limit(n, a, 0.95, "f") for a in range(1, Ap + 1)]
        rep.convention("T² 95 % limit, method `f`", f"mdatools `lim.type = \"{lt}\"`", t2_ours,
                       lim[0])
        if lt == "jm":
            q_ours = [m.q_limit(0.95) for m in ours]
            note = "" if not undefined else (
                f"h0 ≤ 0 at {undefined} components: there Herschel uses Box's approximation from "
                "the eigenvalues (D-013), while mdatools evaluates Jackson-Mudholkar anyway")
            rep.convention("Q 95 % limit, `jackson-mudholkar`", "mdatools `lim.type = \"jm\"`",
                           q_ours, lim[1], note)
        else:
            full = csv(r / "limits_full_chisq.csv")
            h = [2 * m.q_calibration_.mean() ** 2 / m.q_calibration_.var(ddof=1) for m in ours]
            rep.rows.append(Row("Q 95 % limit, `box`", "mdatools `lim.type = \"chisq\"`", None, "",
                                "not comparable",
                                "a different method: its degrees of freedom are whole numbers ("
                                + ", ".join(f"{v:.0f}" for v in full[7]) + "; Herschel's Box h: "
                                + ", ".join(f"{v:.1f}" for v in h) + ")"))
    # How close each Q limit is to the exact 95 % quantile of Q = sum(λ z²), the model all the
    # approximations assume for a new spectrum, computed by Imhof's (1961) method.
    lim = csv(r / "limits_jm.csv")
    body = ["The exact 95 % quantile of Q for a new spectrum under the model all three "
            "approximations assume (Gaussian scores with the calibration residual eigenvalues), "
            "computed numerically by Imhof's (1961) method, and each limit's error relative to it.",
            "", "| Components | Exact | Jackson-Mudholkar | Box, eigenvalues | Box, sample moments | "
            "mdatools `jm` |", "|---|---|---|---|---|---|"]
    for a, m in enumerate(ours, 1):
        lam = m.residual_eigenvalues_
        lam = lam[lam > 1e-12 * lam.max()]
        exact = imhof_quantile(0.95, lam)
        jm, used = diagnostics.q_limit(m.residual_eigenvalues_, None, 0.95)
        jm_txt = f"{100 * (jm / exact - 1):+.1f} %" if used == "jackson-mudholkar" else "undefined"
        be = diagnostics.q_limit(m.residual_eigenvalues_, None, 0.95, "box-eigenvalues")[0]
        bm = diagnostics.q_limit(None, m.q_calibration_, 0.95, "box")[0]
        body.append(f"| {a} | {exact:.4g} | {jm_txt} | {100 * (be / exact - 1):+.1f} % | "
                    f"{100 * (bm / exact - 1):+.1f} % | {100 * (lim[1, a - 1] / exact - 1):+.1f} % |")
    # Guard: Imhof's quadrature against a quick Monte Carlo for the first component count.
    lam = ours[0].residual_eigenvalues_
    lam = lam[lam > 1e-12 * lam.max()]
    rng = np.random.default_rng(0)
    draws = np.zeros(200_000)
    for value in lam:
        draws += value * rng.chisquare(1, draws.size)
    mc, ex = float(np.quantile(draws, 0.95)), imhof_quantile(0.95, lam)
    if abs(ex / mc - 1) > 0.02:
        raise RuntimeError(f"Imhof quantile {ex:.4g} disagrees with Monte Carlo {mc:.4g}")
    body += ["", f"Check: for 1 component, Imhof's quantile differs from 200 000 Monte Carlo draws "
                 f"by {100 * (ex / mc - 1):+.2f} %."]
    rep.sections.append(("Q limit accuracy (exact quantile)", body))

    t2_new = [diagnostics.t2_limit(n, a, 0.95) for a in range(1, Ap + 1)]
    lim = csv(r / "limits_jm.csv")
    rep.convention("T² 95 % limit, default `f-new-observation`", "mdatools `lim.type = \"jm\"`",
                   t2_new, lim[0], f"expected ratio (n+1)/n = {(n + 1) / n:.4f}; measured "
                                   f"{np.mean(np.array(t2_new) / lim[0]):.4f}")
    if Ycal is not None:
        Y = Ycal.reshape(len(Ycal), -1)
        vip_r = csv(r / "vip_mdatools.csv")
        model = PLS(A, algorithm="simpls").fit(Xcal, Y)
        if Y.shape[1] == 1:
            rep.compare(f"VIP, {A} comp., SIMPLS weights", "mdatools `vipscores`", model.vip(),
                        vip_r[:, 0], "mdatools fits PLS with SIMPLS")
            rep.convention(f"VIP, {A} comp., NIPALS weights", "mdatools `vipscores`",
                           PLS(A).fit(Xcal, Y).vip(), vip_r[:, 0],
                           "VIP depends on which weights: NIPALS W (Wold) or SIMPLS R; C-16")
        else:
            W = model.x_weights_ / np.linalg.norm(model.x_weights_, axis=0)
            T, Q = model.x_scores_, model.y_loadings_
            ssy = (T * T).sum(axis=0)[None, :] * Q * Q  # (m, A) per response
            per_resp = np.sqrt(W.shape[0] * (W * W) @ ssy.T / ssy.sum(axis=1))
            rep.convention(f"VIP per response, {A} comp., SIMPLS weights (variant)",
                           "mdatools `vipscores`", per_resp, vip_r,
                           "Herschel's VIP (C-16) sums over responses; this row computes a "
                           "per-response variant to compare")


Q_METHODS = ("jackson-mudholkar", "box-eigenvalues", "box")
COVERAGE_COLUMNS = ("Q: Jackson-Mudholkar", "Q: Box, eigenvalues", "Q: Box, sample moments",
                    "Q: cross-validated", "T²: `f-new-observation`", "T²: `f`", "T²: cross-validated")


def _exceedances(pipe, Xnew):
    """Which new spectra exceed each 95 % limit of a fitted PCA pipeline (COVERAGE_COLUMNS order)."""
    d = pipe.diagnose(Xnew)
    m = pipe.model_
    n, a = m.n_calibration_, m.n_components
    q = [d.q > diagnostics.q_limit(m.residual_eigenvalues_, m.q_calibration_, 0.95, k)[0]
         for k in Q_METHODS]
    return np.array([*q, d.q > pipe.cv_q_limit_[0.95],
                     d.t2 > diagnostics.t2_limit(n, a, 0.95, "f-new-observation"),
                     d.t2 > diagnostics.t2_limit(n, a, 0.95, "f"),
                     d.t2 > pipe.cv_t2_limit_[0.95]])


def coverage_block(rep: Report, Xcal, Ap, outer, outer_text, external=None):
    """Share of new spectra above each 95 % limit: theoretical limits and cross-validated ones.

    New spectra are the left-out spectra of ``outer`` (the limits refitted without them), and,
    when given, an external set ``(X, label)`` judged by a model on all of Xcal. The
    cross-validated limits use ContiguousBlocks(10) inside each training set (decision C-18).
    """
    n = Xcal.shape[0]
    inner = ContiguousBlocks(10)
    counts = np.zeros((Ap, len(COVERAGE_COLUMNS)))
    for train, test in outer.split(Xcal):
        for a in range(1, Ap + 1):
            pipe = hs.SpectralPipeline(model=PCA(a), limits_cv=inner).fit(Xcal[train])
            counts[a - 1] += _exceedances(pipe, Xcal[test]).sum(axis=1)
    se = 100 * np.sqrt(0.05 * 0.95 / n)
    header = "| Components | " + " | ".join(COVERAGE_COLUMNS) + " |"
    rule = "|---" * (len(COVERAGE_COLUMNS) + 1) + "|"
    body = [f"{outer_text}: each spectrum is judged by limits fitted without it, and the table "
            f"gives the share above the 95 % limit. The target is 5 %; with {n} spectra its "
            f"standard error is ±{se:.1f} points. Real spectra are not Gaussian, so this "
            "complements the exact-quantile table above. Cross-validated limits use 10 contiguous blocks "
            "inside each training set (decision C-18).", "", header, rule]
    for a in range(Ap):
        body.append(f"| {a + 1} | " + " | ".join(f"{100 * c / n:.1f} %" for c in counts[a]) + " |")
    rep.sections.append(("Limit coverage on the real spectra", body))
    if external is not None:
        Xext, label = external
        body = [f"A model fitted on all {n} calibration spectra judges the {Xext.shape[0]} spectra "
                f"of {label}. Spectra from a later season or year can differ from the calibration "
                "set, so more than 5 % above the limits is expected: this is the check an "
                "instrument runs in practice.", "", header, rule]
        for a in range(1, Ap + 1):
            pipe = hs.SpectralPipeline(model=PCA(a), limits_cv=inner).fit(Xcal)
            share = 100 * _exceedances(pipe, Xext).mean(axis=1)
            body.append(f"| {a} | " + " | ".join(f"{v:.1f} %" for v in share) + " |")
        rep.sections.append((f"Limits on {label}", body))


def msc_block(rep: Report, Xcal, Xtest, r: Path):
    msc = MSC().fit(Xcal)
    rep.compare("MSC, calibration spectra", "R pls `msc`", msc.transform(Xcal), csv(r / "msc_cal.csv"))
    rep.compare("MSC, test spectra (calibration reference)", "R pls `msc`", msc.transform(Xtest),
                csv(r / "msc_test.csv"))


# ---------------------------------------------------------------------- datasets


GASOLINE_LOO = [1.357, 0.2966, 0.2524, 0.2476, 0.2398, 0.2319, 0.2386, 0.2316, 0.2449, 0.2673]
GASOLINE_TEST = [1.1696, 0.2445, 0.2341, 0.3287, 0.2780, 0.2703, 0.3301, 0.3571, 0.4090, 0.6116]


def gasoline_report():
    g = load_gasoline()
    Xc, yc, Xt, yt = g["X"][:50], g["y"][:50], g["X"][50:], g["y"][50:]
    rep = Report("gasoline", "gasoline NIR (octane)", [
        "60 gasoline samples, 401 points, 900-1700 nm (Kalivas 1997), exported from R pls.",
        "Calibration: samples 1-50; test: 51-60, as in the R pls manual.",
        "PLS and PCR, 1-10 components, centred, not scaled; cross-validation with k = 10 and "
        "k = 7 (uneven segments), and leave-one-out."])
    r = run_r(WORK / "gasoline", Xc, yc, Xt, {"ncomp": 10, "pca_ncomp": 5, "cv_k": 10, "loo": 1})
    res = regression_block(rep, Xc, yc, Xt, 10, 10, r, loo=True)
    r7 = run_r(WORK / "gasoline_k7", Xc, yc, Xt, {"ncomp": 10, "pca_ncomp": 5, "cv_k": 7, "loo": 0})
    sub = Report("x", "x", [])
    regression_block(sub, Xc, yc, Xt, 10, 7, r7)
    rep.rows += [row for row in sub.rows if "RMSECV" in row.quantity]
    rep.notes += sub.notes
    rep.published("PLS RMSECV, leave-one-out, 1..10 comp.", "R pls manual (Mevik & Wehrens)",
                  res.rmsecv[:, 0], GASOLINE_LOO, 4)
    test = [np.sqrt(np.mean((PLS(a).fit(Xc, yc).predict(Xt) - yt) ** 2)) for a in range(1, 11)]
    rep.published("PLS test RMSEP, 1..10 comp.", "R pls manual (Mevik & Wehrens)", test,
                  GASOLINE_TEST, 4)
    diagnostics_block(rep, Xc, Xt, 5, r, yc, 10)
    coverage_block(rep, Xc, 5, LeaveOneOut(), "Leave-one-out over the 50 calibration spectra")
    msc_block(rep, Xc, Xt, r)
    return rep


def tecator_report():
    t = load_tecator()
    X, Y = t["X"], t["Y"]
    C, CM, T = slice(0, 129), slice(0, 172), slice(172, 215)
    rep = Report("tecator", "Tecator meat NIR (fat)", [
        "240 meat samples recorded on a Tecator Infratec Food and Feed Analyzer, 100 points, "
        "850-1050 nm; StatLib file SHA-256 " + t["sha256"][:16] + "...",
        "Training: sets C + M (samples 1-172); test: set T (173-215), as the data's documentation "
        "recommends. Response: fat.",
        "PLS and PCR, 1-15 components, centred, not scaled; cross-validation with k = 10 "
        "(uneven: 172 samples)."])
    r = run_r(WORK / "tecator", X[CM], Y[CM, 1], X[T], {"ncomp": 15, "pca_ncomp": 10, "cv_k": 10, "loo": 0})
    regression_block(rep, X[CM], Y[CM, 1], X[T], 15, 10, r)
    diagnostics_block(rep, X[CM], X[T], 10, r, Y[CM, 1], 15)
    coverage_block(rep, X[CM], 10, LeaveOneOut(), "Leave-one-out over the 172 C + M spectra")
    msc_block(rep, X[CM], X[T], r)

    # The documentation's own PCA (on set C, 22 components scaled to unit variance) and its
    # published linear model: 10 principal components as inputs, SEP (an RMSEP) 2.78 on set T.
    S = PCA(22).fit(X[C]).transform(X)
    file_pcs = t["pcs"][:, :10]
    diffs = {}
    for ddof in (1, 0):
        scaled = S[:, :10] / S[C, :10].std(axis=0, ddof=ddof)
        aligned = scaled * np.sign((scaled * file_pcs).sum(axis=0))
        diffs[ddof] = float(np.abs(aligned - file_pcs).max() / np.abs(file_pcs).max())
    best = min(diffs, key=diffs.get)
    rep.rows.append(Row("PCA scores on set C, components 1-10, scaled to unit variance",
                        "principal components supplied in the data file", diffs[best],
                        "printed precision (1e-5)",
                        "agrees" if diffs[best] <= 1e-5 else "not reproduced",
                        "the preprocessing behind the file's components is not documented; "
                        "centred PCA is the closest of centred, uncentred and autoscaled"))
    Z = np.column_stack([np.ones(215), S[:215, :10]])
    beta, *_ = np.linalg.lstsq(Z[CM], Y[CM, 1], rcond=None)
    sep = float(np.sqrt(np.mean((Z[T] @ beta - Y[T, 1]) ** 2)))
    rep.published("Linear model on 10 PCs (PCA on C, fit on C + M), RMSEP on T", "Tecator data documentation",
                  [sep], [2.78], 3, "the documentation calls it SEP, defined as the root mean square error")
    pcr = float(np.sqrt(np.mean((PCR(10).fit(X[CM], Y[CM, 1]).predict(X[T]) - Y[T, 1]) ** 2)))
    rep.notes.append(f"The documentation does not say whether the 10 principal components were "
                     f"computed on C or on C + M. On C (the row above): RMSEP {sep:.3f}. Herschel "
                     f"PCR with 10 components fitted on C + M: {pcr:.3f}. Both round to the "
                     "published 2.78.")
    rep.notes.append("Tecator asks publications using these data to mention the instrument and "
                     "company name: a Tecator Infratec Food and Feed Analyzer.")
    return rep


def simdata_report():
    s = load_simdata()
    Xc, Yc, Xt = s["spectra_c"], s["conc_c"], s["spectra_t"]
    rep = Report("simdata", "simulated UV/Vis mixtures, three responses (PLS2)", [
        "mdatools `simdata`: 100 calibration and 50 test spectra, 150 points, three "
        "concentrations; exported from R mdatools (MIT).",
        "PLS2 (NIPALS and SIMPLS) and PCR, 1-6 components; cross-validation with k = 7 (uneven).",
        "PCA diagnostics with 1-4 components."])
    r = run_r(WORK / "simdata", Xc, Yc, Xt, {"ncomp": 6, "pca_ncomp": 4, "cv_k": 7, "loo": 0})
    regression_block(rep, Xc, Yc, Xt, 6, 7, r)
    diagnostics_block(rep, Xc, Xt, 4, r, Yc, 6)
    coverage_block(rep, Xc, 4, LeaveOneOut(), "Leave-one-out over the 100 calibration spectra")
    return rep


def mango_report():
    from herschel.preprocessing import RegionSelect, SavitzkyGolay

    g = load_mango()
    cal, tun, ext = g["set"] == "Cal", g["set"] == "Tuning", g["set"] == "Val Ext"
    pre = hs.SpectralPipeline([("sg", SavitzkyGolay(17, 2, 2)),
                               ("region", RegionSelect([(684, 990)]))],
                              model=PLS(1), axis=hs.Axis(g["axis"])).fit(g["X"][cal], g["y"][cal])
    P = pre.preprocess(g["X"])
    rep = Report("mango", "mango dry matter, Vis-NIR (four seasons)", [
        "Anderson et al. (2020) mango dry matter dataset, file MangoDMC_NIR_Data_v3.csv (CC BY 4.0, "
        "SHA-256 " + g["sha256"][:16] + "...). 285-1200 nm at 3 nm.",
        "Sets as the dataset defines them: Cal (seasons 1-3, 7413 spectra), Tuning (2830), Val Ext "
        "(season 4, 1448) as the test set. The dataset asks not to re-split it randomly, because "
        "each fruit was scanned more than once.",
        "Preprocessing as published: Savitzky-Golay second derivative, 17 points, second-order "
        "polynomial, then 684-990 nm (103 points); PLS on mean-centred data. The comparisons "
        "below run on these preprocessed spectra.",
        "R comparisons on Cal with 15 components and 10 contiguous cross-validation segments."])
    r = run_r(WORK / "mango", P[cal], g["y"][cal], P[ext],
              {"ncomp": 15, "pca_ncomp": 10, "cv_k": 10, "loo": 0})
    regression_block(rep, P[cal], g["y"][cal], P[ext], 15, 10, r)
    diagnostics_block(rep, P[cal], P[ext], 10, r, g["y"][cal], 15)
    coverage_block(rep, P[cal], 10, ContiguousBlocks(10), "10 contiguous blocks of Cal",
                   external=(P[ext], "season 4 (Val Ext)"))
    # Published: global PLS RMSEP 1.01 % on season 4. The number of latent variables is not
    # given in the abstract; choose it on Tuning with a Cal model, then refit on Cal + Tuning.
    tune = PLS(20).fit(P[cal], g["y"][cal]).predict_components(P[tun])[:, :, 0]
    a_best = int(np.argmin(np.sqrt(((tune - g["y"][tun, None]) ** 2).mean(axis=0)))) + 1
    both = cal | tun
    pred = PLS(a_best).fit(P[both], g["y"][both]).predict(P[ext])
    rmsep = float(np.sqrt(np.mean((pred - g["y"][ext]) ** 2)))
    cal_only = float(np.sqrt(np.mean((PLS(a_best).fit(P[cal], g["y"][cal]).predict(P[ext])
                                      - g["y"][ext]) ** 2)))
    rep.published(f"PLS RMSEP on season 4, {a_best} components", "Anderson et al. (2020)",
                  [rmsep], [1.01], 3, "protocol inferred: components chosen on Tuning, model on "
                                      "Cal + Tuning")
    rep.notes.append(f"The abstract gives the preprocessing, region and test season but not the "
                     f"number of latent variables or whether Tuning was part of the training set. "
                     f"With {a_best} components chosen on Tuning: RMSEP {rmsep:.3f} (Cal + Tuning) "
                     f"and {cal_only:.3f} (Cal only).")
    rep.notes.append("Attribution (CC BY 4.0): Anderson N et al. (2020) "
                     "Achieving robustness across season, location and cultivar for a NIRS model "
                     "for intact mango fruit dry matter content. Postharvest Biology and "
                     "Technology 168:111202. Data: Anderson N, Walsh K, Subedi P, Walsh J, Mango DMC "
                     "and NIR spectra, Mendeley Data v6, doi:10.17632/46htwnp833.6. "
                     "Herschel preprocessed the spectra as described above.")
    return rep


def tobacco_report():
    t = load_tobacco()
    train, test = t["year"] < 2022, t["year"] == 2022
    sugars = t["responses"].index("Total Sugars")
    rep = Report("tobacco", "tobacco leaf NIR (13 constituents, six origins)", [
        "Chen et al. tobacco leaf NIR dataset (Mendeley Data, doi:10.17632/9z7dgdtggk.2, CC BY 4.0): "
        "347 samples, 1557 points from 10000 to 4000 cm-1 (decreasing axis), 13 chemical "
        "constituents, six countries of origin. Files: " + ", ".join(
            f"{k} {v}..." for k, v in t["sha256"].items()) + ".",
        "No published split; this report uses harvest year: 2018-2021 (289 samples) for "
        "calibration, 2022 (58) as the test set.",
        "PLS1 on Total Sugars and PLS2 on all 13 constituents (each standardised with the "
        "calibration mean and standard deviation, the same matrix for both implementations); "
        "raw absorbance, centred. 10 components; 10 contiguous cross-validation segments.",
        "The dataset also ships pre-trained model files (.joblib); they were not downloaded."])
    X, Y = t["X"], t["Y"]
    r = run_r(WORK / "tobacco", X[train], Y[train, sugars], X[test],
              {"ncomp": 10, "pca_ncomp": 8, "cv_k": 10, "loo": 0})
    regression_block(rep, X[train], Y[train, sugars], X[test], 10, 10, r)
    diagnostics_block(rep, X[train], X[test], 8, r, Y[train, sugars], 10)
    Ys = (Y - Y[train].mean(axis=0)) / Y[train].std(axis=0, ddof=1)
    r2 = run_r(WORK / "tobacco_pls2", X[train], Ys[train], X[test],
               {"ncomp": 10, "pca_ncomp": 8, "cv_k": 10, "loo": 0})
    sub = Report("x", "x", [])
    regression_block(sub, X[train], Ys[train], X[test], 10, 10, r2)
    for row in sub.rows:
        row.quantity += " (PLS2, 13 constituents)"
    rep.rows += sub.rows
    rep.notes += sub.notes
    coverage_block(rep, X[train], 8, ContiguousBlocks(10), "10 contiguous blocks of 2018-2021",
                   external=(X[test], "harvest year 2022"))
    # PLS-DA on origin: predictions equal PLS2 on the one-hot classes (decision C-13).
    from herschel.models import PLSDA

    labels = t["origin"]
    da = PLSDA(10).fit(X[train], labels[train])
    classes = da.classes_
    onehot = (labels[train, None] == classes[None, :]).astype(float)
    r3 = run_r(WORK / "tobacco_plsda", X[train], onehot, X[test],
               {"ncomp": 10, "pca_ncomp": 2, "cv_k": 10, "loo": 0})
    rp = by_component(r3 / "pred_oscorespls.csv", int(test.sum()), len(classes), 10)[-1]
    rep.compare("PLS-DA class indicators, test, 10 comp.", "R pls `oscorespls` on one-hot "
                "classes", da.pls_.predict(X[test]), rp)
    agree = float(np.mean(classes[np.argmax(rp, axis=1)] == da.predict(X[test])))
    acc = float(np.mean(da.predict(X[test]) == labels[test]))
    rep.rows.append(Row("PLS-DA predicted origin, test", "R pls, class = largest indicator",
                        1 - agree, "identical", "agrees" if agree == 1 else "DIFFERS",
                        f"Herschel's accuracy on 2022: {100 * acc:.0f} % "
                        f"({int(test.sum())} samples)"))
    counts = {c: int((labels == c).sum()) for c in classes}
    rep.notes.append("Origins and sample counts: " + ", ".join(f"{k} {v}" for k, v in counts.items())
                     + ". Country names translated from the dataset's Chinese labels.")
    rep.notes.append("Attribution (CC BY 4.0): Chen H, Guo J, Wang H, Zhao L. A near-infrared "
                     "spectroscopy dataset for chemical composition prediction and origin "
                     "identification of tobacco leaves. Mendeley Data, v2 (2025), "
                     "doi:10.17632/9z7dgdtggk.2.")
    return rep


if __name__ == "__main__":
    REPORTS.mkdir(parents=True, exist_ok=True)
    rv = subprocess.run([rscript(), "-e", "cat(R.version$major, R.version$minor, sep='.')"],
                        capture_output=True, text=True).stdout.strip()
    pkgs = subprocess.run([rscript(), "-e", ".libPaths(c(Sys.getenv('R_LIBS_USER'), .libPaths())); "
                           "cat(as.character(packageVersion('pls')), as.character(packageVersion('mdatools')))"],
                          capture_output=True, text=True).stdout.split()
    env = {"commit": git_commit(), "Python": platform.python_version(), "NumPy": np.__version__,
           "SciPy": scipy.__version__, "scikit-learn": sklearn.__version__, "R": rv,
           "pls": pkgs[0], "mdatools": pkgs[1]}
    summary = ["# Parity reports", "",
               "Herschel's results compared with open implementations run as black boxes and with "
               "published results. Regenerate with `python parity/run_parity.py` (needs R with "
               "pls and mdatools, and the datasets of `datasets/registry.json`).", "",
               "| Dataset | Comparisons | Agree | Convention differs | Explained | Differ |",
               "|---|---|---|---|---|---|"]
    only = set(sys.argv[1:])
    builders = (gasoline_report, tecator_report, simdata_report, mango_report, tobacco_report)
    for build in builders:
        if only and build.__name__.replace("_report", "") not in only:
            continue
        rep = build()
        (REPORTS / f"{rep.name}.md").write_text(rep.markdown(env), encoding="utf-8", newline="\n")
        v = [row.verdict for row in rep.rows]
        agree, conv, differ = v.count("agrees"), v.count("convention differs"), v.count("DIFFERS")
        other = len(v) - agree - conv - differ
        summary.append(f"| [{rep.title}]({rep.name}.md) | {len(v)} | {agree} | {conv} | {other} | "
                       f"{differ} |")
        print(f"{rep.name}: {len(v)} comparisons, {agree} agree, {conv} convention, "
              f"{other} explained, {differ} differ")
    summary += ["", "*Explained* covers numerical conditioning, a method that is not the same as "
                "Herschel's, and results whose method is not documented; each report says which."]
    (REPORTS / "README.md").write_text("\n".join(summary) + "\n", encoding="utf-8", newline="\n")
    (REPORTS / "environment.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8", newline="\n")
