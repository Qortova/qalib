# Herschel v1 specification

Marks such as **[C-n]** (conventions), **[T-n]** (tolerances) and **[F-n]** (file format) refer to
the [decisions log](decisions.md), which gives the options considered and the reasons.

## 1. What Herschel is

An open-source chemometrics library: it takes spectra, gives predictions, lets you author the
models, and reports Hotelling's T² and Q residuals. Every method is implemented from the
published literature and documented with its references. Fitted models are saved to an open,
versioned model file whose specification is a public document, so anyone can write a runtime.

It is a library, not a product: no GUI and no services.

### v1 scope

"v1" is the first feature set and version 1.0 of the file format. The library itself starts at 0.1.0
(decision D-020).

| Area | v1 |
|---|---|
| Preprocessing (scikit-learn transformers) | mean-centring, autoscaling, SNV, MSC, Savitzky–Golay smoothing and derivatives, detrending, region selection |
| Models | PCA, PLS (NIPALS and SIMPLS, single and multiple responses), PCR, PLS-DA |
| Diagnostics | Hotelling's T² and Q residuals with confidence limits, leverage, VIP, scores and loadings |
| Validation | leave-one-out, contiguous blocks, interleaved, random subsets; RMSEC/RMSECV/RMSEP; choosing the number of components |
| Pipeline | one scikit-learn compatible object carrying preprocessing, model and limits; passes scikit-learn's estimator checks |
| Model file | open, documented, versioned; carries the whole pipeline, its limits, the wavelength axis and a hash |
| Runtimes | Python (reference) and C# (NuGet, no dependencies, `netstandard2.0` + `net10.0`); golden-file tests across runtimes |
| Parity | reports on public NIR datasets against scikit-learn, R `pls`, R `mdatools` and published results |
| Docs | API reference, tutorials on public datasets, one theory page per method with its references |
| Packaging and CI | PyPI, conda-forge, NuGet; CI runs all tests and the cross-runtime checks |

Planned for the next version, not v1: calibration transfer between instruments, SIMCA, local
regression, the Java runtime, missing-data handling, model signing.

### Principles

1. **Literature first.** Each method is written from papers and textbooks. Open implementations
   are run as black boxes to compare outputs; their code is not read or translated.
2. **The model file holds every number a runtime needs.** Fitted parameters *and* derived
   operators (Savitzky–Golay kernels, detrending bases, confidence limits) are stored, so a runtime
   does arithmetic only: no fitting, no statistical distributions, no linear-algebra solvers.
   This is what makes cross-runtime agreement achievable and runtimes small.
3. **Conventions are explicit.** Every choice that changes a number (edges, degrees of freedom,
   signs, splits, limits) is a named, documented parameter with a default recorded in the
   decisions log.
4. **Tests are part of the product.** Golden files, parity reports and negative tests can be run by
   someone who did not write the code, with one command per runtime.

## 2. Repository layout

One repository, so golden files and the cross-runtime checks live next to every runtime.

```
docs/                 spec, decisions log, model-file spec, theory pages, tutorials
python/               the `herschel` package (src layout), its tests
dotnet/               the C# runtime, its tests (net10.0 and a .NET Framework test host)
golden/               model files, input spectra and expected outputs shared by all runtimes
parity/               parity harness (Python + R scripts) and generated reports
datasets/             dataset registry: source URL, SHA-256, licence, citation (no data)
.github/workflows/    CI
```

## 3. Python API

Python ≥ 3.11; depends on NumPy, SciPy and scikit-learn. The runtime module (`herschel.runtime`)
needs NumPy only. Data are `float64`, one spectrum per row: `X` has shape `(n_samples, n_points)`.

### 3.1 The wavelength axis

Spectra carry an axis (wavelengths, wavenumbers or another unit). scikit-learn passes plain arrays,
so the axis is handled as follows:

- `herschel.Axis(values, unit)`: strictly monotonic values (increasing or decreasing) and a unit
  (`"nm"`, `"um"`, `"cm-1"` or `"index"`).
- Axis-aware steps take `axis` as a keyword argument of `fit`. `SpectralPipeline` passes it
  automatically and propagates it through the chain (`get_axis_out`, in the spirit of
  `get_feature_names_out`): region selection shortens it, a truncating Savitzky–Golay trims it.
- Used on their own without an axis, axis-aware steps work in column indices. This is also how
  scikit-learn's estimator checks exercise them.

### 3.2 Preprocessing (`herschel.preprocessing`)

All are scikit-learn transformers (`fit`/`transform`, `get_params`/`set_params`, `clone`-safe).

| Class | Fitted state | Notes |
|---|---|---|
| `MeanCenter()` | column means | |
| `Autoscale(ddof=1)` | column means and standard deviations | zero-variance columns: [C-4] |
| `SNV(ddof=1)` | none (row-wise) | Barnes, Dhanoa & Lister (1989) |
| `MSC(reference="mean")` | reference spectrum | fit `x ≈ a + b·ref`, return `(x − a)/b`; Geladi, MacDougall & Martens (1985) |
| `SavitzkyGolay(window, polyorder, deriv=0, delta=1.0, edges="interp")` | convolution kernel and edge operators | Savitzky & Golay (1964), Steinier et al. (1972), Gorry (1990); edges [C-1], units [C-2] |
| `Detrend(order=2)` | orthonormal polynomial basis on the axis | Barnes, Dhanoa & Lister (1989) |
| `RegionSelect(regions)` | resolved index ranges | regions in axis units (inclusive bounds) or column indices |

### 3.3 Models (`herschel.models`)

| Class | Algorithm | Notes |
|---|---|---|
| `PCA(n_components, algorithm="svd")` | SVD of the centred data; `"nipals"` option | Wold, Esbensen & Geladi (1987); Jackson (1991) |
| `PLS(n_components, algorithm="nipals")` | NIPALS (PLS1 and PLS2) or `"simpls"` | Geladi & Kowalski (1986); Wold, Sjöström & Eriksson (2001); de Jong (1993) |
| `PCR(n_components)` | PCA scores, then least squares | Martens & Næs (1989) |
| `PLSDA(n_components, algorithm="nipals")` | PLS2 on one-hot class coding | Barker & Rayens (2003); decision rule [C-13] |

Models centre X and Y themselves by default (`center=True`) [C-5]; Y is not scaled unless
`scale_y=True`. Component signs follow [C-6]. Fitted attributes use chemometric names:
`x_scores_` (T), `x_loadings_` (P), `x_weights_` (W), `x_rotations_` (R, with T = X R),
`y_loadings_` (Q), `coef_` (B), `intercept_`, `explained_variance_`.

### 3.4 Diagnostics (`herschel.diagnostics`)

For new or calibration spectra, after the pipeline's preprocessing and the model's centring:

- **Scores** `t = x R`; **T²** `= Σ_a t_a² / s_a²`, with `s_a²` the calibration score variance
  (degrees of freedom [C-3]).
- **Q** (squared prediction error) `= ‖x − t Pᵀ‖²`.
- **Limits** for T² [C-9] and Q [C-10] at the confidence levels stored in the model [C-11]. T² has
  two named limits: one for new spectra (`f-new-observation`, Tracy, Young & Mason 1992), which
  model files store and runtimes report, and one for the calibration samples
  (`beta-calibration`), used in training diagnostics.
- **Cross-validated limits** (option, decision C-18): `SpectralPipeline(limits_cv=splitter)` also
  fits limits from the T² and Q of cross-validated spectra, stored as a second limit set. The
  theoretical limits stay the default; `diagnose(X, limits="cross-validated")` uses the other.
- **Leverage** [C-12], **VIP** (Wold et al. 1993; Chong & Jun 2005) [C-16], explained variance per
  component for X and Y.
- **Reduced statistics** `T²/T²_lim` and `Q/Q_lim`, and the boolean flags `> 1`.

### 3.5 The pipeline

```python
import herschel as hs
from herschel.preprocessing import SavitzkyGolay, SNV, RegionSelect
from herschel.models import PLS
from herschel.validation import ContiguousBlocks, cross_validate_components, select_n_components

pipe = hs.SpectralPipeline(
    steps=[("sg", SavitzkyGolay(window=15, polyorder=2, deriv=1)),
           ("snv", SNV()),
           ("region", RegionSelect([(1150, 1350), (1600, 1800)]))],
    model=PLS(n_components=10),
    axis=hs.Axis(wavelengths, unit="nm"),
)

cv = cross_validate_components(pipe, X, y, cv=ContiguousBlocks(10), max_components=15)
pipe.set_params(model__n_components=select_n_components(cv, rule="onesigma"))
pipe.fit(X, y)

y_hat = pipe.predict(X_new)
d = pipe.diagnose(X_new)        # d.t2, d.q, d.t2_limit[0.95], d.q_limit[0.95], d.leverage, d.scores, d.outlier
hs.save_model(pipe, "fat.herschel", metadata={"name": "Fat in meat", "responses": [{"name": "fat", "unit": "%"}]})

m = hs.runtime.load("fat.herschel")   # verifies the hash; NumPy only
r = m.apply(X_new, axis=wavelengths)  # r.predictions, r.t2, r.q, r.t2_limit, r.q_limit
```

`SpectralPipeline` is a regressor (PLS, PCR), a classifier (PLS-DA) or a transformer (PCA, whose
`transform` returns scores), with the methods that do not apply hidden (`available_if`). It, and
every transformer and model, passes `sklearn.utils.estimator_checks` (target: no expected
failures; any exception is logged in the decisions log with its reason).

### 3.6 Validation (`herschel.validation`)

- Splitters, compatible with scikit-learn's `cv=` arguments and taking `groups` so that replicate
  scans of one sample stay together: `LeaveOneOut()`, `ContiguousBlocks(n_splits)`,
  `Interleaved(n_splits)`, `RandomSubsets(n_splits, n_repeats, seed)`. Split rules: [C-7].
- `cross_validate_components(pipe, X, y, cv, max_components, groups=None)`: refits the whole
  pipeline in each fold and evaluates every number of components from one fit per fold. Returns
  PRESS, RMSECV, bias and R² per component and response, per-fold values and the cross-validated
  predictions.
- `select_n_components(cv_result, rule=...)` [C-8]. Fitting never chooses the number of
  components on its own.
- `herschel.metrics`: RMSEC, RMSECV, RMSEP, bias, SEP (bias-corrected), R², Q².

## 4. Model file

The normative specification is [model-format.md](model-format.md): encoding, integrity,
every step's and model's members and arithmetic, versioning, the procedure for applying a model,
and the error codes. The format choices are recorded as [F-1]. In short:

- **One UTF-8 JSON file**, extension `.herschel`. Arrays are base64 little-endian float64, so they
  are bit-exact in every runtime. `NaN` and infinities are not allowed.
- **Hash.** The file starts with `{"sha256":"` and 64 hex digits: the SHA-256 of the file with
  those digits zeroed. A runtime checks it with a fixed-offset byte comparison; no
  canonicalisation is needed. Runtimes always verify it and refuse a file that fails. Any byte
  change, line endings included, invalidates the file, so model files are binary for version
  control. The hash gives integrity, not authorship; signing is later.
- **Versioning.** `format_version` is `MAJOR.MINOR`, independent of the library's version. Minor
  versions only add members that readers ignore. Everything inside `axis`, `steps`, `model` and
  `limits` is must-understand.
- **Contents.** The input axis and its match tolerance; the steps, each with its fitted numbers
  and derived operators (Savitzky–Golay kernels and edge operators, detrending bases, region
  index ranges); the model (`pca`, `pls`, `pcr` or `plsda`: mean, rotations, loadings, score
  variances, coefficients); the T² and Q limits per confidence level with their method names;
  and free-form metadata.
- **Applying** is arithmetic only. Scores are `(x − x_mean) R`, T² and Q follow from them, and
  predictions are `ŷ = x B + b₀`.
- **Runtime checks.** The input axis must match within `match_tolerance` [C-14]; there is no
  resampling in v1. Failures have stable codes shared by all runtimes: `MALFORMED`,
  `HASH_MISMATCH`, `UNSUPPORTED_VERSION`, `UNKNOWN_TYPE`, `UNKNOWN_MEMBER`, `SHAPE_MISMATCH`,
  `AXIS_MISMATCH`, `NON_FINITE_INPUT`, `DEGENERATE_SPECTRUM`. Each one has a negative golden file.

## 5. Runtimes

| Runtime | Package | Notes |
|---|---|---|
| Python (reference) | `herschel.runtime`, NumPy only | the authoring pipeline and this runtime must agree [T-1] |
| C# | NuGet package, `netstandard2.0;net10.0`, no package dependencies | small built-in JSON reader; `System.Security.Cryptography` for SHA-256; immutable, thread-safe model objects; `double[][]` and `double[,]` inputs. Tested on `net10.0` and on .NET Framework 4.8 through the `netstandard2.0` build |
| Java | later | the same design works with the JDK alone |

On .NET Framework, decimal-to-double parsing of the few JSON scalars can differ from other runtimes
by one unit in the last place; arrays are unaffected because they are binary.

## 6. Conformance and parity

- **Golden files** (`golden/`): model files covering every step type, edge mode and model type,
  input spectra and the reference outputs from the Python runtime. Each runtime's test suite
  compares against them within [T-1]. Negative files cover every error code.
- **Parity reports** (`parity/`): on each dataset, Herschel against scikit-learn (`PCA`,
  `PLSRegression` with `scale=False`), R `pls` (NIPALS, SIMPLS, PCR, cross-validation with the same
  segments) and R `mdatools` (PCA/PLS, T² and Q limits), and against published results. Each report
  lists, per quantity, the largest absolute and relative differences, the tolerance [T-2]/[T-3] and
  a verdict, and explains every convention difference. Comparisons of scores and loadings align
  signs first.
- **Commands.** `pytest` in `python/`, `dotnet test` in `dotnet/`, and one script that regenerates
  the parity reports from the dataset registry.

## 7. Datasets

Rules: each dataset is registered in `datasets/` with its source, SHA-256, licence, citation and
any attribution text its terms require. No data are committed to the repository: they are
downloaded, or exported from an R package, into `.cache/datasets/`. Datasets whose terms
restrict use or redistribution are not used, and neither are datasets with no stated terms
(decision DS-1).

Licence check of 2026-11-10 (terms read on each source's own page):

| Dataset | Contents | Terms | Use in v1 |
|---|---|---|---|
| Tecator meat (StatLib) | 240 samples, 100 points, 850–1050 nm; moisture, fat, protein; fixed calibration/test split | public domain; redistributable with its permission note attached | **Yes**. Published SEP for a 10-input linear model on fat |
| Gasoline (Kalivas 1997) | 60 samples, 401 points, 900–1700 nm; octane | described by its authors as "available for general use"; no licence | **Yes, downloaded at test time** from the R `pls` package. The R `pls` manual publishes LOO and test-set RMSEP per component: the anchor for parity with R `pls` |
| Mango dry matter (Anderson et al. 2020, Mendeley Data) | thousands of Vis-NIR spectra over several seasons; dry matter | CC BY 4.0 | **Yes, downloaded at test time** (size). Published: SG second derivative, 684–990 nm, last season as test set, RMSEP 1.01 % |
| Tobacco NIR (Mendeley Data, 2025) | 347 samples, 1557 points, 4000–10000 cm⁻¹; 13 responses; 6 origin classes | CC BY 4.0 | **Yes**: multi-response PLS and 6-class PLS-DA. No published numbers found |
| Fruit purées (Holland et al. 1998) | 983 mid-IR spectra, 235 points; 3 classes | CC0 / CC BY | **Optional**, not used yet: PLS-DA on a larger class set (mid-IR, not NIR) |
| `simdata` (R `mdatools`) | simulated UV/Vis mixtures, 150 points | MIT | **Yes**, for parity with `mdatools` |
| Yarn, corn (3 instruments), IDRC 2002 tablets, NIRsoil | | no terms stated by the data owners | **No** in v1; corn and IDRC 2002 are candidates for calibration transfer later, with the hosts' written permission |
| Copenhagen chemometrics datasets | tablets, granules, wheat kernels, diesel, … | "available for public use"; no redistribution clause | **Not needed** in v1; download-at-test-time candidates |
| LUCAS topsoil | | personal, non-transferable licence; no sub-licence | **No** (restricted) |

Each dataset's licence is recorded in the registry.

## 8. Milestones

1. Python core: preprocessing, PCA/PLS/PCR/PLS-DA, diagnostics, estimator checks.
2. Validation and component selection.
3. Model file spec, writer, Python runtime, golden files.
4. C# runtime and the cross-runtime CI job.
5. Parity harness and reports.
6. Docs: theory pages (with references), API reference, tutorials.
7. Packaging and release dry runs (nothing is published without approval).

## References

- Barker M, Rayens W (2003) Partial least squares for discrimination. *J Chemometrics* 17:166–173.
- Barnes RJ, Dhanoa MS, Lister SJ (1989) Standard normal variate transformation and de-trending of near-infrared diffuse reflectance spectra. *Appl Spectrosc* 43:772–777.
- Box GEP (1954) Some theorems on quadratic forms applied in the study of analysis of variance problems, I. Effect of inequality of variance in the one-way classification. *Ann Math Stat* 25:290–302.
- Chong IG, Jun CH (2005) Performance of some variable selection methods when multicollinearity is present. *Chemom Intell Lab Syst* 78:103–112.
- de Jong S (1993) SIMPLS: an alternative approach to partial least squares regression. *Chemom Intell Lab Syst* 18:251–263.
- Geladi P, Kowalski BR (1986) Partial least-squares regression: a tutorial. *Anal Chim Acta* 185:1–17.
- Geladi P, MacDougall D, Martens H (1985) Linearization and scatter-correction for near-infrared reflectance spectra of meat. *Appl Spectrosc* 39:491–500.
- Gorry PA (1990) General least-squares smoothing and differentiation by the convolution (Savitzky–Golay) method. *Anal Chem* 62:570–573.
- Haaland DM, Thomas EV (1988) Partial least-squares methods for spectral analyses. 1. *Anal Chem* 60:1193–1202.
- Jackson JE (1991) *A User's Guide to Principal Components*. Wiley.
- Jackson JE, Mudholkar GS (1979) Control procedures for residuals associated with principal component analysis. *Technometrics* 21:341–349.
- Martens H, Næs T (1989) *Multivariate Calibration*. Wiley.
- Mevik BH, Cederkvist HR (2004) Mean squared error of prediction (MSEP) estimates for PCR and PLSR. *J Chemometrics* 18:422–429.
- Nomikos P, MacGregor JF (1995) Multivariate SPC charts for monitoring batch processes. *Technometrics* 37:41–59.
- Savitzky A, Golay MJE (1964) Smoothing and differentiation of data by simplified least squares procedures. *Anal Chem* 36:1627–1639.
- Steinier J, Termonia Y, Deltour J (1972) Smoothing and differentiation of data by simplified least square procedure. *Anal Chem* 44:1906–1909.
- Tracy ND, Young JC, Mason RL (1992) Multivariate control charts for individual observations. *J Quality Technology* 24:88–95.
- van der Voet H (1994) Comparing the predictive accuracy of models using a simple randomization test. *Chemom Intell Lab Syst* 25:313–323.
- Wold S, Esbensen K, Geladi P (1987) Principal component analysis. *Chemom Intell Lab Syst* 2:37–52.
- Wold S, Johansson E, Cocchi M (1993) PLS: partial least squares projections to latent structures. In: Kubinyi H (ed) *3D QSAR in Drug Design*. ESCOM, pp 523–550.
- Wold S, Sjöström M, Eriksson L (2001) PLS-regression: a basic tool of chemometrics. *Chemom Intell Lab Syst* 58:109–130.

Each reference was checked against publisher or library records on 2026-12-29. The theory pages link the articles by DOI.
