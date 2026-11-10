# Design decisions

The log of every choice that shapes Herschel's numbers, files or API: what, why, who decided and
when. Khaled Hawas decides the conventions and the tolerances. Choices made by the implementing
agent are marked *provisional* and stand until he changes them.

Open questions use the IDs referenced in the [spec](spec.md): **C** conventions, **T** tolerances,
**F** model-file format, **DS** datasets. When one is answered it moves to *Decided*, with the date
and the decider.

## Decided

| ID | Date | Decided by | What | Why |
|---|---|---|---|---|
| D-001 | 2026-11-10 | Khaled Hawas | The project is named Herschel. | |
| D-002 | 2026-11-10 | Project brief | v1 scope as in spec §1; later: calibration transfer, SIMCA, local regression, Java runtime. | |
| D-003 | 2026-11-10 | Project brief | Methods are implemented from published literature; open implementations are only run as black boxes for comparison; each method's sources go on its theory page. | Clean-room provenance; some open implementations are GPL. |
| D-004 | 2026-11-10 | Agent, provisional | One repository for the Python library, the C# runtime, golden files, parity and docs. | Golden files and cross-runtime checks need one source of truth. |
| D-005 | 2026-11-10 | Agent, provisional | Python ≥ 3.11; NumPy, SciPy, scikit-learn; `herschel.runtime` needs NumPy only. | 3.10 reaches end of life in October 2026; a light runtime suits instrument PCs. |
| D-006 | 2026-11-10 | Brief + agent, provisional | C# runtime targets `netstandard2.0;net10.0` with no package dependencies; it carries its own small JSON reader. | `netstandard2.0` has no built-in JSON parser; a reader we own also behaves the same on every framework. |
| D-007 | 2026-11-10 | Agent, provisional | The axis reaches axis-aware steps as a `fit` keyword passed by `SpectralPipeline`, and is propagated through the chain; standalone steps work in column indices. | Keeps steps scikit-learn compatible without metadata routing. |
| D-008 | 2026-11-10 | Agent, provisional | The model file stores derived operators (Savitzky–Golay kernels and edge operators, detrending bases, limits), so runtimes do arithmetic only. | Removes the main sources of cross-runtime disagreement; keeps runtimes small. |
| D-009 | 2026-11-10 | Agent, provisional | `float64` throughout; missing values are an error in v1. | |
| D-010 | 2026-11-10 | Agent, provisional | Iterative NIPALS (PLS2, PCA option) stops when the relative change in the score vector is below 1e-12, at most 500 iterations, and raises if it does not converge. | Deterministic, and tight enough for parity. |
| D-011 | 2026-11-10 | Agent, provisional | Estimator-check exceptions. `SavitzkyGolay` is expected to fail 6 scikit-learn checks, because they use 2-column data and the method needs at least `window` points. `MSC` is expected to fail 3 checks, because they standardise the columns first, which makes the mean spectrum (MSC's reference) constant and the correction undefined. `PCR` is expected to fail `check_regressors_train`: the check's data have one informative variable among 10 independent ones, and PCR's 2 components are chosen without looking at y (a test shows PCR with all 10 components passes). All other estimators pass every check. The list lives in `python/tests/test_estimator_checks.py`. | The alternatives, shrinking the window, inventing a reference or making PCR look at y, would change the method's meaning to satisfy a test. |
| D-012 | 2026-11-10 | Agent, provisional | When no X–Y covariance is left (below 1e-10 of the initial covariance), the remaining PLS components (NIPALS or SIMPLS) are principal components of the X residual. They explain no Y, so predictions equal those with fewer components. A warning says so. If X itself is exhausted, fitting raises an error giving the rank. | The PLS weight is undefined there; iterating on rounding noise never converges. This keeps the requested number of components, so cross-validation folds stay comparable. It happens with two-class PLS-DA on small symmetric data. |
| D-013 | 2026-11-10 | Agent, provisional; revised 2026-11-10 | Jackson–Mudholkar's Q limit needs h0 > 0. Uneven residual eigenvalues (a few large, many tiny) can make h0 ≤ 0. The limit is then **Box's approximation computed from the same residual eigenvalues** (`box-eigenvalues`), with a warning, and the method used is recorded in the model file. | It happens often: in two of the six golden models and in two of five gasoline PCA models. The first version fell back to Box with moments estimated from the calibration Q values, which was 12–15 % off the exact quantile in those cases (parity reports, simulation section). Box from the eigenvalues assumes the same model as Jackson–Mudholkar, is always defined, and came within 1.1 % of the exact quantile in all 19 simulated cases. |
| D-014 | 2026-11-10 | Agent, provisional | A spectrum (or variable) counts as constant when its standard deviation is at most 1e-10 × max(|mean|, 1). | A first test showed a constant spectrum of 150 points has a computed standard deviation of 2.2e-16 from rounding alone, just above a machine-epsilon threshold. Runtimes summing in different orders could then disagree on whether to divide by noise. 1e-10 is far above rounding, and far below any real spectral variation. |

## Open: conventions (C)

Each has a recommended default, used until decided. All options are implemented as parameters
where that is cheap, so a decision changes a default, not the code.

| ID | Question | Options | Recommended |
|---|---|---|---|
| C-1 | Savitzky–Golay at the spectrum's edges | (a) fit the polynomial to the first/last window and evaluate it there; (b) mirror padding; (c) repeat the end value; (d) truncate (spectrum gets shorter) | **(a)**, default; (b)–(d) as options. Keeps the length and is the least-squares extension of the method (Gorry 1990). |
| C-2 | Savitzky–Golay derivative units | (a) per point; (b) per axis unit, using the axis spacing | **(a)** default, (b) via `delta`. Non-uniform axes raise an error. |
| C-3 | Degrees of freedom in standard deviations and variances (autoscaling, SNV, score variance for T², residual eigenvalues for Q limits) | (a) n − 1; (b) n | **(a) n − 1** everywhere, with a `ddof` parameter where users set it. Note: scikit-learn's `StandardScaler` uses n. |
| C-4 | Zero variance: a variable in autoscaling, a constant spectrum in SNV or MSC | (a) leave it unscaled (scale 1) and warn, so it is centred to zeros; (b) raise | **(a)**, one rule for all three. A constant spectrum (a dead or saturated detector) then gets a large Q, so the model flags it instead of failing the whole batch. |
| C-5 | Who centres the data | (a) models centre X and Y themselves (`center=True`); (b) only explicit preprocessing steps centre | **(a)**. A `MeanCenter` step before a model is then redundant but harmless. |
| C-6 | Signs of components | (a) flip each component so the largest-magnitude element of its X-loading is positive (ties: lowest index); (b) positive sum of loadings; (c) positive correlation of scores with the first response | **(a)** for all models. Signs never change predictions, T² or Q; parity aligns signs before comparing. |
| C-7 | Cross-validation splits | contiguous blocks: the first n mod k blocks get one extra sample; interleaved: sample i goes to fold i mod k; random subsets: a seeded shuffle split into k folds, repeated r times; groups (replicates) always stay together; RMSECV = √(PRESS/n), PRESS averaged over repeats | **As listed**, and the **whole pipeline is refitted in every fold** (including MSC reference and scaling), the honest estimate. *Evidence (parity, 2026-11-10):* Herschel's contiguous-block and interleaved splits are identical to R `pls`'s `consecutive` and `interleaved` segments, including uneven cases (50 samples in 7 folds, 172 in 10, 100 in 7). RMSECV then agrees with R to 3e-9 or better. |
| C-8 | Default rule for choosing the number of components | (a) one-sigma: fewest components within one standard error of the minimum RMSECV; (b) global minimum; (c) first local minimum; (d) Haaland–Thomas F-test, α = 0.25; (e) van der Voet randomisation test | **(a)** as the default of `select_n_components`; all five available. Fitting never chooses on its own. |
| C-9 | T² confidence limit | (a) `A(n−1)/(n−A) · F(1−α; A, n−A)`, the form most software uses; it ignores the uncertainty in the estimated mean. (b) `A(n²−1)/(n(n−A)) · F(1−α; A, n−A)`, the limit for a new observation that was not in the calibration set (Tracy, Young & Mason 1992). It is larger than (a) by the factor (n+1)/n, about 2 % at n = 50. (c) `((n−1)²/n) · Beta(1−α; A/2, (n−A−1)/2)`, the limit for the calibration samples themselves (same paper). (d) χ²_A, the large-n limit | **(b) for new spectra**: it is what model files store and runtimes report. **(c) for the calibration samples** in training diagnostics. (a) and (d) are available as options; parity reports convert between (a) and (b) with the exact factor. *Revised on 2026-11-10 after review; the first draft recommended (a).* *Evidence (parity, 2026-11-10):* (a) agrees exactly with mdatools' T² limit. (b) is exactly (n+1)/n times (a). In leave-one-out checks on gasoline (n = 50), Tecator (172) and simdata (100), the two give the same coverage: the difference is principle, not practice, at these sizes. |
| C-10 | Q confidence limit | (a) Jackson–Mudholkar (1979), from the residual eigenvalues; (b) Box's scaled χ² with moments estimated from the calibration Q values (Nomikos & MacGregor 1995); (c) Box's scaled χ² from the residual eigenvalues (Box 1954) | **(a)** default; (c) where (a) is undefined (D-013); (b) as an option. *Evidence (parity, 2026-11-10):* (a) agrees with mdatools to 1e-6 where it is defined. Simulating the exact quantile under the Gaussian model all three assume, (c) was within 1.1 % in 19 cases, (a) 1.5–5 % high and twice undefined, and (b) from −25 % to +61 %. On the real spectra (leave-one-out), every method flags more than 5 % once there are 4 or more components: 8–13 % on Tecator and up to 22 % on gasoline for (a) and (c), against 5–8 % and 12–14 % for (b). Real spectra are not Gaussian. Limits from cross-validated residuals could be a later option. |
| C-11 | Confidence levels stored in model files | | **95 % and 99 %**; the Python library computes any level. |
| C-12 | Leverage | (a) `1/n + T²/(n−1)` (includes the centring term); (b) without `1/n` | **(a)** |
| C-13 | PLS-DA | coding and decision rule | **One-hot 0/1 coding; the class is the column with the largest prediction** (for two classes this equals a 0.5 threshold). T² and Q flag spectra unlike the training classes. Other rules later. |
| C-14 | Runtime input checks | axis tolerance; missing axis; bad values | **The axis is required and must match within the file's `match_tolerance` (default 1e-6 of the mean axis spacing); an explicit opt-out checks the length only; non-finite values are an error.** No resampling in v1. |
| C-15 | Region bounds | | **Inclusive** at both ends in axis units. |
| C-16 | VIP | | **Wold's VIP with normalised weights and the Y variance explained per component, summed over responses for PLS2** (Chong & Jun 2005). *Evidence (parity, 2026-11-10):* VIP depends on which weights are used. mdatools computes it from SIMPLS weights, and Herschel's VIP for a SIMPLS model agrees with mdatools to 3e-12. A NIPALS model's VIP uses the NIPALS weights W, as Wold defined it, and differs by 15–21 % on the same data. Recommendation: VIP uses the fitted model's own weights, as now, and the docs say so. |
| C-17 | Divisor in RMSEC | (a) n, the same formula as RMSECV and RMSEP; (b) n − A − 1, corrected for the degrees of freedom the fit uses | **(a) for RMSEC, and (b) as a separate, named statistic, SEC** (`herschel.metrics.sec`). Both conventions are common, and the literature mostly calls the corrected one SEC. Two names for two formulas avoid silent mismatches when users compare numbers. *Revised on 2026-11-10 after review.* |

## Open: tolerances (T)

A value `a` agrees with a reference `b` when `|a − b| ≤ atol + rtol·|b|`, element by element.
`atol` is relative to the size of the quantity (for example, `atol` 1e-12 means 1e-12 × the
largest |b| of that quantity), so that elements near zero are not judged by `rtol` alone. The first
tests showed why. Two exactly equivalent PLS algorithms agree to 1e-11 on the coefficient vector's
scale, but a coefficient close to zero then differs by 1e-9 in relative terms.

| ID | Comparison | Recommended |
|---|---|---|
| T-1 | Runtimes against the Python reference, and the authoring pipeline against the Python runtime, on the same model file (predictions, T², Q, scores) | **rtol 1e-9, atol 1e-12**. Measured on 2026-11-10 over the six golden cases: the C# runtime differs from the Python reference by at most 8.5e-15 of each quantity's scale, on both .NET 10 and .NET Framework 4.8. That leaves a margin of about 100. `DiscrepancyReport` in the C# tests prints these numbers. |
| T-2 | Herschel against an open implementation using the same algorithm and conventions (coefficients, predictions, RMSECV with the same segments, limits) | **rtol 1e-6**; scores and loadings after sign alignment. Where conventions differ, the report states the difference and checks it after converting. *Measured (parity, 2026-11-10):* 103 comparisons on 3 datasets. Every comparison of the same algorithm and convention agrees within 1e-6 except one: SIMPLS coefficients on Tecator beyond 12 components, where coefficients reach 1,600. For one response, SIMPLS equals NIPALS, the exact answer. At 15 components Herschel's SIMPLS is 3.4e-6 from it and R's is 8.1e-6, so the excess comes from conditioning. NIPALS agrees with R to 3.5e-13. |
| T-3 | Herschel against a published result | **Agreement to the digits published** (for example RMSEP 0.52 means within ±0.005), or a written explanation. *Measured:* the R pls manual's gasoline LOO RMSECV and test RMSEP for 1–10 components agree to all 4 published digits. Tecator's published SEP 2.78 for a 10-component linear model is reproduced (2.78). |

## Open: model-file format (F)

| ID | Question | Recommended |
|---|---|---|
| F-1 | Container, arrays, integrity, extension | **One JSON file**; arrays as base64 little-endian float64 (bit-exact); SHA-256 at a fixed offset at the start of the file, over the file with the digest zeroed; extension `.herschel`; runtimes always verify and refuse failures; unknown types or members outside `metadata`/`extensions` are refused. Alternative considered: a ZIP of `manifest.json` (per-entry hashes), `model.json` and raw `.f64` arrays. It is equally simple to verify but harder to read and needs a ZIP reader in every runtime. Signing is later. |

## Open: datasets (DS)

| ID | Question | Recommended |
|---|---|---|
| DS-1 | Datasets for parity and tutorials | **Tecator, gasoline, mango dry matter, tobacco NIR and `simdata`; fruit purées optional** (spec §7). Datasets with no stated terms (yarn, corn, IDRC 2002, NIRsoil) are not used in v1, although none of their terms forbid use; LUCAS is restricted. Datasets without a redistribution clause are downloaded at test time, never committed. |
