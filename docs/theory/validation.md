# Validation: cross-validation, figures of merit, number of components

`herschel.validation`, `herschel.metrics`

## Cross-validation splits

Each splitter works on *units*: samples, or groups when `groups` is given, in order of first
appearance. Replicate scans of one sample therefore stay together.

| Splitter | Rule for $n$ units and $k$ folds |
|---|---|
| `ContiguousBlocks(k)` | consecutive blocks; the first $n \bmod k$ blocks get one extra unit |
| `Interleaved(k)` | unit $i$ goes to fold $i \bmod k$ |
| `RandomSubsets(k, r, seed)` | a PCG64 shuffle with `seed`, cut into blocks as above, repeated $r$ times |
| `LeaveOneOut()` | one unit at a time |

The splitters work with scikit-learn's `cv=` arguments.

## RMSECV for every number of components

`cross_validate_components` refits the whole estimator, preprocessing included, in every fold.
It evaluates $1..A$ components from one fit per fold, which is valid because components are
nested. With $\hat y_{i,a}$ the prediction for left-out sample $i$ with $a$ components:

$$
\mathrm{PRESS}_a = \sum_i (\hat y_{i,a} - y_i)^2, \qquad
\mathrm{RMSECV}_a = \sqrt{\mathrm{PRESS}_a / n}
$$

With repeated random subsets, PRESS is averaged over the repeats.

## Figures of merit

| Name | Formula |
|---|---|
| RMSEC, RMSECV, RMSEP | $\sqrt{\tfrac{1}{n}\sum (\hat y - y)^2}$ on calibration, cross-validated or test predictions |
| SEC | $\sqrt{\tfrac{1}{n - A - 1}\sum (\hat y - y)^2}$ on calibration predictions |
| bias | $\tfrac{1}{n}\sum (\hat y - y)$ |
| SEP | $\sqrt{\tfrac{1}{n-1}\sum (\hat y - y - \mathrm{bias})^2}$ |
| R², Q² | $1 - \sum(\hat y - y)^2 / \sum (y - \bar y)^2$ |

Other sources sometimes call RMSEP "SEP" (the Tecator documentation does, for example);
Herschel keeps the two names apart.

## Choosing the number of components

`select_n_components(result, rule)`. Fitting never chooses on its own.

| Rule | Choice |
|---|---|
| `onesigma` (default) | the fewest components whose CV mean squared error is within one standard error of the minimum; the standard error comes from the fold-level errors |
| `min` | the minimum RMSECV |
| `first-local-min` | the first number of components after which RMSECV rises |
| `haaland-thomas` | the fewest components with $\mathrm{PRESS}_a / \mathrm{PRESS}_{\min} < F_{1-\alpha}(n, n)$, $\alpha = 0.25$ |
| `randomization` | the fewest components whose squared errors are not significantly larger than at the minimum, by a paired sign-flip randomisation test, $\alpha = 0.05$ |

## Conventions

- **Splits and refitting (C-7):** as above, with the whole pipeline refitted in every fold.
- **Default rule (C-8):** `onesigma`.
- **RMSEC divisor (C-17):** $n$; SEC uses $n - A - 1$.

## Checked by

`test_pipeline_validation.py`:

- The fold rules, with groups and seeds.
- Contiguous blocks equal scikit-learn's `KFold`.
- RMSECV equals scikit-learn's `cross_val_predict`.
- Preprocessing is refitted in each fold.
- PRESS is averaged over repeats.
- Every selection rule, on a known curve.

In the parity reports, contiguous and interleaved splits are identical to R `pls`'s
`consecutive` and `interleaved` segments, uneven splits included. RMSECV then agrees with R to
$3 \times 10^{-9}$ or better. The R `pls` manual's published leave-one-out RMSECV for gasoline is
reproduced to all four digits.

## References

- Wold S (1978) Cross-validatory estimation of the number of components in factor and principal
  components models. *Technometrics* 20:397–405.
  <https://doi.org/10.1080/00401706.1978.10489693>
- Haaland DM, Thomas EV (1988) Partial least-squares methods for spectral analyses. 1. Relation
  to other quantitative calibration methods and the extraction of qualitative information.
  *Analytical Chemistry* 60:1193–1202.
  <https://doi.org/10.1021/ac00162a020>
- van der Voet H (1994) Comparing the predictive accuracy of models using a simple randomization
  test. *Chemometrics and Intelligent Laboratory Systems* 25:313–323.
  <https://doi.org/10.1016/0169-7439(94)85050-X>
- Mevik BH, Cederkvist HR (2004) Mean squared error of prediction (MSEP) estimates for principal
  component regression (PCR) and partial least squares regression (PLSR). *Journal of
  Chemometrics* 18:422–429.
  <https://doi.org/10.1002/cem.887>
- Hastie T, Tibshirani R, Friedman J (2009) *The Elements of Statistical Learning*, 2nd ed.
  Springer. (§7.10, the one-standard-error rule)
