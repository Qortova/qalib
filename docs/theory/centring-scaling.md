# Mean-centring and autoscaling

`herschel.preprocessing.MeanCenter()`, `Autoscale(ddof=1)` · model-file steps `center`, `autoscale`

## What they do

Mean-centring removes each variable's calibration mean, so models describe variation around the
average spectrum. Autoscaling also divides each variable by its standard deviation, so every
wavelength weighs the same, whatever its absorbance range. Autoscaling suits mixed variables;
for spectra it inflates noisy regions and is used with care.

## Definition

With $\bar x_j$ and $s_j$ the mean and standard deviation of variable $j$ over the $n$ calibration
spectra:

$$
s_j = \sqrt{\frac{1}{n - d} \sum_{i=1}^{n} (x_{ij} - \bar x_j)^2},
\qquad
z_{ij} = \frac{x_{ij} - \bar x_j}{s_j}
$$

where $d$ is `ddof`. Mean-centring returns $x_{ij} - \bar x_j$. New spectra are transformed with
the calibration $\bar x_j$ and $s_j$.

## Conventions

- **Degrees of freedom (C-3):** `ddof = 1` by default, the sample standard deviation. Note that
  scikit-learn's `StandardScaler` uses $n$ (`ddof = 0`).
- **Zero variance (C-4):** a variable is constant when $s_j \le 10^{-10} \max(|\bar x_j|, 1)$
  (D-014). It keeps scale 1 and is only centred, with a warning.
- **Models centre themselves (C-5):** PCA, PLS and PCR centre X and Y by default, so an explicit
  `MeanCenter` before them changes nothing. It exists for pipelines that turn the model's
  centring off.

## Checked by

`python/tests/test_preprocessing.py`: zero means and unit standard deviations for both `ddof`
values, and the zero-variance rule. scikit-learn's estimator checks
(`test_estimator_checks.py`).

## References

- Martens H, Næs T (1989) *Multivariate Calibration*. Wiley.
- Næs T, Isaksson T, Fearn T, Davies T (2002) *A User-Friendly Guide to Multivariate
  Calibration and Classification*. NIR Publications.
