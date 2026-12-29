# Hotelling's T², its limits and leverage

`model.hotelling_t2(X)`, `model.leverage(X)`, `herschel.diagnostics.t2_limit(...)`

## What it measures

T² measures how far a spectrum's scores lie from the centre of the calibration scores, in units
of each component's spread. A large T² means an unusual combination of the variation the model
knows. It is an extrapolation warning, even when the spectrum is well described.

## Definition

With scores $t = (x - \bar x) R$ and calibration score variances
$s_a^2 = t_a^{\top} t_a / (n - 1)$:

$$
T^2 = \sum_{a=1}^{A} \frac{t_a^2}{s_a^2}, \qquad
h = \frac{1}{n} + \frac{T^2}{n - 1}
$$

$h$ is the leverage: for orthogonal scores it is the diagonal of the hat matrix of
$[\mathbf{1}, T]$. Over the calibration samples, T² sums to exactly $A(n-1)$.

## Limits

Herschel offers four 95 % (or any $c$) limits, after Tracy, Young & Mason (1992):

| Method | Limit | Use |
|---|---|---|
| `f-new-observation` (default) | $\dfrac{A(n^2-1)}{n(n-A)}\, F_{c}(A,\, n-A)$ | a spectrum not in the calibration set |
| `beta-calibration` | $\dfrac{(n-1)^2}{n}\, \mathrm{Beta}_{c}\!\left(\tfrac{A}{2},\, \tfrac{n-A-1}{2}\right)$ | the calibration samples themselves (`diagnose_calibration`) |
| `f` | $\dfrac{A(n-1)}{n-A}\, F_{c}(A,\, n-A)$ | the form most software uses; it ignores the uncertainty of the mean |
| `chi2` | $\chi^2_{c}(A)$ | large $n$ |

`f-new-observation` is exactly $(n+1)/n$ times `f`. Model files store the default at 95 % and
99 %. A second, empirical set is available from cross-validation; see
[cross-validated limits](cross-validated-limits.md).

## Conventions

- **Variance divisor (C-3):** $n - 1$.
- **Limit (C-9):** `f-new-observation` for new spectra and `beta-calibration` for the
  calibration samples; `f` and `chi2` are options.
- **Leverage (C-12):** includes the $1/n$ centring term.
- **Confidence levels (C-11):** 95 % and 99 % are stored.

## Checked by

`test_models.py`:

- Calibration T² sums to $A(n-1)$ for every model type.
- Leverage equals the hat-matrix diagonal.
- The limit forms are related exactly as stated.
- A Monte Carlo test shows the new-observation limit exceeded by 5 % of new Gaussian
  observations.

In the parity reports, T² agrees with R `mdatools` for calibration and test spectra. Its limit
equals Herschel's `f`, and Herschel's default is $(n+1)/n$ larger. On real spectra (left out and
refitted), all theoretical T² limits are exceeded by more than 5 % at higher component counts:
up to 17 % on mango.

## References

- Hotelling H (1931) The generalization of Student's ratio. *Annals of Mathematical Statistics*
  2:360–378.
  <https://doi.org/10.1214/aoms/1177732979>
- Tracy ND, Young JC, Mason RL (1992) Multivariate control charts for individual observations.
  *Journal of Quality Technology* 24:88–95.
  <https://doi.org/10.1080/00224065.1992.12015232>
- Jackson JE (1991) *A User's Guide to Principal Components*. Wiley.
- MacGregor JF, Kourti T (1995) Statistical process control of multivariate processes. *Control
  Engineering Practice* 3:403–414.
  <https://doi.org/10.1016/0967-0661(95)00014-L>
- Martens H, Næs T (1989) *Multivariate Calibration*. Wiley. (leverage)
