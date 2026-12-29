# Q residuals and their limits

`model.q_residuals(X)`, `herschel.diagnostics.q_limit(...)`

## What it measures

Q (also called the squared prediction error) is the part of a spectrum the model cannot
describe. A large Q means something the calibration never contained: a new compound, a fault, a
different sample presentation.

## Definition

$$
e = (x - \bar x) - t P^{\top}, \qquad Q = \sum_{k=1}^{p} e_k^2
$$

computed after all preprocessing. The calibration residuals' covariance (divisor $n - 1$) has
eigenvalues $\lambda_j$, and $\theta_k = \sum_j \lambda_j^k$.

## Limits

| Method | Limit |
|---|---|
| `jackson-mudholkar` (default) | $\theta_1 \left[ \dfrac{z_c \sqrt{2\theta_2 h_0^2}}{\theta_1} + 1 + \dfrac{\theta_2 h_0 (h_0 - 1)}{\theta_1^2} \right]^{1/h_0}$, with $h_0 = 1 - \dfrac{2\theta_1\theta_3}{3\theta_2^2}$ |
| `box-eigenvalues` | $g\,\chi^2_c(h)$, with $g = \theta_2/\theta_1$, $h = \theta_1^2/\theta_2$ |
| `box` | $g\,\chi^2_c(h)$, with $g = v/(2m)$, $h = 2m^2/v$, where $m$ and $v$ are the mean and variance of the calibration Q values |

All three approximate the distribution of $Q = \sum_j \lambda_j z_j^2$ ($z_j$ standard
normal), which is the model for a new spectrum with Gaussian scores. Jackson–Mudholkar needs
$h_0 > 0$. Uneven eigenvalues (a few large, many tiny) can make $h_0 \le 0$, and then Herschel
uses `box-eigenvalues` instead, with a warning, and records the method used (D-013).

## Conventions

- **Limit (C-10):** `jackson-mudholkar`, with `box-eigenvalues` where it is undefined.
- **Eigenvalue divisor (C-3):** $n - 1$.

## Checked by

`test_models.py`: Monte Carlo coverage of all three methods on Gaussian data, the fallback, and
`box-eigenvalues` against the exact quantile on an extreme spectrum.

The parity reports compare each limit with the exact 95 % quantile of $\sum_j \lambda_j z_j^2$,
computed by Imhof's (1961) method and guarded by a Monte Carlo check. Over 37 cases on five
datasets:

| Method | Error against the exact quantile |
|---|---|
| `box-eigenvalues` | within 1.1 % |
| `jackson-mudholkar` | −1.7 % to +4.8 %, undefined 3 times |
| `box` | −25 % to +61 % |

Where defined, Jackson–Mudholkar agrees with R `mdatools`. On real spectra (left out and
refitted), every theoretical Q limit is exceeded by more than 5 % at higher component counts,
because real spectra are not Gaussian. See [cross-validated limits](cross-validated-limits.md).

## References

- Jackson JE, Mudholkar GS (1979) Control procedures for residuals associated with principal
  component analysis. *Technometrics* 21:341–349.
  <https://doi.org/10.1080/00401706.1979.10489779>
- Box GEP (1954) Some theorems on quadratic forms applied in the study of analysis of variance
  problems, I. Effect of inequality of variance in the one-way classification. *Annals of Mathematical Statistics* 25:290–302.
  <https://doi.org/10.1214/aoms/1177728786>
- Nomikos P, MacGregor JF (1995) Multivariate SPC charts for monitoring batch processes.
  *Technometrics* 37:41–59.
  <https://doi.org/10.1080/00401706.1995.10485888>
- Imhof JP (1961) Computing the distribution of quadratic forms in normal variables.
  *Biometrika* 48:419–426.
  <https://doi.org/10.1093/biomet/48.3-4.419>
- Jackson JE (1991) *A User's Guide to Principal Components*. Wiley.
