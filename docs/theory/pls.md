# Partial least squares regression (PLS)

`herschel.models.PLS(n_components=2, algorithm="nipals", center=True, scale_y=False)` · model
type `pls`

## What it does

PLS finds components of the spectra that covary most with the responses, then regresses the
responses on them. With one response it is PLS1; with several, PLS2. It is the standard
calibration method of NIR spectroscopy.

## Definition

**NIPALS** (Geladi & Kowalski 1986; Wold, Sjöström & Eriksson 2001). Start from the centred
$E_0 = X_c$ and $F_0 = Y_c$. For each component $a$:

$$
w_a \propto E_{a-1}^{\top} u, \ \|w_a\| = 1, \qquad
t_a = E_{a-1} w_a, \qquad
q_a = \frac{F_{a-1}^{\top} t_a}{t_a^{\top} t_a}, \qquad
u = \frac{F_{a-1} q_a}{q_a^{\top} q_a}
$$

The four steps repeat until $t_a$ converges; with one response, one pass suffices. Then:

$$
p_a = \frac{E_{a-1}^{\top} t_a}{t_a^{\top} t_a}, \qquad
E_a = E_{a-1} - t_a p_a^{\top}, \qquad
F_a = F_{a-1} - t_a q_a^{\top}
$$

**SIMPLS** (de Jong 1993). It deflates the cross-product $S = X_c^{\top} Y_c$ instead of $X$.
Each weight vector $r_a$ is the dominant left singular direction of the current $S$. The scores
$t_a = X_c r_a$ have unit length, and $S$ is projected away from the span of the loadings found so
far. For one response, SIMPLS and NIPALS give the same model; for several, slightly different
ones.

**Both.** With rotations $R$ such that $T = X_c R$ (for NIPALS, $R = W (P^{\top} W)^{-1}$), the
coefficients and predictions are:

$$
B = R\, Q^{\top}, \qquad \hat y = (x - \bar x) B \cdot s_y + \bar y
$$

with $s_y$ the response scales (1 unless `scale_y`). Components are nested, so the model with $a$
components uses the first $a$ columns of $R$ and $Q$. Cross-validation uses this to evaluate every
number of components from one fit.

## Conventions

- **Centring (C-5):** X and Y are centred; Y is scaled only with `scale_y=True` (divisor
  $n - 1$).
- **Signs (C-6):** each component is flipped so that its X-loading's largest-magnitude element is
  positive.
- **Score scale:** NIPALS scores have their natural scale; SIMPLS scores have unit length. T², Q
  and predictions do not depend on it.
- **Convergence (D-010):** iterative NIPALS stops at $10^{-12}$ relative change in $t_a$, after at
  most 500 iterations.
- **No covariance left (D-012):** when $\|E^{\top} F\|$ falls below $10^{-10}$ of its initial
  value, no PLS direction exists. The remaining components are then the principal components of
  the X residual. They explain no Y, and a warning says so.

## Checked by

`test_models.py`:

- NIPALS matches scikit-learn's `PLSRegression` (`scale=False`) for PLS1 and PLS2.
- PLS1 NIPALS equals SIMPLS.
- Nested predictions equal separately fitted models.
- With all components, the result equals ordinary least squares.

In the parity reports:

- Coefficients and predictions agree with R `pls`'s `oscorespls` (NIPALS) and `kernelpls` to
  $7 \times 10^{-10}$ or better, and with `simpls` within $10^{-6}$ on all five datasets.
- The exception is SIMPLS beyond 12 components on Tecator, where the coefficients reach about
  1,600. There both SIMPLS implementations drift from the exact NIPALS answer, R's further than
  Herschel's.

## References

- Geladi P, Kowalski BR (1986) Partial least-squares regression: a tutorial. *Analytica Chimica
  Acta* 185:1–17.
  <https://doi.org/10.1016/0003-2670(86)80028-9>
- Höskuldsson A (1988) PLS regression methods. *Journal of Chemometrics* 2:211–228.
  <https://doi.org/10.1002/cem.1180020306>
- de Jong S (1993) SIMPLS: an alternative approach to partial least squares regression.
  *Chemometrics and Intelligent Laboratory Systems* 18:251–263.
  <https://doi.org/10.1016/0169-7439(93)85002-X>
- Wold S, Sjöström M, Eriksson L (2001) PLS-regression: a basic tool of chemometrics.
  *Chemometrics and Intelligent Laboratory Systems* 58:109–130.
  <https://doi.org/10.1016/S0169-7439(01)00155-1>
