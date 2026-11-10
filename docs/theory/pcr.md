# Principal component regression (PCR)

`herschel.models.PCR(n_components=2, center=True, scale_y=False)` · model type `pcr`

## What it does

PCR regresses the responses on the first $A$ principal component scores of the spectra. Unlike
PLS, it chooses its components without looking at the responses. So it can need more of them,
and it can miss a small, relevant direction.

## Definition

With the PCA scores $T$ and loadings $P$ of the centred spectra (see [PCA](pca.md)), least squares
on the orthogonal scores gives each response's loading:

$$
q_a = \frac{Y_c^{\top} t_a}{t_a^{\top} t_a}, \qquad B = P\, Q^{\top}, \qquad
\hat y = (x - \bar x) B \cdot s_y + \bar y
$$

The rotations are the loadings, $R = P$. A component with zero variance is an error.

## Conventions

As for [PCA](pca.md) (centring C-5, signs C-6) and [PLS](pls.md) (`scale_y`).

## Checked by

`test_models.py`: nested predictions equal separately fitted models, and with all components the
result equals ordinary least squares. scikit-learn's `check_regressors_train` fails for PCR by
design (D-011). Its data have one informative variable among ten independent ones, and two
unsupervised components need not contain it; a test shows that PCR with all ten components
passes. In the parity reports, coefficients, predictions and RMSECV agree with R `pls::pcr` to
$3 \times 10^{-13}$ or better.

## References

- Martens H, Næs T (1989) *Multivariate Calibration*. Wiley.
- Jolliffe IT (2002) *Principal Component Analysis*, 2nd ed. Springer.
