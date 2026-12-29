# Principal component analysis (PCA)

`herschel.models.PCA(n_components=2, algorithm="svd", center=True)` · model type `pca`

## What it does

PCA describes the spectra by a few orthogonal directions of largest variance, the loadings $P$,
and each spectrum's coordinates along them, the scores $T$. In spectroscopy it is used to explore
data, and its T² and Q statistics tell whether a new spectrum resembles the calibration set.

## Definition

With $X_c$ the centred spectra and the singular value decomposition $X_c = U S V^{\top}$:

$$
T = U_{[:, 1..A]}\, S_{[1..A]}, \qquad P = V_{[:, 1..A]}, \qquad X_c = T P^{\top} + E
$$

The scores of a new spectrum are $t = (x - \bar x) P$. The variance of component $a$ is
$s_a^2 = t_a^{\top} t_a / (n - 1)$.

`algorithm="nipals"` extracts components one at a time, by the NIPALS power iteration with
deflation (Wold et al. 1987). It stops when the score vector changes by less than $10^{-12}$
relative, after at most 500 iterations, and raises an error if it has not converged by then
(D-010).

## Conventions

- **Centring (C-5):** on by default.
- **Variance divisor (C-3):** $n - 1$.
- **Signs (C-6):** each component is flipped so that its loading's largest-magnitude element is
  positive (ties: lowest index). Signs never change T², Q or predictions.
- **Number of components:** at most $\min(n - 1, p)$ when centring.

## Checked by

`test_models.py`: SVD and NIPALS agree with scikit-learn's `PCA`, after sign alignment (scores,
loadings and explained variance, to $10^{-8}$). The sign convention holds, and Q equals the part of
$\|x_c\|^2$ the scores leave unexplained. In the parity reports, eigenvalues, T² and Q agree with
R `mdatools` on all five datasets.

## References

- Wold S, Esbensen K, Geladi P (1987) Principal component analysis. *Chemometrics and Intelligent
  Laboratory Systems* 2:37–52.
  <https://doi.org/10.1016/0169-7439(87)80084-9>
- Jackson JE (1991) *A User's Guide to Principal Components*. Wiley.
- Jolliffe IT (2002) *Principal Component Analysis*, 2nd ed. Springer.
- Golub GH, Van Loan CF (2013) *Matrix Computations*, 4th ed. Johns Hopkins University Press.
