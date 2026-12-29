# Detrending

`herschel.preprocessing.Detrend(order=2)` · model-file step `detrend`

## What it does

Detrending removes from each spectrum a low-order polynomial in wavelength, fitted to that
spectrum by least squares. This takes out curved baselines. Barnes, Dhanoa and Lister proposed a
second-order polynomial after SNV.

## Definition

The axis values are mapped to $[-1, 1]$ for numerical conditioning. Their Vandermonde matrix up
to `order` is factorised as $V = QR$, so $Q$ ($p \times (\text{order} + 1)$) is an orthonormal
basis of the polynomials on the axis:

$$
\mathrm{detrend}(x) = x - Q\,(Q^{\top} x)
$$

The basis $Q$ is computed once, at fit, and stored in the model file. The result is orthogonal to
every polynomial up to `order`.

## Conventions

- The polynomial is in the axis values (wavelength or wavenumber), not in point indices, unless
  no axis is given.
- The signs of $Q$'s columns are arbitrary; $QQ^{\top}$, and so the result, is not.

## Checked by

`test_preprocessing.py`: for orders 0 to 3, the result is orthogonal to the basis, and adding any
polynomial of that order to the spectra leaves the result unchanged. Golden files cover detrending
in both runtimes.

## References

- Barnes RJ, Dhanoa MS, Lister SJ (1989) Standard normal variate transformation and de-trending
  of near-infrared diffuse reflectance spectra. *Applied Spectroscopy* 43:772–777.
  <https://doi.org/10.1366/0003702894202201>
- Golub GH, Van Loan CF (2013) *Matrix Computations*, 4th ed. Johns Hopkins University Press.
  (QR factorisation)
