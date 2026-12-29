# Standard normal variate (SNV)

`herschel.preprocessing.SNV(ddof=1)` · model-file step `snv`

## What it does

SNV removes multiplicative scatter and baseline offsets spectrum by spectrum. It centres each
spectrum on its own mean and divides it by its own standard deviation. It needs no reference and
no calibration statistics. Barnes, Dhanoa and Lister introduced it for near-infrared diffuse
reflectance spectra, together with detrending ([detrending](detrending.md)).

## Definition

For a spectrum $x$ of $p$ points:

$$
s = \sqrt{\frac{1}{p - d} \sum_{k=1}^{p} (x_k - \bar x)^2},
\qquad
\mathrm{SNV}(x)_k = \frac{x_k - \bar x}{s}
$$

with $d$ = `ddof`. The mean and the sum of squares are computed in two passes.

## Conventions

- **Degrees of freedom (C-3):** `ddof = 1` by default; `ddof = 0` is available.
- **Constant spectra (C-4, D-014):** if $s \le 10^{-10} \max(|\bar x|, 1)$, then $s = 1$, so the
  spectrum becomes zeros, with a warning. In a model, such a spectrum (a dead or saturated
  detector, for example) then gets a large Q and is flagged instead of failing the batch. The
  threshold sits far above rounding error, so runtimes agree on which spectra are constant.

## Checked by

`test_preprocessing.py`: every spectrum has zero mean and unit standard deviation for both
`ddof` values, and the constant-spectrum rule. The golden files include a constant spectrum,
handled identically by the Python and C# runtimes.

## References

- Barnes RJ, Dhanoa MS, Lister SJ (1989) Standard normal variate transformation and de-trending
  of near-infrared diffuse reflectance spectra. *Applied Spectroscopy* 43:772–777.
  <https://doi.org/10.1366/0003702894202201>
- Rinnan Å, van den Berg F, Engelsen SB (2009) Review of the most common pre-processing
  techniques for near-infrared spectra. *TrAC Trends in Analytical Chemistry* 28:1201–1222.
  <https://doi.org/10.1016/j.trac.2009.07.007>
