# Multiplicative scatter correction (MSC)

`herschel.preprocessing.MSC(reference="mean")` · model-file step `msc`

## What it does

MSC models each spectrum as an offset and a multiple of a reference spectrum (by default the mean
calibration spectrum), and removes both. What remains is the chemical difference from the
reference, freed of additive and multiplicative scatter effects.

## Definition

With reference $r$, its mean $\bar r$ and $r^c = r - \bar r$, fit $x \approx a + b\,r$ by least
squares:

$$
b = \frac{\sum_k (x_k - \bar x)\, r^c_k}{\sum_k (r^c_k)^2},
\qquad
a = \bar x - b\,\bar r,
\qquad
\mathrm{MSC}(x) = \frac{x - a}{b}
$$

The reference is fitted once, on the calibration spectra after any preceding steps, and stored
in the model file.

## Conventions

- **Reference:** the mean calibration spectrum, or a spectrum the user supplies. A constant
  reference is an error.
- **Constant spectra (C-4, D-014):** if $\sqrt{\sum_k (x_k - \bar x)^2 / p} \le 10^{-10}
  \max(|\bar x|, 1)$, then $a = \bar x$ and $b = 1$, so the spectrum becomes zeros, with a warning.
- **Slope exactly zero:** a spectrum that is not constant but is uncorrelated with the reference
  has $b = 0$. Fitting raises an error, and runtimes report `DEGENERATE_SPECTRUM`.

## Checked by

`test_preprocessing.py`: MSC recovers the reference exactly from spectra built as
$a + b\,r$. In the parity reports, MSC agrees with R `pls::msc` to $3 \times 10^{-14}$, for calibration
and test spectra, on gasoline and Tecator. Golden files cover MSC and the degenerate case.

## References

- Geladi P, MacDougall D, Martens H (1985) Linearization and scatter-correction for
  near-infrared reflectance spectra of meat. *Applied Spectroscopy* 39:491–500.
  <https://doi.org/10.1366/0003702854248656>
- Martens H, Næs T (1989) *Multivariate Calibration*. Wiley.
- Rinnan Å, van den Berg F, Engelsen SB (2009) Review of the most common pre-processing
  techniques for near-infrared spectra. *TrAC Trends in Analytical Chemistry* 28:1201–1222.
  <https://doi.org/10.1016/j.trac.2009.07.007>
