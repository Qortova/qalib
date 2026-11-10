# Region selection

`herschel.preprocessing.RegionSelect(regions)` · model-file step `region`

## What it does

Region selection keeps the parts of the spectrum that carry information about the property and
drops the rest: water bands, detector edges, noisy ends.

## Definition

`regions` is a list of `(low, high)` pairs. With an axis, they are in axis units; without one,
in column indices. A point is kept if it lies in any region:

$$
\text{keep}_k \iff \exists\, (l, h):\ l - \tau \le a_k \le h + \tau,
\qquad \tau = 10^{-9} \max(|a_p - a_1|, 1)
$$

where $a$ is the axis and $\tau$ absorbs rounding in stored axis values. Overlapping regions are
merged, and the kept points stay in axis order. The fitted result is stored as zero-based,
half-open index ranges, which is what runtimes apply.

## Conventions

- **Bounds (C-15):** inclusive at both ends. A pair may be given in either order, so decreasing
  wavenumber axes need no special handling.
- **Order with derivatives:** apply Savitzky–Golay before region selection, so that points near
  a region's edges still have their neighbours when derivatives are taken.
- Selecting no points is an error.

## Checked by

`test_preprocessing.py`: inclusive bounds in nm, decreasing cm⁻¹ axes, merged overlaps, the
output axis, and the empty-selection error.

## References

- Næs T, Isaksson T, Fearn T, Davies T (2002) *A User-Friendly Guide to Multivariate
  Calibration and Classification*. NIR Publications.
