# Savitzky–Golay smoothing and derivatives

`herschel.preprocessing.SavitzkyGolay(window=11, polyorder=2, deriv=0, delta=1.0, edges="interp")`
· model-file step `savgol`

## What it does

Each point is replaced by the value, or a derivative, of a polynomial fitted by least squares
to the `window` points around it. Smoothing reduces noise. First and second derivatives remove
baseline offsets and slopes, and separate overlapping bands.

## Definition

Let $w = 2h + 1$ be the window, $k$ the polynomial degree and $d$ the derivative order. With
the window's positions $u = -h, \dots, h$ and the Vandermonde matrix $J_{um} = u^m$
($m = 0..k$), the polynomial coefficients of a window $y$ are $J^{+} y$, with $J^{+}$ the
pseudo-inverse. The $d$-th derivative at the centre gives the interior kernel:

$$
\kappa = \frac{d!}{\delta^{d}}\, e_d^{\top} J^{+},
\qquad
\mathrm{out}_i = \sum_{m=0}^{w-1} \kappa_m\, x_{i-h+m}, \quad h \le i < p - h
$$

where $e_d$ selects coefficient $d$ and $\delta$ is the point spacing (`delta`). Herschel computes the
kernel with the positions scaled to $[-1, 1]$, which gives the same kernel and keeps it accurate for
wide windows and high orders.

**Edges.** The first and last $h$ points have no full window centred on them:

- `"interp"` (default): fit the polynomial to the first (or last) $w$ points and evaluate its
  $d$-th derivative at each edge position. This is the least-squares extension of the method
  (Gorry 1990), and reproduces any polynomial of degree $\le k$ exactly.
- `"mirror"`: reflect the spectrum about its end point ($x_{-j} = x_j$), then use the kernel.
- `"nearest"`: repeat the end value, then use the kernel.
- `"truncate"`: drop the $h$ points at each end; the spectrum gets shorter.

Every edge mode is a linear map of the first (or last) $w$ points. So the model file stores the
kernel and two $h \times w$ edge operators, and every runtime applies all modes with the same
arithmetic.

## Conventions

- **Edges (C-1):** `"interp"` by default.
- **Derivative units (C-2):** per point by default (`delta = 1`). `delta = "axis"` gives
  derivatives per axis unit, using the mean axis spacing. Savitzky–Golay assumes even spacing,
  so an uneven axis (more than 0.1 % variation in spacing) is an error.

## Checked by

`test_preprocessing.py`:

- Herschel agrees with SciPy's `savgol_filter`, run as a black box, to $10^{-9}$ for the
  `interp`, `mirror` and `nearest` modes, derivatives 0 to 3, several windows and spacings.
- Polynomials up to the fitted degree are reproduced exactly, edges included, up to window 201 and
  order 8.
- `truncate` equals the interior of `interp`, and derivatives per axis unit are correctly scaled.

The golden files cover every edge mode in both runtimes.

## References

- Savitzky A, Golay MJE (1964) Smoothing and differentiation of data by simplified least squares
  procedures. *Analytical Chemistry* 36:1627–1639.
  <https://doi.org/10.1021/ac60214a047>
- Steinier J, Termonia Y, Deltour J (1972) Smoothing and differentiation of data by
  simplified least square procedure. *Analytical Chemistry* 44:1906–1909.
  <https://doi.org/10.1021/ac60319a045>
- Gorry PA (1990) General least-squares smoothing and differentiation by the convolution
  (Savitzky–Golay) method. *Analytical Chemistry* 62:570–573.
  <https://doi.org/10.1021/ac00205a007>
