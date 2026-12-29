# Cross-validated limits

`SpectralPipeline(..., limits_cv=splitter)`, `pipe.diagnose(X, limits="cross-validated")`,
`herschel.diagnostics.cv_limit(...)` · model-file limit set `cross-validated`

## Why

The theoretical T² and Q limits assume Gaussian scores and residuals, and calibration residuals
that behave like those of new spectra. Real spectra break both assumptions. On five datasets in
Herschel's parity reports, the theoretical 95 % limits flag up to 22 % of left-out spectra
instead of 5 %. Operators learn to ignore a limit that cries wolf. Cross-validated limits take the
limit from the data instead.

## Definition

A splitter (for example `ContiguousBlocks(10)`) divides the calibration spectra into folds. For
each fold, the whole pipeline, preprocessing included, is fitted without it, and the fold's
spectra get T² and Q from that pipeline. This gives N cross-validated values of each statistic.
The limit at confidence $c$ is the $k$-th smallest of them:

$$
k = \left\lceil c\,(N + 1) \right\rceil
$$

This is the split-conformal rule. For exchangeable data, a new value exceeds the $k$-th smallest
of N with probability at most $1 - c$, whatever the distribution. Cross-validation makes it
approximate, because each value comes from a slightly different model. When $N < c/(1-c)$
(19 values for 95 %, 99 for 99 %), $k > N$; the largest value is then used, with a warning.

The cross-validated limits are stored in the model file as a second limit set; the theoretical
set stays the default.

## Conventions

- **Order statistic (C-18):** $\lceil c(N + 1) \rceil$; the plain empirical quantile is the
  alternative.
- The splitter is the user's choice. With replicate scans, pass `groups` so that replicates stay
  in one fold.

## Checked by

`test_modelfile.py`:

- The order statistic rule.
- Each cross-validated value equals a fold model's T² or Q.
- The second set round-trips through the model file and the runtime.
- On Gaussian data, coverage is at least nominal.

Golden files carry cross-validated sets for both runtimes. In the parity reports, on five
datasets, the cross-validated limits are exceeded by 0–8.7 % (Q) and 2–7.3 % (T²) of left-out
spectra, against 2–22 % and 0–17 % for the theoretical limits. Mango, with 7,413 spectra:

| Statistic | Cross-validated limits | Theoretical limits |
|---|---|---|
| Q | 3.6–5.3 % | 8.5–14.7 % |
| T² | 3.9–4.7 % | up to 17 % |

## References

- Vovk V, Gammerman A, Shafer G (2005) *Algorithmic Learning in a Random World*. Springer.
- Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L (2018) Distribution-free predictive
  inference for regression. *Journal of the American Statistical Association* 113:1094–1111.
  <https://doi.org/10.1080/01621459.2017.1307116>
