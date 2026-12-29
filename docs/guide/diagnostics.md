# Is this sample like the calibration samples?

A model gives a number for any spectrum, even one it has no basis to judge. Two statistics tell you when not to trust it:

- **[Hotelling's T²](../theory/hotelling-t2.md)** measures how far the sample is from the centre of the calibration set, *within* what the model describes. A high T² means a familiar kind of sample with an unusual composition.
- **[Q residual](../theory/q-residuals.md)** measures the part of the spectrum the model *cannot* describe. A high Q means something new: a contaminant, another product or an instrument fault.

## Checking new spectra

Here are three samples: a normal one, one with far more protein than any calibration sample, and one with a contaminant that absorbs at 1600 nm.

```python
X_new = simulate(np.array([12.0, 26.0, 12.0]), np.array([12.0, 12.0, 12.0]), seed=3)
X_new[2] += 0.1 * band(1600, 12)

d = pipe.diagnose(X_new)
for i, name in enumerate(["normal", "extreme", "contaminated"]):
    print(f"{name:13s} predicted {pipe.predict(X_new)[i]:5.1f} %   T²/limit {d.t2_reduced[i]:6.2f}   "
          f"Q/limit {d.q_reduced[i]:7.2f}   outlier {d.outlier[i]}")
```

```text
normal        predicted  12.0 %   T²/limit   0.01   Q/limit    0.40   outlier False
extreme       predicted  24.8 %   T²/limit   4.83   Q/limit    3.06   outlier True
contaminated  predicted  11.1 %   T²/limit   0.06   Q/limit  146.03   outlier True
```

`t2_reduced` and `q_reduced` are the statistics divided by their limits, so anything above 1 is over the limit. `outlier` is true when either is. These use the lowest stored confidence level, 95 % by default. All the limits are in `d.t2_limit` and `d.q_limit`:

```python
print({level: round(limit, 2) for level, limit in d.t2_limit.items()})
```

```text
{0.95: 6.3, 0.99: 9.85}
```

## What to do with a flag

At the 95 % level, about 5 in 100 perfectly normal spectra exceed each limit, so up to 10 in 100 are flagged by one or the other. One flag is a reason to look; a run of them means that something has changed. In a control system, a common choice is to warn at 95 % and reject at 99 %.

An outlier does not mean that the prediction is wrong. It means that the calibration set gives no evidence that it is right.

## Two kinds of limits

The default limits come from theory and assume, among other things, that new spectra vary as the calibration spectra did. With few samples or many components, the fitted residuals are too small, and the limits flag too many good spectra. Cross-validated limits come instead from how left-out calibration spectra behaved:

```python
pipe.set_params(limits_cv=ContiguousBlocks(10)).fit(X_cal, y_cal)
for limits in ("theoretical", "cross-validated"):
    d = pipe.diagnose(X_test, limits=limits)
    print(f"{limits:16s} flagged {d.outlier.sum()} of {len(X_test)}")
```

```text
theoretical      flagged 5 of 50
cross-validated  flagged 7 of 50
```

Here the two are close, because there are many samples and few components. On real data they can differ a lot: in the [tutorial](../tutorials/tecator-fat.md), the theoretical limits flag 10 of 43 test spectra and the cross-validated ones 5.

A 95 % limit needs at least 19 calibration samples and a 99 % limit at least 99. With fewer, Herschel warns and uses the largest value. See [cross-validated limits](../theory/cross-validated-limits.md).

## The Jackson–Mudholkar warning

Fitting may warn that Jackson–Mudholkar's Q limit is undefined and that Box's approximation is used instead. It happens when a few directions in the residuals are much larger than the rest. Two common causes are a small, real variation that the model leaves out, and a derivative or smoothing step, which makes the noise at neighbouring points alike. Predictions, T² and the Q values are not affected; only the Q limit is computed differently, and `pipe.q_method_` records which method each limit used. The [Q residuals page](../theory/q-residuals.md) gives the formulas. To choose Box's method yourself, without the warning, create the pipeline with `q_method="box-eigenvalues"`.

## Checking the calibration set

Before you trust a model, look for odd calibration samples. A mislabelled or badly measured one can distort it.

```python
d_cal = pipe.diagnose_calibration()
worst = np.argsort(d_cal.q_reduced)[::-1][:3]
print("highest Q/limit:", d_cal.q_reduced[worst].round(2))
```

```text
highest Q/limit: [1.47 1.22 1.19]
```

Find out why a sample is unusual before removing it. If it is a real product variation, the model needs it.

## Which wavelengths matter

[VIP](../theory/vip.md) scores show how much each variable contributes to a PLS model. The average of the squared scores is 1, so values above 1 are more important than average.

```python
vip = pipe.model_.vip()
print("most important:", pipe.model_axis_.values[np.argmax(vip)], "nm")
```

```text
most important: 1480.0 nm
```
