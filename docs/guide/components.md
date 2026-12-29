# Choosing the number of components

Too few components miss real information; too many fit noise. Cross-validation shows where the error stops improving.

```python
from herschel.validation import cross_validate_components, select_n_components

cv = cross_validate_components(pipe, X_cal, y_cal, cv=ContiguousBlocks(10), max_components=8)
for a, error in zip(cv.n_components, cv.rmsecv[:, 0]):
    print(f"{a} components: RMSECV {error:.3f} %")
```

```text
1 components: RMSECV 0.791 %
2 components: RMSECV 0.068 %
3 components: RMSECV 0.070 %
4 components: RMSECV 0.067 %
5 components: RMSECV 0.067 %
6 components: RMSECV 0.069 %
7 components: RMSECV 0.073 %
8 components: RMSECV 0.076 %
```

`rmsecv` has one row per number of components and one column per response. The result also holds `bias`, `r2` and the cross-validated `predictions`.

## Choosing a rule

```python
for rule in ("onesigma", "min", "first-local-min", "haaland-thomas", "randomization"):
    print(f"{rule:16s} {select_n_components(cv, rule=rule)}")
```

```text
onesigma         2
min              4
first-local-min  2
haaland-thomas   2
randomization    2
```

`"onesigma"`, the default, takes the fewest components whose error is within one standard error of the lowest. It is less likely to add components for a tiny gain than `"min"` is. The [validation page](../theory/validation.md) explains each rule.

A rule is a starting point. Look at the curve, and prefer the smaller model when two are close. Fitting never chooses the number for you:

```python
pipe.set_params(model__n_components=select_n_components(cv))
pipe.fit(X_cal, y_cal)
print(f"RMSEP {hs.metrics.rmsep(y_test, pipe.predict(X_test)):.3f} %")
```

```text
RMSEP 0.080 %
```

## Which split to use

| Splitter | Use it when |
|---|---|
| `ContiguousBlocks(k)` | samples are in time or batch order; neighbours are left out together |
| `Interleaved(k)` | the order carries no information, or samples are sorted by `y` |
| `RandomSubsets(k, n_repeats, seed)` | you want to see how much the result depends on the split |
| `LeaveOneOut()` | there are few samples; it is slow and often optimistic on larger sets |

They also work as the `cv` argument of scikit-learn functions.

## Reading the errors

`herschel.metrics` has one function per figure:

| Function | Meaning |
|---|---|
| `rmsec`, `rmsecv`, `rmsep` | root mean squared error on calibration, cross-validated and test predictions |
| `bias` | mean of prediction minus reference |
| `sep` | standard deviation of the errors after removing the bias |
| `sec` | calibration error corrected for the number of components |
| `r2` | share of the variance explained |

If RMSEC is much lower than RMSECV, the model is probably overfitted.
