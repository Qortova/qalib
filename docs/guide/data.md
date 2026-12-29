# Preparing your data

## Shapes

- `X` has one spectrum per row: `(n_samples, n_points)`.
- `y` is `(n_samples,)` for one response, or `(n_samples, n_responses)` for several.

Values are used as `float64`. Missing values (`NaN`) and infinities are an error, so remove or fill them first.

Herschel uses the spectra as you give them. It does not convert reflectance to absorbance: if you want absorbance, compute `-np.log10(reflectance)` yourself, and do the same wherever the model is used.

## The axis

An `Axis` holds the position of every point and its unit: `"nm"`, `"um"`, `"cm-1"` or `"index"`. Values must be strictly increasing or strictly decreasing.

```python
print(hs.Axis(wavelengths, unit="nm"))
print(hs.Axis(1e7 / wavelengths, unit="cm-1"))
```

```text
Axis(1100..1696, n=150, unit='nm')
Axis(9090.91..5896.23, n=150, unit='cm-1')
```

The axis lets you select regions in real units, and it is stored in the model file. When the model is used, the runtime checks that new spectra are on the same axis and refuses them if not. Without an axis, a pipeline works in column numbers.

## Replicate scans

If you scanned each sample several times, the scans of one sample must stay together in cross-validation. Otherwise the model is tested on samples it has already seen, and the error looks better than it is. Pass a `groups` array with one label per spectrum:

```python
from herschel.validation import ContiguousBlocks

sample_id = np.repeat(np.arange(5), 2)  # 5 samples, 2 scans each
for train, test in ContiguousBlocks(5).split(np.zeros((10, 1)), groups=sample_id):
    print("left out:", test)
```

```text
left out: [0 1]
left out: [2 3]
left out: [4 5]
left out: [6 7]
left out: [8 9]
```

`cross_validate_components` and `SpectralPipeline.fit` take `groups` too.

## Keep a test set

Set some samples aside before you compare anything, and use them once, at the end. Choosing preprocessing and components on the test set makes its error too optimistic. If possible, take the test set from another period, batch or instrument run, because that is what the model will meet in use.
