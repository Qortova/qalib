# Preprocessing

Preprocessing removes variation that has nothing to do with what you want to predict.

| Step | What it does | Consider it when |
|---|---|---|
| [`SNV`](../theory/snv.md) | centres and scales each spectrum on its own | scatter or path length varies |
| [`MSC`](../theory/msc.md) | fits each spectrum to a reference and removes offset and slope | as SNV, with a representative reference |
| [`SavitzkyGolay`](../theory/savitzky-golay.md) | smooths, or takes a derivative | there is noise, a drifting baseline or overlapping bands |
| [`Detrend`](../theory/detrending.md) | removes a polynomial baseline from each spectrum | the baseline is curved |
| [`RegionSelect`](../theory/region-selection.md) | keeps parts of the axis | some regions are noisy or irrelevant |
| [`MeanCenter`, `Autoscale`](../theory/centring-scaling.md) | centre, or centre and scale, each variable | variables have different units; rarely for spectra |

The models centre `X` and `y` themselves, so you don't need `MeanCenter` before them.

## Chaining steps

Steps run in the order you list them. Each has a name of your choice, which you use to set its parameters later.

```python
from herschel.preprocessing import RegionSelect, SavitzkyGolay

pipe = hs.SpectralPipeline(
    steps=[
        ("sg", SavitzkyGolay(window=15, polyorder=2, deriv=1)),
        ("snv", SNV()),
        ("region", RegionSelect([(1300, 1650)])),
    ],
    model=PLS(n_components=3),
    axis=hs.Axis(wavelengths, unit="nm"),
).fit(X_cal, y_cal)

print(pipe.axis_)
print(pipe.model_axis_)
```

```text
Axis(1100..1696, n=150, unit='nm')
Axis(1300..1648, n=88, unit='nm')
```

Region bounds are in axis units and include both ends. `model_axis_` is the axis the model sees after the steps. `pipe.preprocess(X)` returns the preprocessed spectra, which is useful for plotting.

Order matters: here the derivative uses points outside the region, and SNV uses the whole spectrum. With `RegionSelect` first, both would see only the region.

## Savitzky–Golay settings

- `window` is the number of points, always odd. Wider means smoother, but it flattens narrow bands.
- `polyorder` is the degree of the fitted polynomial; 2 or 3 is usual.
- `deriv=1` removes a constant offset; `deriv=2` also removes a straight slope. Derivatives amplify noise, so they need a wider window than smoothing does.
- `delta="axis"` gives derivatives per axis unit instead of per point. The axis must then be evenly spaced.

## Comparing options

Compare candidates by cross-validation on the calibration set, as the [next page](components.md) shows. The whole pipeline is refitted in every fold, so steps that learn from the data, such as `MSC`, never see the samples left out.
