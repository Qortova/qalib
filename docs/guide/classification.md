# Classes, several responses, and models without a response

## Classification with PLS-DA

`PLSDA` assigns each spectrum to one of the classes it was trained on. Here, some samples have an additive that absorbs at 1620 nm:

```python
from sklearn.model_selection import cross_val_score

from herschel.models import PLSDA
from herschel.validation import Interleaved

labels = np.array(["pure", "blended"])[rng.integers(0, 2, len(X))]
X_mix = X + 0.02 * np.outer(labels == "blended", band(1620, 15))

classifier = hs.SpectralPipeline(
    steps=[("sg", SavitzkyGolay(window=15, polyorder=2, deriv=1)), ("snv", SNV())],
    model=PLSDA(n_components=4),
    axis=hs.Axis(wavelengths, unit="nm"),
)
accuracy = cross_val_score(classifier, X_mix[:100], labels[:100], cv=Interleaved(10))
print(f"cross-validated accuracy {accuracy.mean():.2f}")

classifier.fit(X_mix[:100], labels[:100])
print(classifier.predict(X_mix[100:104]), "true:", labels[100:104])
```

```text
cross-validated accuracy 1.00
['blended' 'pure' 'blended' 'blended'] true: ['blended' 'pure' 'blended' 'blended']
```

`cross_validate_components` is for regression only. For a classifier, compare numbers of components with scikit-learn, as above.

PLS-DA always answers with one of its classes, even for a product it has never seen. Use `diagnose` as well: a high Q or T² means the spectrum resembles none of the training samples. See the [theory page](../theory/pls-da.md) for the decision rule and its limits.

## Several responses

Give `y` one column per response, and one model predicts them all:

```python
Y = np.column_stack([protein, moisture])
both = hs.SpectralPipeline(
    steps=[("snv", SNV())], model=PLS(n_components=4), axis=hs.Axis(wavelengths, unit="nm")
).fit(X[:100], Y[:100])
print("RMSEP:", hs.metrics.rmsep(Y[100:], both.predict(X[100:])).round(3))
```

```text
RMSEP: [0.064 0.036]
```

If the responses have very different scales, use `PLS(..., scale_y=True)`. Otherwise the one with the largest variance dominates. Separate models are often as good or better; compare them.

## Monitoring with PCA

A PCA model needs no reference values. It learns what normal spectra look like and flags those that differ:

```python
from herschel.models import PCA

monitor = hs.SpectralPipeline(
    steps=[("snv", SNV())], model=PCA(n_components=3), axis=hs.Axis(wavelengths, unit="nm")
).fit(X_cal)
print("scores:", monitor.transform(X_new).shape)
print("outlier:", monitor.diagnose(X_new).outlier)
```

```text
scores: (3, 3)
outlier: [False  True  True]
```
