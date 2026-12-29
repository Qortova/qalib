# Getting started

## Install

Qalib needs Python 3.11 or later. Install it from PyPI:

```
pip install qalib-chemometrics
```

On PyPI the package is `qalib-chemometrics`; in Python you import `qalib`. The PyPI project called just `qalib` is not ours.

NumPy, SciPy and scikit-learn are installed with it.

## Some spectra to work with

This function simulates near-infrared spectra of a powder. Protein, moisture and starch each have an absorption band. Grain size changes how light scatters, which stretches and shifts every spectrum by a different amount.

```python
import numpy as np
import qalib as ql

wavelengths = np.arange(1100.0, 1700.0, 4.0)  # nm


def band(centre, width):
    return np.exp(-0.5 * ((wavelengths - centre) / width) ** 2)


def simulate(protein, moisture, seed):
    rng = np.random.default_rng(seed)
    n = len(protein)
    starch = 100 - protein - moisture
    X = (0.02 * np.outer(protein, band(1510, 30))
         + 0.04 * np.outer(moisture, band(1450, 35))
         + 0.01 * np.outer(starch, band(1200, 50)))
    X = rng.normal(1.0, 0.1, (n, 1)) * X + rng.normal(0.3, 0.05, (n, 1))
    return X + rng.normal(0, 0.003, X.shape)


rng = np.random.default_rng(1)
protein, moisture = rng.uniform(8, 16, 150), rng.uniform(10, 15, 150)
X = simulate(protein, moisture, seed=2)
X_cal, y_cal = X[:100], protein[:100]
X_test, y_test = X[100:], protein[100:]
print(X_cal.shape, X_test.shape)
```

```text
(100, 150) (50, 150)
```

## A first model

A `SpectralPipeline` holds the preprocessing steps, the model and the wavelength axis. You fit it and use it as one object.

```python
from qalib.models import PLS
from qalib.preprocessing import SNV

pipe = ql.SpectralPipeline(
    steps=[("snv", SNV())],
    model=PLS(n_components=4),
    axis=ql.Axis(wavelengths, unit="nm"),
)
pipe.fit(X_cal, y_cal)
y_pred = pipe.predict(X_test)

print(f"RMSEP {ql.metrics.rmsep(y_test, y_pred):.3f} %")
print(f"bias  {ql.metrics.bias(y_test, y_pred):+.3f} %")
```

```text
RMSEP 0.065 %
bias  -0.010 %
```

RMSEP is the typical prediction error on samples the model has not seen, in the units of the response: here, percent protein.

The next pages cover each choice made here: [the data](data.md), [the preprocessing](preprocessing.md) and [the number of components](components.md).
