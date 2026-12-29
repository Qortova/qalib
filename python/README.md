# Qalib

Chemometrics for spectroscopy: preprocessing, PCA, PLS, PCR and PLS-DA, with Hotelling's T² and Q residuals to tell you when a sample lies outside what a model has learned. Models are saved as an open, versioned file that runs in Python and C#.

Pipelines, models and preprocessing steps are scikit-learn estimators. `qalib.runtime`, which applies saved models, imports only NumPy.

```
pip install qalib-chemometrics
```

The package is `qalib-chemometrics`; in Python you import `qalib`.

```python
import numpy as np
import qalib as ql
from qalib.models import PLS
from qalib.preprocessing import SNV

# Simulated spectra: protein, moisture and starch bands, with light scatter and noise.
rng = np.random.default_rng(0)
wavelengths = np.arange(1100.0, 1700.0, 4.0)
protein, moisture = rng.uniform(8, 16, 120), rng.uniform(10, 15, 120)
bands = [np.exp(-0.5 * ((wavelengths - c) / 30) ** 2) for c in (1510, 1450, 1200)]
X = 0.02 * np.outer(protein, bands[0]) + 0.04 * np.outer(moisture, bands[1])
X += 0.01 * np.outer(100 - protein - moisture, bands[2])
X = rng.normal(1, 0.1, (120, 1)) * X + rng.normal(0, 0.002, X.shape)

# Fit on 80 samples, predict 40 new ones.
pipe = ql.SpectralPipeline(
    steps=[("snv", SNV())],
    model=PLS(n_components=3),
    axis=ql.Axis(wavelengths, unit="nm"),
).fit(X[:80], protein[:80])
print(f"RMSEP {ql.metrics.rmsep(protein[80:], pipe.predict(X[80:])):.2f} % protein")

# Save the model, then apply the file with the runtime.
ql.save_model(pipe, "protein.qalib")
result = ql.runtime.load("protein.qalib").apply(X[80:], axis=wavelengths)
print("First prediction:", result.predictions[0].round(1), "outlier:", result.outlier()[0])
```

```text
RMSEP 0.07 % protein
First prediction: [14.1] outlier: False
```

Needs Python 3.11 or later. The API may still change before version 1.0.

Copyright 2026 Qortova. Licensed under Apache-2.0.
