# Qalib

**Chemometrics you can check.**

Qalib is an open-source library for calibration models on spectra. You build models in Python and run them in Python or C#. It covers preprocessing, PCA, PLS, PCR and PLS-DA, with Hotelling's T² and Q residuals to tell you when a sample lies outside what a model has learned. A model is saved as an open, versioned file with a published spec, so any runtime can read it, including one you write. Every method has a theory page that cites the literature it comes from. The same model file gives the same predictions in both languages, within a small stated tolerance, and shared tests check that before every release.

**Status:** version 0.1.0, the first release. The methods, the model file and both runtimes work and are tested. The API may still change before 1.0. See the [changelog](CHANGELOG.md).

## Install

Python 3.11 or later:

```
pip install qalib-chemometrics
```

On PyPI the package is `qalib-chemometrics`; in Python you import `qalib`. The PyPI project called just `qalib` is not ours.

To run models in C#:

```
dotnet add package Qalib.Runtime
```

## Example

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

The same file in C#:

```csharp
var model = QalibModel.Load("protein.qalib");
var result = model.Apply(spectra, wavelengths);   // double[][] spectra, double[] wavelengths
double protein = result.Predictions![0][0];
bool outlier = result.IsOutlier()[0];
```

## What is in it

| | |
|---|---|
| Preprocessing | mean-centring, autoscaling, SNV, MSC, Savitzky–Golay smoothing and derivatives, detrending, region selection |
| Models | PCA, PLS (NIPALS and SIMPLS, one or several responses), PCR, PLS-DA |
| Diagnostics | Hotelling's T², Q residuals, theoretical and cross-validated limits, leverage, VIP |
| Validation | leave-one-out, contiguous blocks, interleaved and random subsets, replicates kept together, five rules for choosing components |
| Runtimes | Python (NumPy only) and C# (.NET Standard 2.0 and .NET 10, no dependencies) |

Pipelines, models and preprocessing steps are scikit-learn estimators.

## On the way

Planned for the next version:

- **Calibration transfer:** use a model on an instrument it was not built on.
- **SIMCA:** class models that can answer "none of these".
- **Local regression:** a model fitted around each new sample, for large and varied sets.
- **A Java runtime** for the same model files.
- **Missing values** in spectra. In this version they are an error.
- **Signed model files**, which show who made a model as well as that it is intact.

## Documentation

- [User guide](docs/guide/index.md), including [running models in C#](docs/guide/csharp.md)
- [Tutorial: fat in meat](docs/tutorials/tecator-fat.md), on public data
- [Theory](docs/theory/index.md): one page per method, with its references
- [Model-file specification](docs/model-format.md)
- [Design decisions](docs/decisions.md): every convention that changes a number, and why

## How it is checked

- **Shared test files.** Both runtimes must reproduce the same model files, inputs and expected outputs in [`golden/`](golden), and refuse the same invalid files with the same error codes.
- **Comparisons.** [Parity reports](parity/reports/README.md) compare results on public datasets with scikit-learn, the R packages `pls` and `mdatools`, and published figures. Where a convention differs, the report says so.
- **Documentation.** A test runs every Python example in this README and in the user guide, and compares what it prints.

To run the tests:

```
pip install -e "./python[dev]" && pytest python
dotnet test dotnet/Qalib.sln
```

## Contributing

Bug reports and questions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Licence

Qalib was created by Khaled Hawas. To cite it, see [CITATION.cff](CITATION.cff).

Copyright 2026 Qortova. Licensed under [Apache-2.0](LICENSE).

### Why "Qalib"

*Qālib* (قالب, say KAH-lib) is Arabic for a mould, the kind that gives molten metal its shape. According to Merriam-Webster, it is also where "calibre" comes from, the word behind "calibrate". A calibration works in a similar way: it takes its shape from samples you know, then you use it on samples you don't.
