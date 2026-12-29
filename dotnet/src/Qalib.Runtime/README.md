# Qalib.Runtime

Applies Qalib model files (`.qalib`) to spectra: predictions or classes, Hotelling's T² and Q residuals, with the limits stored in the model. It has no dependencies and targets .NET Standard 2.0 and .NET 10.

Models are built in Python with the `qalib-chemometrics` package from PyPI. The file holds everything the runtime needs, preprocessing included.

```csharp
using Qalib.Runtime;

var model = QalibModel.Load("protein.qalib");      // verifies the file's SHA-256 digest
var result = model.Apply(spectra, wavelengths);          // double[][] spectra, double[] wavelengths

double protein = result.Predictions![0][0];              // first spectrum, first response
bool outlier = result.IsOutlier()[0];                    // T² or Q above its limit
```

A file or an input that can't be used raises `ModelFileException`, whose `Code` says why: for example `HashMismatch` or `AxisMismatch`.

The API may still change before version 1.0.

Copyright 2026 Qortova. Licensed under Apache-2.0.
