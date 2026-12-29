# Running models in C#

`Herschel.Runtime` applies model files to spectra. It has no dependencies and targets .NET Standard 2.0 and .NET 10, so it also runs on .NET Framework (tested on 4.8). Models are built in Python; see [Saving and using a model](deploying.md).

## Install

The package is not on NuGet yet. Reference the project from a clone of the repository:

```
dotnet add reference path/to/herschel/dotnet/src/Herschel.Runtime/Herschel.Runtime.csproj
```

## A complete program

This program loads the `protein.herschel` file from the previous page. To stay short, it makes up a flat spectrum; in your program the spectrum comes from the instrument.

```csharp
using System;
using System.Linq;
using Herschel.Runtime;

try
{
    var model = HerschelModel.Load("protein.herschel");
    Console.WriteLine($"{model.Name}: {model.ModelType}, {model.NComponents} components, {model.NPoints} points");

    double[] axis = model.Axis.ToArray();                          // use your instrument's axis here
    double[][] spectra = { axis.Select(_ => 0.5).ToArray() };      // one row per spectrum

    ApplyResult result = model.Apply(spectra, axis);
    bool[] outlier = result.IsOutlier();
    for (int i = 0; i < spectra.Length; i++)
    {
        Console.WriteLine($"{model.Responses![0]} {result.Predictions![i][0]:F1}, outlier: {outlier[i]}");
    }
}
catch (ModelFileException e)
{
    Console.WriteLine($"Refused ({e.Code}): {e.Message}");
}
```

The flat spectrum looks like no calibration sample, so it is reported as an outlier. Always read the outlier flag with the prediction.

## Loading

`HerschelModel.Load` takes a path, a `Stream` or a `byte[]`, and verifies the SHA-256 digest every time. Load a model once and keep it. A loaded model does not change, so several threads can share it.

`model.Sha256` identifies the file. Log it with each result to record which model produced it.

## Applying

`Apply(spectra, axis)` takes `double[][]` or `double[,]`, one row per spectrum. The axis must match the model's within `model.MatchTolerance`; the runtime never resamples. `checkAxis: false` checks only the number of points.

| `ApplyResult` | |
|---|---|
| `Predictions` | per spectrum, one value per response; the class indicators for PLS-DA; null for PCA |
| `Classes` | the predicted class (PLS-DA only) |
| `T2`, `Q`, `Leverage`, `Scores` | the diagnostics per spectrum |
| `T2Reduced()`, `QReduced()` | T² and Q divided by their limits: above 1 is over the limit |
| `IsOutlier()` | true where T² or Q is over its limit |

The last three use the lowest stored confidence level and the model's default limits. To choose others:

```csharp
bool[] reject = result.IsOutlier(confidence: 0.99);
bool[] rejectCv = result.IsOutlier(confidence: 0.99, limits: "cross-validated");
```

An `ArgumentException` means that the model has no such limits. `model.LimitSets` lists what it has. [Diagnostics](diagnostics.md) explains what the statistics mean.

## Errors

A file or an input that can't be used raises `ModelFileException`. `Code` is an enum for your program, and `CodeText` is the name used in the specification and in Python, such as `AXIS_MISMATCH`. The [table of codes](deploying.md#when-something-is-wrong) says what to do about each. A missing file raises the usual `FileNotFoundException`.

## Same numbers as Python

Both runtimes are tested on the same model files and must agree to a relative tolerance of 1e-9. The tests are in the repository's `golden/` folder.
