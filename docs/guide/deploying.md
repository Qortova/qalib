# Saving and using a model

## Saving

`save_model` writes one file with everything needed to use the model: the axis, the preprocessing, the model and its limits.

```python
digest = hs.save_model(pipe, "protein.herschel", metadata={
    "name": "Protein in powder",
    "description": "Simulated data, user guide",
    "responses": [{"name": "protein", "unit": "%"}],
})
print(len(digest), "hexadecimal digits")
```

```text
64 hexadecimal digits
```

The returned SHA-256 digest identifies the file. Record it with your validation results, so that you can later prove which model was in use. The file also has a random ID and a timestamp, so saving the same pipeline twice gives two digests.

The metadata is free-form, and anyone who has the file can read it.

A model file can't be turned back into a pipeline. Keep your script and data if you will want to refit.

## Using it in Python

`herschel.runtime` imports only NumPy, which keeps start-up light on an instrument PC.

```python
import herschel.runtime as runtime

model = runtime.load("protein.herschel")
print(model.type, model.n_components, model.responses, model.metadata["name"])

result = model.apply(X_new, axis=wavelengths)
print("predictions:", result.predictions[:, 0].round(1))
print("outlier:    ", result.outlier())
```

```text
pls 2 ['protein'] Protein in powder
predictions: [12.  24.8 11.1]
outlier:     [False  True  True]
```

`predictions` always has one column per response. For PLS-DA, `result.classes` has the labels. The other methods take a confidence level and a limit set:

```python
print(result.outlier(confidence=0.99, limits="cross-validated"))
```

```text
[False  True  True]
```

## When something is wrong

The runtime refuses what it can't use safely, with an error whose `code` says why:

```python
for spectra, axis in [(X_new, wavelengths + 1), (X_new[:, :-1], wavelengths[:-1])]:
    try:
        model.apply(spectra, axis=axis)
    except runtime.ModelFileError as error:
        print(error.code)
```

```text
AXIS_MISMATCH
SHAPE_MISMATCH
```

| Code | What to do |
|---|---|
| `HASH_MISMATCH` | the file was changed or damaged: copy it again. Text-mode transfer and line-ending conversion cause this |
| `MALFORMED` | it is not a model file, or whatever wrote it has a bug |
| `UNSUPPORTED_VERSION`, `UNKNOWN_TYPE`, `UNKNOWN_MEMBER` | the file needs a newer runtime |
| `SHAPE_MISMATCH`, `AXIS_MISMATCH` | the spectra are not on the model's axis |
| `NON_FINITE_INPUT` | a spectrum contains `NaN` or infinity |
| `DEGENERATE_SPECTRUM` | MSC can't correct the spectrum; treat it as a failed measurement |

### Axis mismatches

The runtime never resamples. If your instrument's axis differs, resample the spectra to `model.axis` yourself, and validate the result as part of the method.

If the axis varies slightly between scans, set `match_tolerance` (in axis units) in `save_model`. `check_axis=False` skips the comparison and checks only the number of points. Use it only if you know that the axis is right.

## What the digest does not do

The digest detects accidental changes. It does not prove who made the file: anyone who edits it can compute a new digest. If that matters, control who can write the file, or compare its digest with one you recorded elsewhere.

To run the same file from .NET, see [Running models in C#](csharp.md). To write a runtime in another language, see the [file specification](../model-format.md).
