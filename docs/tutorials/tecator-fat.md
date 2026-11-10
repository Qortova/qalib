# Tutorial: fat in meat from NIR spectra

This tutorial builds a calibration for the fat content of meat from the Tecator dataset. It
chooses the preprocessing and the number of components by cross-validation, checks new spectra
with T² and Q, and saves a model file that the Python and C# runtimes can apply.

## The data

The Tecator dataset has 240 meat samples, each with a 100-point absorbance spectrum from 850 to
1050 nm, recorded on a Tecator Infratec Food and Feed Analyzer, and its moisture, fat and protein
content. It is in the public domain and may be redistributed with its permission note; see its
[StatLib page](https://lib.stat.cmu.edu/datasets/tecator). Download it:

```
curl -o .cache/datasets/tecator/tecator.txt https://lib.stat.cmu.edu/datasets/tecator
```

The documentation divides the samples into sets. C and M (samples 1–172) are for calibration,
and T (173–215) is for testing once the model is chosen.

## The script

```{literalinclude} tecator_fat.py
:language: python
:lines: 21-
```

Run it with `python docs/tutorials/tecator_fat.py .cache/datasets/tecator/tecator.txt`. It prints:

```text
SNV                        components  4  RMSECV 2.241 %
SG 2nd derivative + SNV    components  8  RMSECV 0.899 %
Chosen: SG 2nd derivative + SNV, 8 components
RMSEP on T: 0.968 %   bias -0.125 %
theoretical      95 % limits: T²   16.74  Q 0.0516  flagged 10 of 43
cross-validated  95 % limits: T²   28.33  Q 0.0915  flagged 5 of 43
Saved .cache/tecator_fat.herschel (SHA-256 2e416a0f4720...); runtime and pipeline agree: True
```

## What happened

1. **Preprocessing by cross-validation.** The Savitzky–Golay second derivative (15 points,
   second-order polynomial) followed by SNV beats SNV alone by a wide margin. Both chains were
   compared on the calibration set only, with 10 contiguous cross-validation blocks. The whole
   pipeline, preprocessing included, was refitted in each fold.
2. **Number of components.** The one-sigma rule picks the fewest components whose
   cross-validated error is within one standard error of the minimum: 8.
3. **Test.** On set T, untouched until now, the RMSEP is 0.97 % fat.
4. **Diagnostics.** At 95 %, the theoretical T² and Q limits flag 10 of the 43 test spectra.
   The cross-validated limits, taken from how left-out calibration spectra actually behave,
   flag 5. See [cross-validated limits](../theory/cross-validated-limits.md) for why they can
   differ this much.
5. **The model file.** `save_model` writes everything the runtimes need: the preprocessing
   operators, the model and both limit sets, with a SHA-256 digest. The NumPy-only runtime
   reproduces the pipeline's predictions.

## Applying the model in C#

```csharp
using Herschel.Runtime;

var model = HerschelModel.Load("tecator_fat.herschel");   // verifies the digest
var result = model.Apply(spectra, wavelengths);            // double[][] spectra, double[] axis

double fat = result.Predictions![0][0];
bool unusual = result.IsOutlier()[0];                       // theoretical limits, 95 %
bool unusualCv = result.IsOutlier(limits: "cross-validated")[0];
```

The runtime refuses a model file whose digest does not match, and spectra whose axis differs from
the model's.

## Attribution

The data are from Tecator (Tecator Infratec Food and Feed Analyzer), via StatLib. Borggaard C,
Thodberg HH (1992) Optimal minimal neural interpretation of spectra. *Analytical Chemistry*
64:545–551.
