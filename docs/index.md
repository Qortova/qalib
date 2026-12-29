# Herschel

**Chemometrics you can check.**

Herschel is an open-source library for calibration models on spectra. You build models in Python and run them in Python or C#. It covers preprocessing, PCA, PLS, PCR and PLS-DA, with Hotelling's T² and Q residuals to tell you when a sample lies outside what a model has learned. A model is saved as an open, versioned file with a published spec, so any runtime can read it, including one you write. Every method has a theory page that cites the literature it comes from.

```{toctree}
:maxdepth: 2
:caption: Using Herschel

guide/index
tutorials/index
api
```

```{toctree}
:maxdepth: 2
:caption: Theory

theory/index
```

```{toctree}
:maxdepth: 1
:caption: Reference

model-format
spec
decisions
```
