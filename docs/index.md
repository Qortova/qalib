# Qalib

**Chemometrics you can check.**

Qalib is an open-source library for calibration models on spectra. You build models in Python and run them in Python or C#. It covers preprocessing, PCA, PLS, PCR and PLS-DA, with Hotelling's T² and Q residuals to tell you when a sample lies outside what a model has learned. A model is saved as an open, versioned file with a published spec, so any runtime can read it, including one you write. Every method has a theory page that cites the literature it comes from. The same model file gives the same predictions in both languages, within a small stated tolerance, and shared tests check that before every release.

```{toctree}
:maxdepth: 2
:caption: Using Qalib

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
