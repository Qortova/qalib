# Changelog

Versions follow [semantic versioning](https://semver.org). While the version is 0.x, a minor release may change the API. The model-file format has its own version.

## 0.1.0 (not yet released)

The first version.

- **Preprocessing:** mean-centring, autoscaling, SNV, MSC, Savitzky–Golay smoothing and derivatives, detrending, region selection.
- **Models:** PCA, PLS (NIPALS and SIMPLS, one or several responses), PCR, PLS-DA.
- **Diagnostics:** Hotelling's T² and Q residuals with theoretical and cross-validated limits, leverage, VIP.
- **Validation:** four cross-validation splitters that keep replicates together, and five rules for choosing the number of components.
- **Model file:** format 1.0, with a public specification.
- **Runtimes:** Python (NumPy only) and C# (.NET Standard 2.0 and .NET 10, no dependencies).
