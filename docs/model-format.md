# Qalib model file, format 1.0

Status: format version 1.0, first released with Qalib 0.1.0. This document is normative: a runtime that follows it gives the same
results as the reference runtime, within the tolerances of decision T-1. The key words MUST,
MUST NOT, SHOULD and MAY are used as in RFC 2119.

A model file holds a fitted pipeline: the spectral axis, the preprocessing steps, a
latent-variable model and its confidence limits. It contains every number a runtime needs, so
applying it takes arithmetic only: no fitting, no statistical distributions and no
linear-algebra solvers.

## 1. Encoding

1. A model file is one JSON text (RFC 8259) in UTF-8, without a byte-order mark. Writers SHOULD
   emit ASCII only, escaping other characters as `\uXXXX`. The extension is `.qalib`.
2. **Arrays.** Every floating-point array is an object:

   ```json
   {"dtype": "f8", "shape": [700, 5], "data": "<base64>"}
   ```

   `data` is the standard base64 encoding (RFC 4648 §4, with padding) of the array's elements as
   little-endian IEEE 754 binary64, in row-major order. `shape` lists the dimensions; `[]` is a
   scalar. The decoded length MUST be 8 × the product of `shape`. `dtype` is `"f8"` in format 1.0.
3. Other numbers (settings, limits, tolerances) are JSON numbers. Integers are written without a
   fraction or exponent.
4. `NaN` and infinities MUST NOT occur, in arrays or numbers. Neither may a number whose magnitude
   is beyond the largest binary64 value, such as `1e999`.
5. Integers inside `axis`, `steps`, `model` and array shapes MUST NOT exceed 2³¹ − 1.
6. Values MUST NOT be nested more than 64 levels deep, counting the file's own object as level 0.

## 2. Integrity

1. The file MUST begin with the 11 bytes `{"sha256":"`, followed by 64 lowercase hexadecimal
   digits (bytes 11 to 74) and the byte `"` (byte 75).
2. The digits are the SHA-256 (FIPS 180-4) of the whole file in which bytes 11 to 74 are replaced
   by 64 ASCII `0` characters (0x30).
3. A runtime MUST verify the digest before parsing and MUST refuse the file if it differs
   (`HASH_MISMATCH`). There is no way to skip the check.
4. The hash covers every byte, including whitespace and line endings. Model files are binary for
   version control and transfer.
5. The digest gives integrity, not authorship. The file's identity is its digest; `model_id`
   (§3) is a label.

## 3. Top level

| Member | Type | Meaning |
|---|---|---|
| `sha256` | string | §2 |
| `format` | string | MUST be `"qalib-model"` |
| `format_version` | string | `"MAJOR.MINOR"`, here `"1.0"` |
| `model_id` | string | a UUID chosen by the writer |
| `created` | string | UTC time, `YYYY-MM-DDTHH:MM:SSZ` |
| `producer` | object | `name` and `version` of the writing software |
| `axis` | object | §4 |
| `steps` | array | preprocessing steps in order, §5 |
| `model` | object | §6 |
| `limits` | object | §7 |
| `metadata` | object | free-form description, §8 |
| `extensions` | object | reserved for writers' own data; runtimes ignore it |

## 4. Axis

| Member | Type | Meaning |
|---|---|---|
| `unit` | string | `"nm"`, `"um"`, `"cm-1"` or `"index"` |
| `values` | array `[p0]` | the axis of the input spectra, strictly monotonic |
| `match_tolerance` | number | largest allowed absolute difference, in `unit`, between an input axis and `values`; not negative |

## 5. Steps

Each step is an object with a `type`, the number of points it takes, `n_in`, and the number it
returns, `n_out`. `n_in` of the first step is `p0`. Each later step's `n_in` equals the previous
step's `n_out`. In the formulas, `x` is one spectrum (a row) of length `n_in`, `x̄` its mean and
`τ = 1e-10`, the tolerance for a constant spectrum. It is far above rounding error, so runtimes
that sum in a different order still agree on which spectra are constant.

| `type` | Members | Operation on each spectrum |
|---|---|---|
| `center` | `mean [n]` | `x − mean` |
| `autoscale` | `mean [n]`, `scale [n]` | `(x − mean) / scale` |
| `snv` | `ddof` (0 or 1) | `s = sqrt(Σ(x − x̄)² / (n − ddof))`; if `s ≤ τ·max(|x̄|, 1)` then `s = 1`; return `(x − x̄)/s` |
| `msc` | `reference [n]` | see below |
| `savgol` | `window`, `polyorder`, `deriv`, `delta`, `edges`, `kernel [w]`, `edge_left [h, w]`, `edge_right [h, w]` | see below |
| `detrend` | `order`, `basis [n, order+1]` | `x − basis · (basisᵀ · x)` |
| `region` | `ranges`: list of `[start, stop]` | the points `start ≤ i < stop` of each range, in order; ranges are zero-based, sorted and do not overlap |

For every step except `savgol` and `region`, `n_out = n_in`.

**MSC.** With `r` the reference, `r̄` its mean and `rc = r − r̄`:
`b = Σ(x − x̄)·rc / Σ rc²` and `a = x̄ − b·r̄`. If the spectrum is constant, that is
`sqrt(Σ(x − x̄)²/n) ≤ τ·max(|x̄|, 1)`, then instead `a = x̄` and `b = 1`, so it becomes zeros.
If `b = 0` for a spectrum that is not constant, the runtime fails with `DEGENERATE_SPECTRUM`.
The result is `(x − a)/b`.

**Savitzky–Golay.** `w = window` is odd, and `h` is the number of rows of `edge_left` and
`edge_right`: `(w − 1)/2`, or 0 when `edges` is `"truncate"`. With `c = (w − 1)/2`:

- interior points: `out[i] = Σₘ kernel[m] · x[i − c + m]`, for `c ≤ i < n − c`;
- if `h > 0`: `out[i] = Σₘ edge_left[i, m] · x[m]` for `i < h`, and
  `out[n − h + i] = Σₘ edge_right[i, m] · x[n − w + m]` for `i < h`.

`n_out` is `n` when `h > 0` and `n − 2c` when it is 0. `window`, `polyorder`, `deriv`, `delta`
and `edges` describe how the operators were made; runtimes need only the operators.

## 6. Model

| Member | Type | Meaning |
|---|---|---|
| `type` | string | `"pca"`, `"pls"`, `"pcr"` or `"plsda"` |
| `algorithm` | string | how it was fitted (`"svd"`, `"nipals"`, `"simpls"`); informative |
| `n_components` | integer | A |
| `n_calibration` | integer | n, the number of calibration samples |
| `x_mean` | array `[p]` | p is the last step's `n_out` (or `p0` without steps) |
| `rotations` | array `[p, A]` | R |
| `loadings` | array `[p, A]` | P |
| `score_variance` | array `[A]` | calibration variance of each score |
| `coefficients` | array `[p, m]` | B; not for `pca` |
| `intercept` | array `[m]` | b₀; not for `pca` |
| `responses` | array of strings | response names, m of them; not for `pca` or `plsda` |
| `classes` | array of strings | class labels, m of them; only for `plsda` |

For a preprocessed spectrum `x` (length p):

- scores `t = (x − x_mean) · R`;
- T² `= Σₐ tₐ² / score_varianceₐ`;
- residual `e = (x − x_mean) − t · Pᵀ`, and Q `= Σ e²`;
- leverage `= 1/n + T²/(n − 1)`;
- prediction `ŷ = x · B + b₀` (`pls`, `pcr`);
- for `plsda`, `ŷ` is computed the same way, and the class is `classes[k]` for the first `k` with
  the largest `ŷ[k]`.

## 7. Limits

```text
{"sets": [
   {"name": "theoretical",
    "t2": [{"confidence": 0.95, "method": "f-new-observation", "value": 12.3}, ...],
    "q":  [{"confidence": 0.95, "method": "jackson-mudholkar", "value": 0.0042}, ...],
    "notes": ""},
   {"name": "cross-validated",
    "t2": [{"confidence": 0.95, "method": "cv-order-statistic", "value": 13.1}, ...],
    "q":  [{"confidence": 0.95, "method": "cv-order-statistic", "value": 0.0061}, ...],
    "notes": "172 cross-validated values from ContiguousBlocks(n_splits=10); ..."}],
 "parameters": {"n_calibration": 172, "n_components": 7, "theta": [θ1, θ2, θ3],
                "q_mean": 0.0021, "q_variance": 1.1e-6}}
```

- `sets` lists one or more named limit sets. Names are non-empty and unique. **The first set is
  the default**, the one a runtime reports unless the caller names another.
- In each set, `t2` and `q` each list at least one confidence level, in increasing order, with
  the same levels in both.
- `method` names the formula (see the theory pages). `notes` is free text describing how the set
  was made; runtimes do not interpret it.
- Qalib writes a `theoretical` set, from distribution formulas, and, when asked, a
  `cross-validated` set, from order statistics of cross-validated T² and Q values (decision C-18).
  Runtimes treat every set the same way.
- `parameters` lets authoring software recompute the theoretical limits at other levels;
  runtimes do not need it.

## 8. Metadata

A free-form object. Writers SHOULD include `name`, `description` and, for regression models,
`responses`: one `{"name", "unit"}` per response, in model order. Runtimes ignore members they
do not know.

## 9. Versioning

A reader for major version 1 MUST refuse a file whose major version is not 1
(`UNSUPPORTED_VERSION`), and MUST accept any minor version. A minor version may add members only
at the top level, in `metadata` and in `extensions`, where readers ignore unknown members. Anything
inside `axis`, `steps`, `model` or `limits` is must-understand. An unknown `type` is
`UNKNOWN_TYPE`; an unknown member there is `UNKNOWN_MEMBER`. Changing either needs a new major
version.

## 10. Applying a model

Given spectra `X` (n × p0) and, normally, their axis:

1. If any value is not finite, fail with `NON_FINITE_INPUT`.
2. If a row's length is not `p0`, fail with `SHAPE_MISMATCH`.
3. If an axis is given, it must have `p0` values, each within `match_tolerance` of `axis.values`;
   otherwise fail with `AXIS_MISMATCH`. A runtime MUST require the axis unless the caller turns
   the axis check off explicitly.
4. Apply the steps in order, then the model (§6).
5. Return, per spectrum: the predictions (or the class and `ŷ` for `plsda`), the scores, T², Q,
   leverage and the limits of §7. The default limit set comes first; the others are available
   by name.

## 11. Errors

Runtimes report failures with these codes, so callers can handle them the same way everywhere:

| Code | When |
|---|---|
| `MALFORMED` | not a model file: bad prefix, invalid JSON, missing or ill-typed members, inconsistent shapes |
| `HASH_MISMATCH` | the digest does not match the content |
| `UNSUPPORTED_VERSION` | major version other than 1 |
| `UNKNOWN_TYPE` | unknown step or model type |
| `UNKNOWN_MEMBER` | unknown member in `axis`, a step, `model` or `limits` |
| `SHAPE_MISMATCH` | input spectra of the wrong length |
| `AXIS_MISMATCH` | input axis missing or different from the model's |
| `NON_FINITE_INPUT` | NaN or infinite input values |
| `DEGENERATE_SPECTRUM` | a non-constant spectrum with an MSC slope of exactly zero |

## 12. Conformance

The repository's `golden/` directory holds model files, input spectra and expected outputs from
the reference runtime, plus one invalid file or input per error code. A conforming runtime
reproduces every expected output within the tolerances of decision T-1 and reports the listed
code for every invalid case.
