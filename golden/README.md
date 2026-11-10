# Golden files

The conformance suite for every Herschel runtime (model-format spec §12). A runtime conforms
when it reproduces every case within the tolerance in `index.json`, and refuses every invalid
file and input with the listed error code.

## Layout

- `index.json` lists everything:
  - `tolerance`: decision T-1. A value agrees when `|a − b| ≤ atol_relative × max|b| + rtol × |b|`.
    `max|b|` is taken over the whole quantity (all its elements).
  - `cases`: a model file, an input and the expected outputs.
  - `valid_files`: files that must load.
  - `invalid_files`: files that must be refused, with their `code`.
  - `invalid_inputs`: a model, an input and `check_axis`; applying must fail with `code`.
- `cases/<name>/model.herschel`: the model file.
- `cases/<name>/input.json`: `{"spectra": array, "axis": array}`, using the model file's array
  encoding (§1). Each input includes a constant spectrum and a spectrum with an unexpected band.
- `cases/<name>/expected.json` holds:
  - `predictions` (null for PCA);
  - `classes` (PLS-DA only, otherwise null);
  - `scores`, `t2`, `q`, `leverage`;
  - the limits per confidence level.
- `invalid/`: the invalid files and inputs. Invalid inputs may hold NaN or infinities in their
  arrays; decode them without the model file's finiteness check.

## Running

- Python: `pytest tests/test_golden.py` in `python/`.
- C#: `dotnet test` in `dotnet/`; the tests read this folder.

## Regenerating

`python tools/make_golden.py` in `python/`. The expected outputs come from the Python reference
runtime. Regenerate only when the format or a convention changes, review the diff, and commit.
Model files are hashed byte for byte, so this folder is marked binary in `.gitattributes`.
