# Parity

Herschel's results compared with open implementations and with published results. The open
implementations (scikit-learn, R `pls`, R `mdatools`) are run as black boxes: they are called,
never read or translated (decision D-003).

The reports are in [reports/](reports/README.md). Each one lists, per quantity, the largest
difference, the tolerance (decisions T-2 and T-3), a verdict, and an explanation for every
difference. Two extra sections check the T² and Q limits themselves: a simulation of the
exact quantile, and leave-one-out coverage on the real spectra.

## Running

Requirements:

- the Python environment in `python/`, with the `parity` extra (`openpyxl`, for the tobacco
  spreadsheets);
- R 4.x with `pls` and `mdatools` from CRAN;
- the datasets listed in `datasets/registry.json`, in `.cache/datasets/`, which is not committed.

```
Rscript parity/r/export_datasets.R .cache/datasets      # gasoline and simdata, from the R packages
curl -o .cache/datasets/tecator/tecator.txt https://lib.stat.cmu.edu/datasets/tecator
# mango and tobacco: the files named in datasets/registry.json, from Mendeley Data
# (data.mendeley.com/public-api/datasets/<id> lists each file's download_url)
python/.venv/Scripts/python -I parity/run_parity.py      # writes parity/reports/
```

Set `HERSCHEL_RSCRIPT` if `Rscript` is not on the path.
