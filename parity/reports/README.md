# Parity reports

Herschel's results compared with open implementations run as black boxes and with published results. Regenerate with `python parity/run_parity.py` (needs R with pls and mdatools, and the datasets of `datasets/registry.json`).

| Dataset | Comparisons | Agree | Convention differs | Explained | Differ |
|---|---|---|---|---|---|
| [gasoline NIR (octane)](gasoline.md) | 42 | 38 | 3 | 1 | 0 |
| [Tecator meat NIR (fat)](tecator.md) | 33 | 28 | 2 | 3 | 0 |
| [simulated UV/Vis mixtures, three responses (PLS2)](simdata.md) | 28 | 26 | 1 | 1 | 0 |

*Explained* covers numerical conditioning, a method that is not the same as Herschel's, and results whose method is not documented; each report says which.
