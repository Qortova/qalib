"""Tutorial: predicting fat in meat from NIR spectra (Tecator).

Run from the repository root, after downloading the data (see the tutorial page):

    python docs/tutorials/tecator_fat.py .cache/datasets/tecator/tecator.txt
"""

import sys
from pathlib import Path

import numpy as np

import herschel as hs
from herschel.models import PLS
from herschel.preprocessing import SNV, SavitzkyGolay
from herschel.validation import ContiguousBlocks, cross_validate_components, select_n_components


def load_tecator(path):
    """240 spectra (100 points, 850-1050 nm) and moisture, fat, protein (StatLib format)."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    start = max(i for i, line in enumerate(lines) if line.strip() == "extrapolation_examples=25")
    values = np.array(" ".join(lines[start + 1:]).split(), dtype=float).reshape(240, 125)
    return values[:, :100], values[:, 122:]


def main(path):
    # 1. Data. The documentation asks for sets C + M (1-172) to calibrate and T (173-215) to test.
    X, Y = load_tecator(path)
    fat = Y[:, 1]
    axis = hs.Axis(np.linspace(850, 1050, 100), unit="nm")
    cal, test = slice(0, 172), slice(172, 215)

    # 2. Compare two preprocessing chains by cross-validation on the calibration set only.
    candidates = {
        "SNV": [("snv", SNV())],
        "SG 2nd derivative + SNV": [("sg", SavitzkyGolay(window=15, polyorder=2, deriv=2)),
                                    ("snv", SNV())],
    }
    cv = ContiguousBlocks(10)
    best = None
    for name, steps in candidates.items():
        pipe = hs.SpectralPipeline(steps, model=PLS(15), axis=axis)
        res = cross_validate_components(pipe, X[cal], fat[cal], cv=cv)
        a = select_n_components(res, rule="onesigma")
        print(f"{name:26s} components {a:2d}  RMSECV {res.rmsecv[a - 1, 0]:.3f} %")
        if best is None or res.rmsecv[a - 1, 0] < best[2]:
            best = (name, a, res.rmsecv[a - 1, 0])
    name, n_comp, _ = best
    print(f"Chosen: {name}, {n_comp} components")

    # 3. Fit the chosen model, with cross-validated limits beside the theoretical ones.
    pipe = hs.SpectralPipeline(candidates[name], model=PLS(n_comp), axis=axis, limits_cv=cv)
    pipe.fit(X[cal], fat[cal])

    # 4. Test once, on set T.
    pred = pipe.predict(X[test])
    print(f"RMSEP on T: {hs.metrics.rmsep(fat[test], pred):.3f} %   "
          f"bias {hs.metrics.bias(fat[test], pred):+.3f} %")

    # 5. Diagnostics: is each test spectrum like the calibration spectra?
    for limits in ("theoretical", "cross-validated"):
        d = pipe.diagnose(X[test], limits=limits)
        print(f"{limits:16s} 95 % limits: T² {d.t2_limit[0.95]:7.2f}  Q {d.q_limit[0.95]:.3g}  "
              f"flagged {int(d.outlier.sum())} of {len(d.outlier)}")

    # 6. Save the model and apply it with the runtime (NumPy only), as an instrument would.
    out = Path(".cache") / "tecator_fat.herschel"
    out.parent.mkdir(exist_ok=True)
    digest = hs.save_model(pipe, out, metadata={"name": "Fat in meat (Tecator)",
                                                "responses": [{"name": "fat", "unit": "%"}]})
    model = hs.runtime.load(out)
    r = model.apply(X[test], axis=axis.values)
    print(f"Saved {out} (SHA-256 {digest[:12]}...); runtime and pipeline agree: "
          f"{np.allclose(r.predictions[:, 0], pred, rtol=1e-12)}")
    return {"name": name, "components": n_comp, "rmsep": hs.metrics.rmsep(fat[test], pred)}


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".cache/datasets/tecator/tecator.txt")
