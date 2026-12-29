"""Generate the golden files every runtime is tested against (golden/README.md).

    python tools/make_golden.py [--out ../golden]

The output is deterministic for a given machine (fixed seeds, model IDs and timestamps). The
expected outputs come from the Python reference runtime. Regenerate only when the format or a
convention changes, and commit the result; runtimes test against the committed files.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np

import herschel as hs
from herschel._format import DIGEST_END, DIGEST_START, digest, encode_array, seal
from herschel.models import PCA, PCR, PLS, PLSDA
from herschel.preprocessing import (
    MSC,
    SNV,
    Autoscale,
    Detrend,
    MeanCenter,
    RegionSelect,
    SavitzkyGolay,
)
from herschel.runtime import loads
from herschel.validation import ContiguousBlocks, LeaveOneOut

CREATED = "2026-11-10T00:00:00Z"
NM = np.arange(1100.0, 1500.0, 2.0)  # 200 points
CM1 = np.arange(9000.0, 4000.0, -25.0)  # 200 points, decreasing


def raw_array(a) -> dict:
    """Like encode_array, but allows NaN (for invalid inputs)."""
    a = np.ascontiguousarray(a, dtype="<f8")
    return {"dtype": "f8", "shape": list(a.shape),
            "data": base64.b64encode(a.tobytes()).decode("ascii")}


def spectra(axis, n, n_resp, seed):
    rng = np.random.default_rng(seed)
    a = (axis - axis.min()) / (axis.max() - axis.min())
    bands = np.stack([np.exp(-((a - c) ** 2) / w) for c, w in
                      [(0.15, 0.003), (0.35, 0.008), (0.55, 0.004), (0.8, 0.01)]])
    conc = rng.uniform(0, 1, (n, 4))
    X = rng.uniform(0.85, 1.15, (n, 1)) * (conc @ bands) + rng.normal(0, 0.04, (n, 1))
    X += 0.05 * a * rng.normal(0, 1, (n, 1)) + rng.normal(0, 1.5e-3, X.shape)
    Y = 10 * conc[:, :n_resp] + rng.normal(0, 0.05, (n, n_resp))
    return X, Y


def case_defs():
    return {
        "pls1_sg_snv_region": dict(
            axis=hs.Axis(NM), resp=1, metadata={"name": "PLS1, SG derivative, SNV, regions",
                                                "responses": [{"name": "analyte", "unit": "%"}]},
            steps=[("sg", SavitzkyGolay(15, 2, 1)), ("snv", SNV()),
                   ("region", RegionSelect([(1150, 1250), (1300, 1420)]))],
            model=PLS(6), limits_cv=ContiguousBlocks(8)),
        "pls2_msc_autoscale_simpls": dict(
            axis=hs.Axis(NM), resp=3, metadata={"name": "PLS2 (SIMPLS), MSC, autoscaling"},
            steps=[("msc", MSC()), ("scale", Autoscale())],
            model=PLS(5, algorithm="simpls", scale_y=True)),
        "pca_detrend_center_cm1": dict(
            axis=hs.Axis(CM1, "cm-1"), resp=0, metadata={"name": "PCA, detrend, cm-1 axis"},
            steps=[("detrend", Detrend(2)), ("centre", MeanCenter())], model=PCA(4),
            limits_cv=LeaveOneOut()),
        "pcr_sg_mirror_truncate": dict(
            axis=hs.Axis(NM), resp=1, metadata={"name": "PCR, SG mirror and truncate"},
            steps=[("sg", SavitzkyGolay(11, 3, 2, edges="mirror", delta="axis")),
                   ("sg2", SavitzkyGolay(7, 2, 0, edges="truncate"))], model=PCR(4)),
        "plsda_three_classes": dict(
            axis=hs.Axis(NM), resp="classes", metadata={"name": "PLS-DA, three classes"},
            steps=[("snv", SNV(ddof=0)), ("sg", SavitzkyGolay(9, 2, 0, edges="nearest"))],
            model=PLSDA(5)),
        "pls_all_steps": dict(
            axis=hs.Axis(NM), resp=2, metadata={"name": "Every step type in one chain"},
            steps=[("sg", SavitzkyGolay(13, 3, 2)), ("detrend", Detrend(1)), ("msc", MSC()),
                   ("region", RegionSelect([(1120, 1200), (1210, 1480)])),
                   ("scale", Autoscale(ddof=0)), ("centre", MeanCenter())],
            model=PLS(4)),
    }


def build(name, d, seed):
    X, Y = spectra(d["axis"].values, 80, max(d["resp"], 1) if d["resp"] != "classes" else 1,
                   seed)
    pipe = hs.SpectralPipeline(d["steps"], model=d["model"], axis=d["axis"],
                               limits_cv=d.get("limits_cv"))
    if d["resp"] == 0:
        pipe.fit(X)
    elif d["resp"] == "classes":
        labels = np.array(["low", "mid", "high"])[np.digitize(Y[:, 0], [3.3, 6.6])]
        pipe.fit(X, labels)
    else:
        pipe.fit(X, Y[:, 0] if d["resp"] == 1 else Y)
    mid = f"00000000-0000-4000-8000-{seed:012d}"
    data = hs.dumps_model(pipe, metadata=d["metadata"], model_id=mid, created=CREATED)
    Xnew, _ = spectra(d["axis"].values, 12, 1, seed + 1000)
    Xnew[3] = 0.5  # a constant spectrum (decisions C-4, D-014)
    Xnew[5] += 0.4 * np.exp(-(((d["axis"].values - d["axis"].values.mean()) / 8) ** 2))
    if any(isinstance(s, MSC) for _, s in d["steps"]) and name == "pls_all_steps":
        Xnew[3] = Xnew[4]  # MSC after SG/detrend: keep this chain away from constant input
    return data, Xnew, d["axis"].values


def expected(model, X, axis):
    r = model.apply(X, axis=axis)
    enc = lambda a: None if a is None else encode_array(a)  # noqa: E731
    return {
        "predictions": enc(r.predictions),
        "classes": None if r.classes is None else [str(c) for c in r.classes],
        "scores": enc(r.scores), "t2": enc(r.t2), "q": enc(r.q), "leverage": enc(r.leverage),
        "t2_limit": [{"confidence": c, "value": v} for c, v in sorted(r.t2_limit.items())],
        "q_limit": [{"confidence": c, "value": v} for c, v in sorted(r.q_limit.items())],
        "limit_sets": [{"name": name,
                        "t2": [{"confidence": c, "value": v} for c, v in sorted(st["t2"].items())],
                        "q": [{"confidence": c, "value": v} for c, v in sorted(st["q"].items())]}
                       for name, st in r.limit_sets.items()],
    }


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="ascii", newline="\n")


def body(data: bytes) -> dict:
    doc = json.loads(data)
    del doc["sha256"]
    return doc


def reseal_raw(text: bytes) -> bytes:
    """Stamp the digest on bytes that json.dumps would refuse to produce (e.g. NaN)."""
    return text[:DIGEST_START] + digest(text).encode("ascii") + text[DIGEST_END:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "golden"))
    out = Path(ap.parse_args().out)
    for sub in ("cases", "invalid"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True)
    index = {"format_version": "1.0", "tolerance": {"rtol": 1e-9, "atol_relative": 1e-12},
             "cases": [], "valid_files": [], "invalid_files": [], "invalid_inputs": []}
    models = {}
    for k, (name, d) in enumerate(case_defs().items()):
        data, Xnew, axis = build(name, d, seed=k + 1)
        folder = out / "cases" / name
        folder.mkdir()
        (folder / "model.herschel").write_bytes(data)
        write_json(folder / "input.json", {"spectra": encode_array(Xnew),
                                           "axis": encode_array(axis)})
        model = loads(data)
        write_json(folder / "expected.json", expected(model, Xnew, axis))
        index["cases"].append({"name": name, "model": f"cases/{name}/model.herschel",
                               "input": f"cases/{name}/input.json",
                               "expected": f"cases/{name}/expected.json"})
        models[name] = (data, Xnew, axis)

    good, X, axis = models["pls1_sg_snv_region"]
    inv = out / "invalid"

    def bad_file(fname, content, code, why):
        (inv / fname).write_bytes(content)
        index["invalid_files"].append({"file": f"invalid/{fname}", "code": code, "why": why})

    i = good.index(b'"data": "') + 30
    bad_file("hash_mismatch.herschel", good[:i] + bytes([good[i] ^ 1]) + good[i + 1:],
             "HASH_MISMATCH", "one bit of an array changed")
    bad_file("crlf.herschel", good.replace(b"\n", b"\r\n"), "HASH_MISMATCH",
             "line endings converted to CRLF")
    bad_file("bom.herschel", b"\xef\xbb\xbf" + good, "MALFORMED", "UTF-8 byte-order mark")
    bad_file("bad_prefix.herschel", b'{"sha256": "' + good[11:], "MALFORMED",
             "space after the colon in the prefix")
    bad_file("truncated.herschel", good[:-200], "HASH_MISMATCH", "file cut short")
    doc = body(good)
    doc["format_version"] = "2.0"
    bad_file("version_2.herschel", seal(doc), "UNSUPPORTED_VERSION", "major version 2")
    doc = body(good)
    doc["steps"][1]["type"] = "wavelet"
    bad_file("unknown_step.herschel", seal(doc), "UNKNOWN_TYPE", "step type 'wavelet'")
    doc = body(good)
    doc["steps"][1]["type"] = 7
    bad_file("type_not_a_string.herschel", seal(doc), "MALFORMED", "a step type that is a number")
    doc = body(good)
    doc["model"]["type"] = "svm"
    bad_file("unknown_model.herschel", seal(doc), "UNKNOWN_TYPE", "model type 'svm'")
    doc = body(good)
    doc["model"]["offset"] = 1.0
    bad_file("unknown_member.herschel", seal(doc), "UNKNOWN_MEMBER", "model member 'offset'")
    doc = body(good)
    doc["model"]["rotations"]["shape"] = [7, 7]
    bad_file("bad_shape.herschel", seal(doc), "MALFORMED", "rotations shape disagrees with data")
    doc = body(good)
    doc["steps"][2]["n_in"] = 3
    bad_file("bad_chain.herschel", seal(doc), "MALFORMED", "a step's n_in breaks the chain")
    doc = body(good)
    doc["limits"]["sets"][0]["t2"][0]["value"] = 123456.0
    text = seal(doc).replace(b"123456.0", b"NaN")
    bad_file("nan_literal.herschel", reseal_raw(text), "MALFORMED", "NaN in the JSON")
    doc = body(good)
    doc["model"]["x_mean"]["data"] = doc["model"]["x_mean"]["data"][:-4]
    bad_file("bad_base64_length.herschel", seal(doc), "MALFORMED", "array data too short")
    doc = body(good)
    doc["limits"]["sets"][1]["name"] = "theoretical"
    bad_file("duplicate_limit_set.herschel", seal(doc), "MALFORMED", "two limit sets share a name")
    doc = body(good)
    doc["limits"]["sets"] = []
    bad_file("no_limit_sets.herschel", seal(doc), "MALFORMED", "no limit sets")
    doc = body(good)
    first = doc["limits"]["sets"][0]
    doc["limits"] = {"t2": first["t2"], "q": first["q"], "parameters": doc["limits"]["parameters"]}
    bad_file("flat_limits.herschel", seal(doc), "UNKNOWN_MEMBER", "limits without sets (old draft)")

    def bad_text(fname, old, new, why):
        text = good.replace(old, new, 1)
        assert text != good
        bad_file(fname, reseal_raw(text), "MALFORMED", why)

    tol = b'"match_tolerance": '
    ext = b'"extensions": {}'
    bad_text("number_overflow.herschel", tol, tol + b"1e999, \"x\": ",
             "a number beyond the largest double")
    bad_text("integer_overflow.herschel", tol, tol + b"1" + b"0" * 5000 + b", \"x\": ",
             "a 5001-digit integer")
    bad_text("negative_tolerance.herschel", tol, tol + b"-", "negative match tolerance")
    bad_text("n_calibration_too_large.herschel", b'"n_calibration": 80',
             b'"n_calibration": 2147483648', "an integer above 2^31 - 1")
    bad_text("shape_too_large.herschel", b'"shape": [\n', b'"shape": [\n1180591620717411303424,\n',
             "an array dimension of 2^70")
    bad_text("nested_too_deep.herschel", ext, b'"extensions": ' + b"[" * 65 + b"]" * 65,
             "values nested more than 64 deep")
    bad_text("nested_very_deep.herschel", ext, b'"extensions": ' + b"[" * 20000 + b"]" * 20000,
             "nesting that would exhaust a recursive parser's stack")
    bad_text("version_not_ascii.herschel", b'"format_version": "1.0"',
             b'"format_version": "\\uff11.0"', "a full-width digit in the version")

    doc = body(good)
    doc["extensions"] = {"deep": 0}
    for _ in range(62):
        doc["extensions"] = {"deep": doc["extensions"]}
    (inv / "nested_64_deep.herschel").write_bytes(seal(doc))
    index["valid_files"].append({"file": "invalid/nested_64_deep.herschel",
                                 "why": "a value exactly 64 levels deep must be accepted"})

    doc = body(good)
    doc["format_version"] = "1.4"
    doc["new_member"] = {"readers": "ignore this"}
    doc["metadata"]["extra"] = [1, 2, 3]
    (inv / "minor_version_extra_members.herschel").write_bytes(seal(doc))
    index["valid_files"].append({"file": "invalid/minor_version_extra_members.herschel",
                                 "why": "newer minor version and unknown top-level and "
                                        "metadata members must be accepted"})

    def bad_input(fname, model_path, spectra_arr, axis_arr, check_axis, code, why):
        obj = {"spectra": raw_array(spectra_arr)}
        if axis_arr is not None:
            obj["axis"] = raw_array(axis_arr)
        write_json(inv / fname, obj)
        index["invalid_inputs"].append({"model": model_path, "input": f"invalid/{fname}",
                                        "check_axis": check_axis, "code": code, "why": why})

    mp = "cases/pls1_sg_snv_region/model.herschel"
    bad_input("axis_shifted.json", mp, X, axis + 0.01, True, "AXIS_MISMATCH",
              "axis shifted by 0.01 nm")
    bad_input("axis_missing.json", mp, X, None, True, "AXIS_MISMATCH",
              "no axis and the check not turned off")
    bad_input("short_spectra.json", mp, X[:, :-1], axis[:-1], True, "SHAPE_MISMATCH",
              "one point short")
    Xn = X.copy()
    Xn[2, 7] = np.nan
    bad_input("nan_input.json", mp, Xn, axis, True, "NON_FINITE_INPUT", "a NaN value")
    Xi = X.copy()
    Xi[0, 0] = np.inf
    bad_input("inf_input.json", mp, Xi, axis, False, "NON_FINITE_INPUT", "an infinite value")

    ref = np.array([0.0, 1.0, 2.0, 3.0])
    cal = np.vstack([ref + 1, 2 * ref - 1, 0.5 * ref, ref + 0.2, 1.5 * ref - 0.3])
    msc_pipe = hs.SpectralPipeline([("msc", MSC(reference=ref))], model=PCA(1),
                                   axis=hs.Axis([1000.0, 1002.0, 1004.0, 1006.0])).fit(cal)
    msc_data = hs.dumps_model(msc_pipe, model_id="00000000-0000-4000-8000-000000000099",
                              created=CREATED)
    (inv / "msc_reference.herschel").write_bytes(msc_data)
    index["valid_files"].append({"file": "invalid/msc_reference.herschel",
                                 "why": "valid; used by degenerate_msc.json"})
    bad_input("degenerate_msc.json", "invalid/msc_reference.herschel",
              np.array([[1.0, -1.0, -1.0, 1.0]]), np.array([1000.0, 1002.0, 1004.0, 1006.0]),
              True, "DEGENERATE_SPECTRUM", "a non-constant spectrum with MSC slope exactly 0")

    write_json(out / "index.json", index)
    print(f"{len(index['cases'])} cases, {len(index['invalid_files'])} invalid files, "
          f"{len(index['invalid_inputs'])} invalid inputs -> {out}")


if __name__ == "__main__":
    main()
