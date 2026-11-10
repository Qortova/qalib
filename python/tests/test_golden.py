"""The reference runtime against the committed golden files (golden/index.json).

Every runtime has the same test; this one guards the reference itself against regressions.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from herschel._format import ModelFileError
from herschel.runtime import load

GOLDEN = Path(__file__).resolve().parents[2] / "golden"
_INDEX_FILE = GOLDEN / "index.json"
INDEX = json.loads(_INDEX_FILE.read_text()) if _INDEX_FILE.exists() else None
pytestmark = pytest.mark.skipif(INDEX is None, reason="golden files not generated")


def array(obj):
    if obj is None:
        return None
    raw = base64.b64decode(obj["data"])
    return np.frombuffer(raw, dtype="<f8").reshape(obj["shape"])


def agree(actual, expected, tol):
    scale = max(np.abs(expected).max(), 1e-300)
    np.testing.assert_allclose(actual, expected, rtol=tol["rtol"],
                               atol=tol["atol_relative"] * scale)


@pytest.mark.parametrize("case", INDEX["cases"] if INDEX else [], ids=lambda c: c["name"])
def test_case(case):
    model = load(GOLDEN / case["model"])
    inp = json.loads((GOLDEN / case["input"]).read_text())
    exp = json.loads((GOLDEN / case["expected"]).read_text())
    r = model.apply(array(inp["spectra"]), axis=array(inp["axis"]))
    tol = INDEX["tolerance"]
    for key in ("scores", "t2", "q", "leverage"):
        agree(getattr(r, key), array(exp[key]), tol)
    if exp["predictions"] is None:
        assert r.predictions is None
    else:
        agree(r.predictions, array(exp["predictions"]), tol)
    assert (None if r.classes is None else list(r.classes)) == exp["classes"]
    sets = [{"name": n, "t2": [{"confidence": c, "value": v} for c, v in sorted(st["t2"].items())],
             "q": [{"confidence": c, "value": v} for c, v in sorted(st["q"].items())]}
            for n, st in r.limit_sets.items()]
    assert sets == exp["limit_sets"]
    assert [[e["confidence"], e["value"]] for e in exp["t2_limit"]] == \
        [[c, v] for c, v in sorted(r.t2_limit.items())]


@pytest.mark.parametrize("item", INDEX["invalid_files"] if INDEX else [], ids=lambda i: i["file"])
def test_invalid_file(item):
    with pytest.raises(ModelFileError) as e:
        load(GOLDEN / item["file"])
    assert e.value.code == item["code"]


@pytest.mark.parametrize("item", INDEX["valid_files"] if INDEX else [], ids=lambda i: i["file"])
def test_valid_file(item):
    load(GOLDEN / item["file"])


@pytest.mark.parametrize("item", INDEX["invalid_inputs"] if INDEX else [],
                         ids=lambda i: i["input"])
def test_invalid_input(item):
    model = load(GOLDEN / item["model"])
    inp = json.loads((GOLDEN / item["input"]).read_text())
    with pytest.raises(ModelFileError) as e:
        model.apply(array(inp["spectra"]), axis=array(inp.get("axis")),
                    check_axis=item["check_axis"])
    assert e.value.code == item["code"]
