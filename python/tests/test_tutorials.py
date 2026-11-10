"""The tutorials run, and give the results their pages show (skipped without their data)."""

import importlib.util
import os
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TECATOR = ROOT / ".cache" / "datasets" / "tecator" / "tecator.txt"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "docs" / "tutorials" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not TECATOR.exists(), reason="Tecator data not downloaded")
def test_tecator_fat_tutorial(tmp_path, capsys):
    cwd = os.getcwd()
    os.chdir(tmp_path)  # the tutorial writes .cache/tecator_fat.herschel
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _load("tecator_fat").main(TECATOR)
    finally:
        os.chdir(cwd)
    assert result["name"] == "SG 2nd derivative + SNV" and result["components"] == 8
    assert round(result["rmsep"], 3) == 0.968
    assert "runtime and pipeline agree: True" in capsys.readouterr().out
