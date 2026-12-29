"""The Python examples in the READMEs and the user guide run and print what the pages show.

To refresh the outputs shown after changing an example: python python/tests/test_guide.py
"""

import contextlib
import io
import os
import re
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ("getting-started", "data", "preprocessing", "components", "diagnostics",
         "classification", "deploying")
SESSIONS = {
    "readme": [ROOT / "README.md"],
    "package-readme": [ROOT / "python" / "README.md"],
    "guide": [ROOT / "docs" / "guide" / f"{name}.md" for name in GUIDE],  # one session
}
BLOCK = re.compile(r"```python\n(.*?)```(?:\n\n```text\n(.*?)```)?", re.DOTALL)


def run_session(pages):
    """Run the pages' examples in one namespace; yields (page, match, printed)."""
    namespace = {}
    for page in pages:
        for match in BLOCK.finditer(page.read_text(encoding="utf-8")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(match[1], page.name, "exec"), namespace)
            yield page, match, out.getvalue()


@pytest.mark.parametrize("session", SESSIONS)
def test_examples_print_what_the_page_shows(session, tmp_path, monkeypatch):
    if not all(page.exists() for page in SESSIONS[session]):
        pytest.skip("needs the whole repository")
    monkeypatch.chdir(tmp_path)  # the examples write model files
    for page, match, printed in run_session(SESSIONS[session]):
        assert printed == (match[2] or ""), page.name


def refresh():
    os.chdir(tempfile.mkdtemp())
    for pages in SESSIONS.values():
        edits = {}
        for page, match, printed in run_session(pages):
            if match[2] is not None:
                edits.setdefault(page, []).append((match.start(2), match.end(2), printed))
        for page, spans in edits.items():
            text = page.read_text(encoding="utf-8")
            for start, end, printed in reversed(spans):
                text = text[:start] + printed + text[end:]
            page.write_text(text, encoding="utf-8", newline="\n")
            print("refreshed", page.relative_to(ROOT))


if __name__ == "__main__":
    refresh()
