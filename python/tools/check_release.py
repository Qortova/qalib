"""Check that every file that names Herschel's version names the one being released.

Usage: python python/tools/check_release.py 0.1.0 [--dated]

With --dated, the changelog entry must also carry a release date (YYYY-MM-DD).
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PLACES = {
    "python/src/herschel/__init__.py": r'^__version__ = "([^"]+)"',
    "dotnet/src/Herschel.Runtime/Herschel.Runtime.csproj": r"<Version>([^<]+)</Version>",
    "CITATION.cff": r"^version: (\S+)",
    "CHANGELOG.md": r"^## (\S+) \(",
}


def problems(version: str, dated: bool) -> list[str]:
    found = []
    for name, pattern in PLACES.items():
        match = re.search(pattern, (ROOT / name).read_text(encoding="utf-8"), re.MULTILINE)
        actual = match.group(1) if match else None
        if actual != version:
            found.append(f"{name}: expected {version}, found {actual}")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = rf"^## {re.escape(version)} \(\d{{4}}-\d{{2}}-\d{{2}}\)$"
    if dated and not re.search(heading, changelog, re.MULTILINE):
        found.append(f"CHANGELOG.md: the entry for {version} has no release date")
    return found


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--dated"]
    if len(arguments) != 1:
        sys.exit(__doc__)
    if errors := problems(arguments[0], "--dated" in sys.argv):
        sys.exit("\n".join(errors))
    print(f"Every file names version {arguments[0]}.")
