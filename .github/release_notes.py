"""Text of a GitHub Release: the section of a version in CHANGELOG.md.

    python .github/release_notes.py            the version in pyproject.toml, to standard output

Stops when the version has no dated section, or when shinku/__init__.py or CITATION.cff has
another version or date.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find(pattern, name):
    m = re.search(pattern, (ROOT / name).read_text(encoding="utf-8"), re.M)
    return m[1] if m else None


def notes():
    version = find(r'^version = "(.+?)"', "pyproject.toml")
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = rf"^## {re.escape(version)} \((\d{{4}}-\d\d-\d\d)\)\n"
    m = re.search(head + r"(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m or not m[2].strip():
        sys.exit(f'CHANGELOG.md has no section "## {version} (YYYY-MM-DD)" with text')
    if find(r'^__version__ = "(.+?)"', "python/shinku/__init__.py") != version:
        sys.exit(f"python/shinku/__init__.py has another version than pyproject.toml ({version})")
    cited = find(r"^version: (\S+)", "CITATION.cff"), find(r"^date-released: (\S+)", "CITATION.cff")
    if cited != (version, m[1]):
        sys.exit(f"CITATION.cff has {cited}, CHANGELOG.md {(version, m[1])}")
    return re.sub(r"\n +(?=\S)", " ", m[2].strip())        # one line per item


if __name__ == "__main__":
    print(notes())
