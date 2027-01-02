"""The reference of the Python modules (docs/api) is complete."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "python" / "shinku"
# Not in the reference: commands (user guide) and what only they use, and internal helpers
LEFT_OUT = {"shinku.kagero.cli", "shinku.sadcheck.cli", "shinku.sadcheck.__main__",
            "shinku.sadcheck.cache", "shinku.sadcheck.lattices", "shinku.sadcheck.notes",
            "shinku._device", "shinku._ordered"}


def modules():
    for f in sorted(CODE.rglob("*.py")):
        if not f.name.startswith("_") or f.name == "__main__.py":
            yield ".".join(("shinku", *f.relative_to(CODE).with_suffix("").parts)), f


def undescribed(body, where):
    for x in body:
        if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and not x.name.startswith("_"):
            if not ast.get_docstring(x):
                yield f"{where}.{x.name}"
            if isinstance(x, ast.ClassDef):
                yield from undescribed(x.body, f"{where}.{x.name}")


def test_everything_public_is_described():
    missing = []
    for name, f in modules():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        missing += ([] if ast.get_docstring(tree) else [name]) + list(undescribed(tree.body, name))
    assert not missing, "no docstring: " + ", ".join(missing)


def test_every_module_is_in_the_reference():
    text = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs" / "api").glob("*.md"))
    listed = re.findall(r"automodule:: (\S+)", text)
    assert len(listed) == len(set(listed))
    assert set(listed) == {name for name, _ in modules()} - LEFT_OUT
