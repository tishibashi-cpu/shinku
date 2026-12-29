"""Sphinx configuration of the documentation site (.github/workflows/docs.yml).

    pip install -e ".[plot]" -r docs/requirements.txt
    sphinx-build -W --keep-going docs docs/_build/html

The pages are Markdown that also reads well on GitHub: links are plain links to files, and only
the index pages contain directives.
"""

import inspect
import re

import shinku

project = "Shinku"
author = "Takuya Ishibashi"
copyright = "Takuya Ishibashi; BSD 3-Clause"
version = release = shinku.__version__

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.mathjax", "sphinx_copybutton"]
exclude_patterns = ["_build", "requirements.txt"]
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_typehints = "signature"
python_use_unqualified_type_names = True


def _plain_docstring(app, what, name, obj, options, lines):
    """The docstrings are plain text. Give Sphinx what it needs to keep their form: an indented
    block after an empty line is code or a formula, "``name``  text" is an entry of a list, and |x|
    is no substitution."""
    out, code, entry = [], False, False
    for line in lines:
        indented = line.startswith("    ")
        if indented and not code and not entry and (len(out) > 1 and not out[-1]
                                                    and not out[-2].endswith("::")):
            out += ["::", ""]
            code = True
        code = code and (indented or not line)
        m = re.match(r"(``[^`]+``) +(\S.*)$", line) if entry or not (out and out[-1]) else None
        if m and "  " in line[len(m[1]):len(m[1]) + 2] or m and entry:
            out += [m[1], "    " + _bars(m[2])]
            entry = True
        elif entry and line.startswith(" "):
            out.append("    " + _bars(line.strip()))
        else:
            if entry and line:
                out.append("")
            entry = False
            out.append(line if code or indented else _bars(line))
    lines[:] = out + (_fields(obj) if what == "class" else [])


def _fields(cls):
    """What the comments next to the fields of a dataclass or named tuple say, as a list."""
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return []
    fields = set(vars(cls).get("__annotations__", {}))
    out, name = [], None
    for line in source.splitlines()[1:]:
        if re.match(r"    (def|@)", line):
            break
        m = re.match(r"    (\w+): [^#]*?(?:#:? *(.*))?$", line)
        more = re.match(r"     +#:? *(.*)$", line)
        if m and m[1] in fields and not m[1].startswith("_"):
            name = m[1] if m[2] else None
            if name:
                out += [f"``{name}``", "    " + _escaped(m[2])]
        elif more and name:
            out.append("    " + _escaped(more[1]))
        else:
            name = None
    return ["", *out, ""] if out else []


def _escaped(text):
    return "``".join(p if i % 2 else re.sub(r"([\\*|_])", r"\\\1", p)
                     for i, p in enumerate(text.split("``")))


def _bars(line):
    return "``".join(p if i % 2 else p.replace("|", "\\|") for i, p in enumerate(line.split("``")))


def _skip(app, what, name, obj, skip, options):
    """The commands are described in the user guide."""
    return True if name == "main" else None


def setup(app):
    app.connect("autodoc-skip-member", _skip)
    app.connect("autodoc-process-docstring", _plain_docstring)


html_theme = "furo"
html_title = "Shinku – Accelerator Vacuum Simulation"
html_baseurl = "https://tishibashi-cpu.github.io/shinku/"
html_theme_options = {
    "source_repository": "https://github.com/tishibashi-cpu/shinku/",
    "source_branch": "main",
    "source_directory": "docs/",
}
html_extra_path = ["google8846fd1b128ec3b7.html"]

# Sitemap for Google and Bing
extensions += ["sphinx_sitemap"]
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "search.html",
    "genindex.html",
    "py-modindex.html",
]
