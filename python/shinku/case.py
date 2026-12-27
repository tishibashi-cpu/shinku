"""One way into all calculations from Python (docs/python.md).

    case = shinku.load("ring.toml")
    case["beam"]["current"] = 1.0
    r = case.run()
    print(r.report())
    r.plot("power")

``load``, ``Case`` and the results are the same for every kind of input file.
"""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import numpy as np

from .inputfile import InputError, complete, complete_joined, read_toml, write_toml

KINDS = {"run": "shinku run", "joined": "shinku run, two rings", "lifetime": "shinku-kagero",
         "chamber": "shinku-kiryu"}
# parts of the input of a lifetime that optics, aperture and tracking depend on
RING = ("lattice", "aperture", "collimator", "nonlinear", "tracking")


def kind_of(data) -> str:
    """Which calculation an input describes: a key of ``KINDS``."""
    if "ring" in data or "join" in data:
        return "joined"
    if "error" in data:
        raise InputError("this is an input of shinku-errors: use shinku.sad.errors")
    if "aperture" in data or "touschek" in data or "section" in data:
        return "lifetime"
    if "lattice" in data or "wall" in data:
        return "run"
    if "part" in data or "model" in data:
        return "chamber"
    raise InputError("not an input of Shinku: no [lattice], [[ring]] or [[part]]")


def load(source, folder=None) -> "Case":
    """An input file, or the same as a dictionary, as a ``Case``. folder: where relative paths in
    the input start; default: the folder of the file, or the current one for a dictionary."""
    if isinstance(source, dict):
        return Case(source, folder or ".")
    path = Path(source)
    return Case(read_toml(path), path.parent if folder is None else folder)


def _plain(x):
    """Tuples and numpy values as the lists and numbers of an input file."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    return str(x) if isinstance(x, Path) else x


def _merge(old, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(old.get(k), dict):
            _merge(old[k], v)
        elif v is None:
            old.pop(k, None)
        else:
            old[k] = copy.deepcopy(v)


class Case:
    """The input of one calculation: a dictionary with the tables of the input file, defaults
    filled in. ``case["beam"]["current"] = 1.0`` changes it; names and values are checked again by
    ``check`` and ``run``."""

    def __init__(self, data: dict, folder="."):
        self.kind = kind_of(data)
        self.folder = Path(folder)
        self.data = _plain(data)
        self.data = self._complete()
        self._known = None              # result or ring that the next run may use

    # ---- the input

    def __getitem__(self, k):
        return self.data[k]

    def __setitem__(self, k, v):
        self.data[k] = v

    def __delitem__(self, k):
        del self.data[k]

    def __contains__(self, k):
        return k in self.data

    def __iter__(self):
        return iter(self.data)

    def __str__(self):
        """The input as TOML."""
        return write_toml(self.data)

    def __repr__(self):
        return (f"<Case {self.data.get('title', '')!r} ({KINDS[self.kind]}) with "
                f"{', '.join(k for k in self.data if k != 'title')}>")

    def changed(self, **tables) -> "Case":
        """A copy with other values: ``case.changed(beam={"current": 1.0})``. Entries that are not
        named stay; None takes one out; a list replaces the whole list."""
        data = copy.deepcopy(self.data)
        _merge(data, _plain(tables))
        out = Case(data, self.folder)
        out._known = self._known
        return out

    def _complete(self) -> dict:
        data = _plain(self.data)
        if self.kind == "run":
            return complete(data)
        if self.kind == "joined":
            return complete_joined(data)
        if self.kind == "lifetime":
            from .kagero.inputfile import complete as lifetime
            return lifetime(data)
        return copy.deepcopy(data)      # a chamber: checked while it is built

    def lattice(self):
        """The ring of the input as a ``shinku.Lattice``."""
        from .sad.lattice import Lattice
        if self.kind not in ("run", "lifetime"):
            raise InputError("this input has no lattice of its own")
        q = self.data["lattice"]
        setup = q.get("setup")
        setup = "" if setup is None else (self.folder / setup).read_text(encoding="utf-8")
        if "seed" in q:
            setup = f"SeedRandom[{int(q['seed'])}];\n{setup}"
        return Lattice(self.folder / q["file"], q.get("line"), q["radiation"], setup)

    # ---- the calculation

    def check(self, out=None) -> str:
        """Check names, ranges and files without SAD and without calculating; raises
        ``InputError``. out: folder for a 3D page of the wall (light and pressure of rings)."""
        d = self._complete()
        if self.kind == "run":
            from .run import check
            return check(d, self.folder, out)
        if self.kind == "joined":
            from .joined import check
            return check(d, self.folder, out)
        if self.kind == "chamber":
            from .kiryu.cli import build
            build(d, self.folder)
        else:
            rows = [("[lattice]", d["lattice"], ("file", "setup")), ("[aperture]", d["aperture"],
                    ("wall",)), *((f"[[pressure]] {r['name']}", r, ("file", "gauges", "readings"))
                                  for r in d["pressure"])]
            for where, row, names in rows:
                for k in names:
                    if isinstance(row.get(k), str) and not (self.folder / row[k]).exists():
                        raise InputError(f"{where}: cannot find {self.folder / row[k]}")
        return f"{d.get('title', 'chamber')}: the input is complete"

    def run(self, out=None, progress=True):
        """Calculate and return the result (``shinku.Result``).

        What did not change since the last run of this case, or of the one it was ``changed``
        from, is used again: the light, or the optics and aperture of a lifetime.
        out: folder where the files of the command are written too; light that an earlier run
        left there is used again. progress: print the steps, or a function that takes them."""
        d = self._complete()
        say = progress if callable(progress) else print if progress else (lambda text: None)
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            r = getattr(self, "_" + self.kind)(d, out, say)
        notes = {str(w.message): w for w in notes if not issubclass(w.category, DeprecationWarning)}
        if self.kind in ("run", "joined"):
            r.notes += notes            # they stand in the report
        for w in notes.values():
            warnings.warn(w.message, w.category, stacklevel=2)
        if out is not None:
            r.write(out)
        return r

    def _run(self, d, out, say):
        from .run import run
        self._known = run(d, self.folder, out, say, self._known)
        return self._known

    def _joined(self, d, out, say):
        from .joined import run
        self._known = run(d, self.folder, out, say, self._known)
        return self._known

    def _lifetime(self, d, out, say):
        from .kagero.lifetime import ring, run
        key = self._ring_key(d)
        if self._known is None or self._known[0] != key:
            self._known = key, ring(d, self.folder, say)
            return run(d, self.folder, say, self._known[1], fresh=True)
        say("optics and aperture: from the last run")
        return run(d, self.folder, say, self._known[1])

    def _ring_key(self, d):
        q = {k: d.get(k) for k in RING} | {"touschek": "touschek" in d}
        q["aperture"] = {k: v for k, v in q["aperture"].items() if "range" not in k}
        if "tracking" in d:             # its places follow the beam
            q |= {"touschek": d["touschek"], "beam": d["beam"].get("current")}
        files = [d["lattice"]["file"], d["lattice"].get("setup"), d["aperture"].get("wall")]
        return json.dumps(q), [f and (self.folder / f).exists() and (self.folder / f).read_bytes()
                               for f in files]

    def _chamber(self, d, out, say):
        from .kiryu.cli import ChamberResult, run
        return ChamberResult(d.get("title", "chamber"), *run(d, self.folder))
