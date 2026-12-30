"""Direct light that does not fit into the memory: part by part, only sums are kept.

``direct_light`` stores every ray, about 120 bytes each. A long piece of a ring with a fine
spacing needs hundreds of millions of them. ``direct_light_in_parts`` traces the same rays in
parts of about 2 million, passes each part to a function of the user, adds up what it returns and
forgets the rays. With a folder, the sums of every part are kept there, and an interrupted
calculation goes on where it stopped.

    edges = np.arange(0, 60.01, 0.01)

    def profile(hits):
        load = wall_load(hits, scene)
        return np.histogram(load.s, edges, weights=load.power)[0]

    light = direct_light_in_parts(profile, sources, table, scene, current=1.0, h_res=5e-4,
                                  folder="light_parts")
    light.value / np.diff(edges)        # [W/m]
"""

from __future__ import annotations

import hashlib
import os
import uuid
import zipfile
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

import numpy as np

from .. import __version__
from .direct import direct_light
from .heat import WallLoad
from .scene import Scene


@dataclass
class LightSum:
    """What ``direct_light_in_parts`` gives."""

    value: object              # sum of what the function returned for the parts
    power: float = 0.0         # of all rays on the wall [W]
    photons: float = 0.0       # [1/s]
    lost_power: float = 0.0    # of rays that hit nothing [W]
    lost_photons: float = 0.0
    rays: int = 0              # on the wall
    parts: int = 0


def _update(h, x):
    """Feed the inputs of a calculation to a hash."""
    if isinstance(x, np.ndarray):
        h.update(f"{x.dtype}{x.shape}".encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif is_dataclass(x) and not isinstance(x, type):
        for f in fields(x):
            _update(h, getattr(x, f.name))
    elif isinstance(x, Scene):
        for v in (x.tags, x.parts, x.objects, [o for o, _ in x.unions], x.vertex_data):
            _update(h, v)
    elif isinstance(x, dict):
        for k, v in x.items():
            h.update(repr(k).encode())
            _update(h, v)
    elif isinstance(x, (list, tuple)):
        h.update(f"[{len(x)}".encode())
        for v in x:
            _update(h, v)
    else:
        h.update(repr(x).encode())


def _flat(value) -> dict:
    """The arrays of a value: "name" to add up, "name.s" and so on of a WallLoad to join."""
    out = {}
    for k, v in (value if isinstance(value, dict) else {"": value}).items():
        if not isinstance(k, str) or "/" in k:
            raise TypeError(f"the names of the results must be text without a slash, not {k!r}")
        if isinstance(v, WallLoad):
            out |= {f"join/{k}/{f.name}": np.asarray(getattr(v, f.name)) for f in fields(v)}
            continue
        a = None if isinstance(v, (tuple, list)) else np.asarray(v)
        if a is None or a.dtype.kind not in "iuf":
            raise TypeError("the function must return an array or a number to add up, a WallLoad, or "
                            f"a dictionary of these, not {type(v).__name__} (np.histogram returns "
                            "two things: take [0])")
        out[f"add/{k}"] = a.astype(float)
    return out


def _value(sums: dict):
    out, single = {}, False
    for key, a in sums.items():
        how, k, *name = key.split("/")
        single = k == ""
        if how == "add":
            out[k] = a
        else:
            out.setdefault(k, {})[name[0]] = np.concatenate(a)
    out = {k: WallLoad(**v) if isinstance(v, dict) else v for k, v in out.items()}
    return out[""] if single and len(out) == 1 else out


class _Parts:
    """Takes the parts from ``direct_light``: reads, saves and adds up."""

    def __init__(self, reduce, folder, inputs, progress):
        self.reduce, self.progress = reduce, progress
        self.folder = None if folder is None else Path(folder)
        self.sums, self.totals, self.n = {}, np.zeros(5), 0
        self.first = None
        if self.folder is None:
            return
        h = hashlib.sha256()
        _update(h, inputs)
        key, note = h.hexdigest(), self.folder / "inputs.txt"
        self.folder.mkdir(parents=True, exist_ok=True)
        if note.exists():
            if note.read_text() != key:
                raise ValueError(f"{self.folder} belongs to another calculation (other sources, wall, "
                                 "options or version of Shinku): use a new folder")
        elif any(self.folder.iterdir()):
            raise ValueError(f"{self.folder} is not empty and has no parts of a calculation: use a "
                             "new folder")
        else:
            note.write_text(key)

    def _path(self, i):
        return self.folder / f"part_{i:05d}.npz"

    def begin(self, i, count):
        """State after part i if it is there already, else None."""
        self.count = count
        if self.folder is None or not self._path(i).exists():
            return None
        try:
            with np.load(self._path(i)) as f:
                d = {k: f[k] for k in f.files}
            state, totals = d.pop("state"), d.pop("totals")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None                                 # damaged: again
        if i == 0:
            self.first = d                              # again, to compare
            return None
        self._add(i, d, totals)
        return int(state[0]), int(state[1])

    def end(self, i, hits, *state):
        """Part i has been traced; state: what ``direct_light`` counts over the parts."""
        d = _flat(self.reduce(hits))
        totals = np.array([hits.power.sum(), hits.photons.sum(), hits.lost_power, hits.lost_photons,
                           len(hits)], dtype=float)
        if self.first is not None and i == 0:
            old = self.first
            if d.keys() != old.keys() or any(
                    d[k].shape != old[k].shape
                    or not np.allclose(d[k], old[k], rtol=1e-9, equal_nan=True,
                                       atol=1e-12 * np.abs(old[k]).max(initial=0)) for k in d):
                raise ValueError("the function gives something else than the parts in "
                                 f"{self.folder}: use a new folder")
        elif self.folder is not None:
            part = self.folder / f"{uuid.uuid4().hex}.tmp"
            with open(part, "wb") as f:
                np.savez(f, state=np.array(state), totals=totals, **d)
            os.replace(part, self._path(i))             # complete or not there
        self._add(i, d, totals)

    def _add(self, i, d, totals):
        if self.n and d.keys() != self.sums.keys():
            raise ValueError("the function must return the same names for every part")
        for k, a in d.items():
            if k.startswith("join/"):
                self.sums.setdefault(k, []).append(a)
            elif k not in self.sums:
                self.sums[k] = a.copy()
            elif self.sums[k].shape != a.shape:
                raise ValueError("the function must return arrays of the same shape for every part "
                                 f"({self.sums[k].shape} and {a.shape}): give a histogram fixed edges")
            else:
                self.sums[k] = self.sums[k] + a
        self.totals += totals
        self.n += 1
        if self.progress is not None:
            self.progress(i + 1, self.count)


def direct_light_in_parts(reduce, src, table, wall, current: float = 1.0, *, folder=None,
                          progress=None, **options) -> LightSum:
    """The rays of ``direct_light(src, table, wall, current, **options)``, summed part by part.

    reduce: function that gets the ``Hits`` of a part and returns an array or a number, which are
    added up; or a ``WallLoad`` (for example of a short piece of the wall), which are joined; or a
    dictionary of these. The arrays must have the same shape for every part.
    folder: keeps the sums of every part. The same call again then goes on where the last one stopped.
    Other inputs are refused. The first part is always traced again, to see that ``reduce``
    still gives the same.
    progress: function that gets the number of finished parts and of all.
    options: those of ``direct_light``, except for ``method="montecarlo"``. chunk: rays per part."""
    if options.get("method", "auto") != "auto":
        raise ValueError('only for method="auto"; with method="montecarlo" average over seeds')
    scene = wall if isinstance(wall, Scene) else Scene.from_wall(wall)
    parts = _Parts(reduce, folder, [__version__, src, table, scene, float(current),
                                    dict(sorted(options.items()))], progress)
    rest = direct_light(src, table, scene, current, _parts=parts, **options)
    if parts.n == 0:
        parts.count = 1
        parts.end(0, rest, 0, 0)
    p = parts.totals
    return LightSum(_value(parts.sums), *map(float, p[:4]), int(p[4]), parts.n)
