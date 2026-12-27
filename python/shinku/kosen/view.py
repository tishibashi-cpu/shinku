"""Look at a wall: longitudinal cuts, cross-sections and 3D in a browser.

``write_html`` makes one HTML file that works without a network connection:
cuts along the beam axis, the cross-section at any s, a 3D view, the problems
found by ``check_wall`` and, with a second wall, where the two differ
(``compare``). On the command line::

    shinku-wallview chamber.wall3d --up=-y
    shinku-wallview new.wall3d --compare old.wall3d -o new.html

The numbers shown are the x, y and s of the wall file. The pictures are drawn
with "up" at the top (``Wall3D.up``), so that they look like the chamber.

In a ring, the part before the start of the lattice is at the end of the wall
file. A range that starts below 0 shows it at negative s (``s - length``)::

    shinku-wallview ring.wall3d --range -4 4
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import warnings
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np

from .builder import check_wall
from .wall3d import S_TOL, TWO_PI, Wall3D, _merge, check_up


def _b64(a, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def _load(wall):
    if isinstance(wall, Wall3D):
        return wall, "wall"
    return Wall3D.read(wall), Path(wall).name


def _unroll(wall: Wall3D, s_range):
    """(wall, length): for a range that starts below 0, a wall whose main
    chamber starts at 0 is taken as a ring, of the length at which the main
    chamber ends, and is repeated at s - length. Otherwise (wall, None)."""
    if s_range is None:
        return wall, None
    if not s_range[0] < s_range[1]:
        raise ValueError(f"the range {s_range[0]:g} to {s_range[1]:g} is empty: "
                         "the smaller s comes first")
    length, whole = None, wall
    if s_range[0] < -S_TOL:
        whole = wall.unrolled()
    if whole is not wall:
        length = max(q.s for q in wall.sections if not q.sub)
        wall = whole
    lo = min((q.s for q in wall.sections), default=0.0)
    hi = max((q.s for q in wall.sections), default=0.0)
    if s_range[0] < lo - S_TOL or s_range[1] > hi + S_TOL:
        warnings.warn(f"the range {s_range[0]:g} to {s_range[1]:g} m goes beyond the wall, "
                      f"which reaches from {lo:g} to {hi:g} m", stacklevel=3)
    return wall, length


def _tubes(wall: Wall3D, s_range):
    """Tubes with two sections or more that reach into s_range, with one
    section kept outside each end of it."""
    out = []
    for sub, secs in wall.tubes():
        s = np.array([q.s for q in secs])
        if s_range is not None:
            i = max(int(np.searchsorted(s, s_range[0], side="right")) - 1, 0)
            j = min(int(np.searchsorted(s, s_range[1], side="left")) + 1, len(s))
            if s[-1] <= s_range[0] or s[0] >= s_range[1]:
                continue
            secs = secs[i:j]
        if len(secs) > 1:
            out.append((sub, secs))
    if not out:
        raise ValueError("no wall in this range of s")
    return out


def _payload(wall: Wall3D, name, s_range, length) -> dict:
    tubes = _tubes(wall, s_range)
    index = {n: i for i, n in enumerate(dict.fromkeys(q.shape for _, t in tubes for q in t))}
    shapes = []
    for n in index:
        shp = wall.shapes[n]
        a, p = shp.polar()
        shapes.append({"name": n, "r0": [1e3 * float(v) for v in shp.r0],
                       "a": _b64(a, "<f4"), "p": _b64(1e3 * p, "<f4")})
    problems = []
    for q in check_wall(wall):
        m = re.search(r"\bs = ([-+.\deE]+)", q.where)
        s = float(m.group(1)) if m else None
        m = re.match(r"shape '(.*)'$", q.where)
        if m and m.group(1) in index:
            s = next(x.s for _, t in tubes for x in t if x.shape == m.group(1))
        elif m or (s is not None and s_range and not s_range[0] <= s <= s_range[1]):
            continue
        problems.append({"level": q.level, "where": q.where, "message": q.message, "s": s})
    return {"name": name, "up": wall.up, "length": length, "shapes": shapes, "problems": problems,
            "tubes": [{"name": sub, "s": _b64([q.s for q in t], "<f8"),
                       "shape": [index[q.shape] for q in t],
                       "names": [q.name for q in t]} for sub, t in tubes]}


# ---- comparison -----------------------------------------------------------------

@dataclass
class Difference:
    """Largest distance [m] between the outlines of two walls at places s,
    and where it is in the cross-section."""
    s: np.ndarray
    distance: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def places(self, tol=5e-5) -> list:
        """Stretches with differences above tol: dicts with s0, s1, and s,
        distance, x, y of the largest one; the largest first."""
        out, i, n = [], 0, len(self.s)
        while i < n:
            if self.distance[i] <= tol:
                i += 1
                continue
            j = i
            while j + 1 < n and self.distance[j + 1] > tol:
                j += 1
            k = i + int(np.argmax(self.distance[i:j + 1]))
            out.append({"s0": float(self.s[i]), "s1": float(self.s[j]), "s": float(self.s[k]),
                        "distance": float(self.distance[k]),
                        "x": float(self.x[k]), "y": float(self.y[k])})
            i = j + 1
        return sorted(out, key=lambda q: -q["distance"])


class _Cuts:
    """Cross-sections of the vacuum of a wall."""

    def __init__(self, wall, tubes, n=360):
        self.wall, self.tubes = wall, tubes
        self.s = [np.array([q.s for q in t]) for _, t in tubes]
        self.base = TWO_PI * np.arange(n) / n

    def active(self, s):
        """(tube, section before s) of the tubes at s (no section is at s)."""
        return [(i, int(np.searchsorted(ss, s)) - 1) for i, ss in enumerate(self.s)
                if ss[0] < s < ss[-1]]

    def key(self, s):
        """Equal for two walls that are the same around s."""
        out = []
        for i, k in self.active(s):
            for q in self.tubes[i][1][k:k + 2]:
                shp = self.wall.shapes[q.shape]
                out.append((q.s, shp.absolute, tuple(shp.r0), np.asarray(shp.verts).tobytes()))
        return out

    def outline(self, s):
        """Points of the outline of the vacuum, and its segments (a, b)."""
        parts = []
        for i, k in self.active(s):
            a, b = self.tubes[i][1][k:k + 2]
            f = (s - a.s) / (b.s - a.s)
            sa, sb = self.wall.shapes[a.shape], self.wall.shapes[b.shape]
            parts.append((sa, sb, f, (1 - f) * sa.r0 + f * sb.r0))

        def radius(part, th):
            return (1 - part[2]) * part[0].radius(th) + part[2] * part[1].radius(th)

        points, seg_a, seg_b = [], [], []
        for i, part in enumerate(parts):
            th = _merge(np.concatenate([self.base, part[0].polar()[0], part[1].polar()[0]]))
            p = part[3] + radius(part, th)[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
            free = np.ones(len(p), dtype=bool)
            for j, other in enumerate(parts):
                if j != i:
                    d = p - other[3]
                    free &= np.hypot(*d.T) > radius(other, np.arctan2(d[:, 1], d[:, 0])) - 1e-9
            points.append(p[free])
            use = free | np.roll(free, -1)
            seg_a.append(p[use])
            seg_b.append(np.roll(p, -1, axis=0)[use])
        if not parts:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))
        return np.concatenate(points), np.concatenate(seg_a), np.concatenate(seg_b)


def _farthest(p, a, b):
    """The point of p farthest from the segments a-b: (distance, point)."""
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-30)
    along = p @ d.T - (a * d).sum(1)                    # (p - a) . d
    t = np.clip(along / dd, 0.0, 1.0)
    r2 = (p * p).sum(1)[:, None] + (a * a).sum(1) - 2 * (p @ a.T) + t * (t * dd - 2 * along)
    near = np.argmin(r2, axis=1)
    r = np.hypot(*(p - a[near] - t[np.arange(len(p)), near][:, None] * d[near]).T)
    k = int(np.argmax(r))
    return float(r[k]), p[k]


def compare(wall: Wall3D, other: Wall3D, s_range=None) -> Difference:
    """Largest distance between the outlines of two walls along s, both ways
    (a point of one from the outline of the other), between every two
    neighbouring sections of either wall. Only where both have a wall. A
    s_range that starts below 0 continues into the end of a ring."""
    return _compare(_unroll(wall, s_range)[0], _unroll(other, s_range)[0], s_range)


def _compare(wall, other, s_range) -> Difference:
    up = {wall.up, other.up}
    if up == {"+y", "-y"}:
        raise ValueError("one wall has up = +y and the other up = -y: these are different frames")
    ta, tb = _tubes(wall, s_range), _tubes(other, s_range)
    a, b = _Cuts(wall, ta), _Cuts(other, tb)
    s = np.unique(np.concatenate(a.s + b.s))
    lo = max(min(q[0] for q in a.s), min(q[0] for q in b.s))
    hi = min(max(q[-1] for q in a.s), max(q[-1] for q in b.s))
    if s_range is not None:
        lo, hi = max(lo, s_range[0]), min(hi, s_range[1])
    if hi <= lo:
        raise ValueError("the two walls have no common range of s")
    s = np.unique(np.concatenate([[lo, hi], s[(s > lo) & (s < hi)]]))
    out = []
    for s0, s1 in zip(s, s[1:]):
        h = s1 - s0
        if h < 1e-6:               # the same step, up to rounding
            continue
        if a.key(0.5 * (s0 + s1)) == b.key(0.5 * (s0 + s1)):
            out += [(s0 + 0.05 * h, 0.0, 0.0, 0.0), (s1 - 0.05 * h, 0.0, 0.0, 0.0)]
            continue
        for f in (0.5,) if h < 1e-3 else (0.05, 0.5, 0.95):
            z = s0 + f * h
            pa, a0, a1 = a.outline(z)
            pb, b0, b1 = b.outline(z)
            if len(pa) == 0 or len(pb) == 0:
                continue
            d, q = max(_farthest(pa, b0, b1), _farthest(pb, a0, a1), key=lambda v: v[0])
            out.append((z, d, *q))
    if not out:
        raise ValueError("the two walls have no common range of s")
    return Difference(*np.array(out).T)


# ---- page -------------------------------------------------------------------------

def write_html(path, wall, other=None, up=None, s_range=None, title=None, tol=5e-5):
    """Write the page. wall, other: a ``Wall3D`` or the path of a wall file;
    other is drawn over the first and compared with it. up: "+y" or "-y", for
    walls that do not say it themselves. s_range: only this part [m]; in a
    ring it may start below 0 (the end of the wall file, at s - length).
    tol [m]: differences that are listed. Returns the ``Difference`` or None."""
    wall, name = _load(wall)
    check_up(up)
    if up is not None and wall.up is not None and up != wall.up:
        raise ValueError(f"the wall says up = {wall.up}, not {up}")
    wall, length = _unroll(wall, s_range)
    data = {"title": title or name, "up": up or wall.up,
            "range": None if s_range is None else [float(v) for v in s_range],
            "walls": [_payload(wall, name, s_range, length)]}
    diff = None
    if other is not None:
        other, name = _load(other)
        if data["up"] and other.up and data["up"] != other.up:
            raise ValueError(f"{name} has up = {other.up}, the first wall {data['up']}: "
                             "these are different frames")
        data["up"] = data["up"] or other.up
        other, length = _unroll(other, s_range)
        diff = _compare(wall, other, s_range)
        data["walls"].append(_payload(other, name, s_range, length))
        data["diff"] = {"s": _b64(diff.s, "<f8"), "d": _b64(1e3 * diff.distance, "<f4"),
                        "tol": 1e3 * tol, "places": diff.places(tol)}
    text = files("shinku.kosen").joinpath("view.html").read_text(encoding="utf-8")
    body = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    Path(path).write_text(text.replace("/*DATA*/null", body), encoding="utf-8")
    return diff


def main(argv=None) -> int:
    """The command ``shinku-wallview``."""
    ap = argparse.ArgumentParser(
        prog="shinku-wallview", description="Show a synrad3d wall file in a browser.")
    ap.add_argument("wall", help="wall file")
    ap.add_argument("--compare", metavar="FILE", help="second wall file, drawn over the first")
    ap.add_argument("--up", choices=["+y", "-y"],
                    help="which way is up, if the file does not say it (write --up=-y)")
    ap.add_argument("--range", nargs=2, type=float, metavar=("S0", "S1"),
                    help="part to show [m]; S0 < 0 for the part of a ring before s = 0")
    ap.add_argument("--tol", type=float, default=0.05, metavar="MM",
                    help="differences that are listed [mm] (0.05)")
    ap.add_argument("-o", "--output", help="HTML file (default: name of the wall file + .html)")
    ap.add_argument("--open", action="store_true", help="open it in the browser")
    a = ap.parse_args(argv)
    out = Path(a.output or Path(a.wall).name + ".html")
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        try:
            diff = write_html(out, a.wall, a.compare, a.up, a.range, tol=1e-3 * a.tol)
        except (OSError, ValueError, NotImplementedError) as e:
            print(f"shinku-wallview: {e}", file=sys.stderr)
            return 1
        finally:
            for text in dict.fromkeys(str(w.message) for w in notes):
                print(f"shinku-wallview: warning: {text}", file=sys.stderr)
    if diff is not None:
        places = diff.places(1e-3 * a.tol)
        print(f"places that differ by more than {a.tol:g} mm: {len(places)}")
        for q in places[:20]:
            print(f"  s = {q['s0']:.5f} to {q['s1']:.5f} m: {1e3 * q['distance']:.3f} mm at "
                  f"s = {q['s']:.5f}, x = {1e3 * q['x']:.2f} mm, y = {1e3 * q['y']:.2f} mm")
    print(f"wrote {out}")
    if a.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
