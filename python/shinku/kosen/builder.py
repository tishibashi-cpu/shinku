"""Build chamber walls from cross-sections along the reference orbit.

``WallBuilder`` places shapes at positions s, with tapers, steps, inserts,
masks, offsets and side chambers, checks the result, and gives a ``Wall3D``:
the wall of a Kosen calculation (``Wall3D.to_scene``) and a synrad3d wall
file (``Wall3D.write``) from the same definition.

All lengths are in metres, x and y in the transverse frame of the reference
orbit, the one of the SAD lattice: (x, y, s) is right-handed, and in the usual
SAD lattice +y points DOWN and +x to the right seen along +s. Drawings mostly
have +y up; see "Coordinates" in docs/geometry.md. Shapes are defined by half
sizes, as apertures from the beam axis.
Between two sections the wall is the one of synrad3d: at each polar angle
about the section's origin the radius changes linearly with s.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np

from .wall3d import TWO_PI, Section, Shape, Wall3D, _merge, check_up

MAX_VERTICES = 99
_SAME = 1e-9            # positions closer than this are the same place [m]


# ---- shapes -----------------------------------------------------------------

def _shape(name, verts, center=(0.0, 0.0)) -> Shape:
    v = np.zeros((len(verts), 5))
    for row, x in zip(v, verts):
        row[:len(x)] = x
    return Shape(name, v, np.array(center, dtype=float))


def _positive(**sizes):
    for k, x in sizes.items():
        if not (math.isfinite(x) and x > 0):
            raise ValueError(f"{k} must be positive, not {x}")


def _mm(x) -> str:
    return f"{1e3 * x:.6g}"


def circle(radius, center=(0.0, 0.0), name=None) -> Shape:
    """Cross section: a circle [m]."""
    _positive(radius=radius)
    return _shape(name or f"circle_{_mm(radius)}", [(0, 0, radius)], center)


def ellipse(half_x, half_y, center=(0.0, 0.0), name=None) -> Shape:
    """Cross section: an ellipse, half width and half height [m]."""
    _positive(half_x=half_x, half_y=half_y)
    return _shape(name or f"ellipse_{_mm(half_x)}x{_mm(half_y)}",
                  [(0, 0, half_x, half_y)], center)


def rectangle(half_x, half_y, corner=0.0, center=(0.0, 0.0), name=None) -> Shape:
    """Rectangle, with corners rounded by the radius `corner`."""
    _positive(half_x=half_x, half_y=half_y)
    small = min(half_x, half_y)
    if not 0 <= corner <= small * (1 + 1e-12):
        raise ValueError(f"corner radius {corner} outside 0 to {small}")
    base = f"{_mm(half_x)}x{_mm(half_y)}"
    if corner == 0:
        return _shape(name or f"rect_{base}", [(half_x, half_y)], center)
    c = min(corner, small)
    v = [(half_x, half_y - c), (half_x - c, half_y, c)]
    if half_y > c:
        v.insert(0, (half_x, 0.0))
    if half_x > c:
        v.append((0.0, half_y))
    return _shape(name or f"rect_{base}r{_mm(c)}", v, center)


def racetrack(half_x, half_y, center=(0.0, 0.0), name=None) -> Shape:
    """Two half circles joined by straight lines."""
    return rectangle(half_x, half_y, min(half_x, half_y), center,
                     name or f"race_{_mm(half_x)}x{_mm(half_y)}")


def polygon(points, center=(0.0, 0.0), name="polygon") -> Shape:
    """Closed polygon through points (x, y), given relative to the reference
    orbit in either direction of rotation. `center` is the point from which
    the radius is measured; every point of the outline must be visible from
    it."""
    p = np.asarray(points, dtype=float)[:, :2] - np.asarray(center, dtype=float)
    if len(p) > 1 and np.allclose(p[0], p[-1], atol=1e-12, rtol=0):
        p = p[:-1]
    if len(p) < 3:
        raise ValueError("a polygon needs three points")
    x, y = p.T
    if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0:
        p = p[::-1]
    return _shape(name, p, center)


def shifted(shape: Shape, dx=0.0, dy=0.0, name=None) -> Shape:
    """The same cross section moved by dx, dy [m], together with its origin."""
    d = np.array([dx, dy], dtype=float)
    v = np.array(shape.verts, dtype=float)
    if shape.absolute:
        v[:, :2] += d
    return Shape(name or shape.name, v, shape.r0 + d, shape.absolute)


def cut(shape: Shape, x_min=None, x_max=None, y_min=None, y_max=None, name=None,
        tol=1e-5) -> Shape:
    """The part of a shape inside straight limits, for example a mask that
    stands into the aperture: ``cut(circle(0.04), x_max=0.03)``. The limits
    are relative to the reference orbit; the shape's origin must stay
    inside. Curves become polygons within `tol`."""
    limits = [(0, 1.0, x_max), (0, -1.0, x_min), (1, 1.0, y_max), (1, -1.0, y_min)]
    limits = [(axis, sign, sign * (at - shape.r0[axis]))
              for axis, sign, at in limits if at is not None]
    if any(d <= 0 for _, _, d in limits):
        raise ValueError("the origin of the shape is outside the limits")
    if len(limits) == 0:
        return shape
    p = shape.outline()
    for axis, sign, d in limits:                # clip the polygon at one line at a time
        h = sign * p[:, axis] - d
        out = []
        for a, b, ha, hb in zip(p, np.roll(p, -1, axis=0), h, np.roll(h, -1)):
            if ha <= 0:
                out.append(a)
            if (ha < 0 < hb) or (hb < 0 < ha):
                out.append(a + (b - a) * ha / (ha - hb))
        p = np.array(out)
    return _polygon_shape(name or shape.name + "_cut", p, shape.r0, tol)


def inset(shape: Shape, depth, name=None, tol=1e-6) -> Shape:
    """The outline moved inwards by `depth` all around, for example a gasket
    that stands into the chamber: ``modify(s0, s1, lambda q: inset(q,
    1e-4))``. Corners stay sharp. Circles, rectangles and outlines whose
    arcs join smoothly keep their arcs; others become polygons within `tol`
    (more if that takes too many vertices)."""
    _positive(depth=depth)
    name = name or f"{shape.name}_in{_mm(depth)}"
    v = np.array(shape.verts, dtype=float).reshape(-1, 5)
    if len(v) == 1 and not shape.absolute and not v[0, :2].any() and v[0, 3] in (0, v[0, 2]):
        return circle(v[0, 2] - depth, shape.r0, name)
    exact = _inset_arcs(shape, v, depth)
    if exact is not None:
        return Shape(name, exact, shape.r0.copy(), shape.absolute)
    p = shape.outline(math.radians(0.5))
    q = _inset_polygon(p, depth)
    return _polygon_shape(name, q, shape.r0, tol)


def _inset_polygon(p, depth):
    """Lines of a counter-clockwise polygon moved to the left; lines that
    vanish are left out."""
    d = np.roll(p, -1, axis=0) - p
    d /= np.hypot(*d.T)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    c = (n * p).sum(1) + depth                        # line i: n . x = c
    while len(c) > 2:
        # corner i: lines i - 1 and i
        n0, c0 = np.roll(n, 1, axis=0), np.roll(c, 1)
        det = n0[:, 0] * n[:, 1] - n0[:, 1] * n[:, 0]
        flat = np.abs(det) < 1e-9
        det = np.where(flat, 1.0, det)
        q = np.stack([c0 * n[:, 1] - c * n0[:, 1], n0[:, 0] * c - n[:, 0] * c0], axis=1) \
            / det[:, None]
        q[flat] = (n * c[:, None] + d * (d * p).sum(1)[:, None])[flat]
        length = ((np.roll(q, -1, axis=0) - q) * d).sum(1)
        k = int(np.argmin(length))
        if length[k] >= -1e-12:
            return q
        n, c, d, p = (np.delete(x, k, axis=0) for x in (n, c, d, p))
    raise ValueError("nothing is left of the shape")


def _inset_arcs(shape, v, depth):
    """The vertices of a shape of lines and circular arcs, moved inwards; None
    if an arc meets its neighbour at a corner or is not circular."""
    if len(v) == 1 or np.any(v[:, 3] != 0):
        return None
    r0 = shape.r0 if shape.absolute else np.zeros(2)
    x, y = (v[:, :2] - r0).T
    quarter, up, right = bool(np.all(x >= 0) and np.all(y >= 0)), np.all(y >= 0), np.all(x >= 0)
    closed = not (up or right)
    if not closed:                 # ends on the mirror lines, or a line across them
        ends = [(y[0], x[-1])] if quarter else [(y[0], y[-1])] if up else [(x[0], x[-1])]
        if np.any(np.abs(ends) > 1e-12):
            return None
    p, n = np.stack([x, y], axis=1), len(v)
    begin, end, turn = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    for i in range(0 if closed else 1, n):     # the segment before vertex i
        a, b = p[i - 1], p[i]
        d = b - a
        if not d.any():
            return None
        if v[i, 2] == 0:
            begin[i] = end[i] = d / np.hypot(*d)
            continue
        radius, half = abs(v[i, 2]), 0.5 * np.hypot(*d)
        h = math.sqrt(max(radius**2 - half**2, 0.0)) * np.array([-d[1], d[0]]) / (2 * half)
        near, far = sorted((0.5 * (a + b) + h, 0.5 * (a + b) - h), key=lambda q: np.hypot(*q))
        c = near if v[i, 2] > 0 else far
        turn[i] = 1.0 if (a[0] - c[0]) * (b[1] - c[1]) > (a[1] - c[1]) * (b[0] - c[0]) else -1.0
        begin[i], end[i] = (turn[i] * np.array([-(q - c)[1], (q - c)[0]]) / radius
                            for q in (a, b))
    out = v.copy()
    for i in range(n):
        t0 = end[i] if closed or i > 0 else begin[1] * _mirror(quarter or up)
        j = (i + 1) % n
        t1 = begin[j] if closed or i < n - 1 else end[i] * _mirror(up and not quarter)
        cross, dot = t0[0] * t1[1] - t0[1] * t1[0], t0 @ t1
        if abs(cross) > 1e-6 and ((closed or i > 0) and v[i, 2] or
                                  (closed or i < n - 1) and v[j, 2]):
            return None
        if dot < -0.999:
            return None
        nrm = np.array([-t0[1] - t1[1], t0[0] + t1[0]]) / (1 + dot)
        out[i, :2] += depth * nrm
    r = np.abs(v[:, 2]) - depth * turn
    if np.any((v[:, 2] != 0) & (r <= 0)):
        return None
    out[:, 2] = np.where(v[:, 2] != 0, np.sign(v[:, 2]) * r, 0.0)
    # segments that turned round
    q, m = out[:, :2], range(0 if closed else 1, n)
    if any((q[i] - q[i - 1]) @ (v[i, :2] - v[i - 1, :2]) <= 0 for i in m):
        return None
    return out


def _mirror(x_axis):
    """Factor for the direction of travel on the other side of a mirror line."""
    return np.array([-1.0, 1.0]) if x_axis else np.array([1.0, -1.0])


def interpolated(a: Shape, b: Shape, f: float, name=None, tol=1e-5) -> Shape:
    """The outline at the fraction f of the way from a to b."""
    if a is b or f <= 0:
        return a
    if f >= 1:
        return b
    if _same_shape(replace(b, r0=a.r0, _polar=None), a):         # moves only
        return Shape(name or a.name, a.verts, (1 - f) * a.r0 + f * b.r0, a.absolute) \
            if not a.absolute else shifted(a, *(f * (b.r0 - a.r0)), name=name)
    grid = TWO_PI * np.arange(720) / 720
    th = _merge(np.concatenate([grid, a.polar()[0], b.polar()[0]]))
    r = (1 - f) * a.radius(th) + f * b.radius(th)
    p = r[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
    return _polygon_shape(name or f"{a.name}~{b.name}", p, (1 - f) * a.r0 + f * b.r0, tol)


def _same_shape(a: Shape, b: Shape) -> bool:
    return a.absolute == b.absolute and a.verts.shape == b.verts.shape and \
        bool(np.array_equal(a.verts, b.verts)) and bool(np.array_equal(a.r0, b.r0))


def _polygon_shape(name, p, r0, tol) -> Shape:
    """Polygon with the fewest vertices within tol of the points p, and at
    most MAX_VERTICES (raising tol as needed)."""
    q = _simplify(p, tol)
    while len(q) > MAX_VERTICES:
        tol *= 1.25
        q = _simplify(p, tol)
    return _shape(name, q, r0)


def _farthest(e) -> int:
    """The first of the largest values; rounding does not decide between equal ones, so that the
    polygon is the same with every numpy and processor."""
    return int(np.argmax(e >= e.max() - 1e-12))


def _simplify(p, tol):
    """Douglas-Peucker on a closed polygon."""
    p = np.roll(p, -_farthest(np.hypot(*p.T)), axis=0)
    i1 = _farthest(np.hypot(*(p - p[0]).T))
    ring = np.vstack([p, p[:1]])
    keep = {0, i1}
    stack = [(0, i1), (i1, len(p))]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        d = ring[j] - ring[i]
        q = ring[i + 1:j] - ring[i]
        n2 = d @ d
        t = np.clip(q @ d / n2, 0, 1) if n2 > 0 else np.zeros(len(q))
        e = np.hypot(*(q - t[:, None] * d).T)
        k = _farthest(e)
        if e[k] > tol:
            k += i + 1
            keep.add(k)
            stack += [(i, k), (k, j)]
    return p[sorted(keep)]


# ---- checks -----------------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    """Something found by ``check_wall``."""

    level: str               # "error": the wall is not usable; "warning": look at it
    where: str
    message: str

    def __str__(self):
        return f"{self.level}: {self.where}: {self.message}"


class WallError(ValueError):
    """The wall cannot be used; the message lists the problems."""


def check_shape(shape: Shape) -> list:
    """The problems of one cross section, a list of ``Problem``."""
    out = []

    def bad(message, level="error"):
        out.append(Problem(level, f"shape {shape.name!r}", message))

    v = np.array(shape.verts, dtype=float).reshape(-1, 5)
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(shape.r0))):
        bad("not all numbers are finite")
        return out
    if len(v) == 0:
        bad("no vertices")
        return out
    if len(v) > MAX_VERTICES:
        bad(f"{len(v)} vertices, more than {MAX_VERTICES}", "warning")
    if len(v) > 1:
        w = v.copy()
        if shape.absolute:
            w[:, :2] -= shape.r0
        x, y = w[:, 0], w[:, 1]
        whole = not (np.all(x >= 0) or np.all(y >= 0))
        for i in range(0 if whole else 1, len(w)):
            rx, ry, tilt = w[i, 2:]
            if rx == 0:
                continue
            d = w[i, :2] - w[i - 1, :2]
            c, s = math.cos(tilt), math.sin(tilt)
            dx, dy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            half = 0.5 * math.hypot(dx / rx, dy / (ry or rx))
            if half > 1 + 1e-6:
                bad(f"the arc to vertex {i + 1} is too small to reach it")
    p = shape.outline()
    r = np.hypot(*p.T)
    if len(p) < 3 or r.min() <= 1e-9:
        bad("the origin is on the outline")
        return out
    a = np.arctan2(p[:, 1], p[:, 0])
    da = (np.roll(a, -1) - a + math.pi) % TWO_PI - math.pi
    turn = round(da.sum() / TWO_PI)
    if turn == 0:
        bad("the origin is outside the outline")
    elif turn < 0:
        bad("the vertices are clockwise")
    elif da.min() < -1e-9:
        k = int(np.argmin(da))
        bad("part of the outline is hidden from the origin, near "
            f"({p[k, 0] + shape.r0[0]:.5f}, {p[k, 1] + shape.r0[1]:.5f})")
    return out


def _at_step(tubes, own, s) -> bool:
    return any(abs(a.s - s) <= 1e-6 and abs(b.s - s) <= 1e-6 and a.shape != b.shape
               for _, secs in tubes if secs is not own for a, b in zip(secs, secs[1:]))


def _dense(shape: Shape):
    """Points on the outline, relative to the reference orbit."""
    th = _merge(np.concatenate([TWO_PI * np.arange(360) / 360, shape.polar()[0]]))
    return shape.r0 + shape.radius(th)[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)


def check_wall(wall: Wall3D, length=None) -> list:
    """Problems of a wall. length: circumference or length of the lattice;
    the main chamber must then reach from 0 to it."""
    out = []

    def add(level, where, message):
        out.append(Problem(level, where, message))

    if not wall.sections:
        return [Problem("error", "wall", "no sections")]
    used = dict.fromkeys(x.shape for x in wall.sections)
    for n in used:
        out += check_shape(wall.shapes[n])
    broken = {p.where for p in out if p.level == "error"}
    try:
        tubes = wall.tubes()
    except ValueError as e:
        add("error", "wall", str(e))
        return out
    for sub, secs in tubes:
        what = f"side chamber {sub!r}" if sub else "main chamber"
        if len(secs) < 2:
            add("warning", f"{what}, s = {secs[0].s:g}", "only one section")
        s = np.array([x.s for x in secs])
        for x in s[2:][(s[2:] - s[:-2]) <= _SAME]:
            add("warning", f"{what}, s = {x:g}", "more than two sections at one place")
        if length is not None and (s[0] < -_SAME or s[-1] > length + _SAME):
            add("error", what, f"sections outside 0 to {length:g}")
        if length is not None and not secs[0].edge and \
                (s[0] > _SAME or s[-1] < length - _SAME):
            add("error", what, f"reaches from {s[0]:g} to {s[-1]:g}, not 0 to {length:g}")
    if broken:
        return out
    for sub, secs in tubes:
        if not secs[0].edge:
            continue
        for x in secs:
            shp = wall.shapes[x.shape]
            p = _dense(shp)
            inside = np.zeros(len(p), dtype=bool)
            touches = False
            for sub2, secs2 in tubes:
                if secs2 is secs or len(secs2) < 2:
                    continue
                # at a step, the ends belong to the chamber outside the side chamber
                out_ = {"START": -1e-7, "END": 1e-7}.get(x.edge, 0.0)
                at = float(np.clip(x.s + out_, secs2[0].s, secs2[-1].s))
                if abs(at - x.s) > 2e-7:
                    continue
                rp, rw = wall.radius_at(secs2, np.full(len(p), at), p[:, 0], p[:, 1])
                inside |= np.nan_to_num(rp, nan=np.inf) <= np.nan_to_num(rw, nan=0.0) + 1e-9
                # the other way round, for one that surrounds or crosses it
                k = int(np.clip(np.searchsorted([q.s for q in secs2], x.s) - 1, 0,
                                len(secs2) - 2))
                if secs2[k].s <= x.s <= secs2[k + 1].s:
                    for near in (secs2[k], secs2[k + 1]):
                        q = _dense(wall.shapes[near.shape]) - shp.r0
                        touches |= bool(np.any(np.hypot(*q.T) < shp.radius(
                            np.arctan2(q[:, 1], q[:, 0])) - 1e-9))
            where = f"side chamber {sub!r}, s = {x.s:g}"
            if not (inside.any() or touches):
                add("error", where, "does not touch another chamber")
            elif x.edge and _at_step(tubes, secs, x.s):
                add("warning", where, "ends exactly at a step of another chamber: synrad3d "
                                      "sees a wall there; let it reach 0.1 mm further")
            elif x.edge and not inside.all():
                add("warning", where, "open end: light can leave there; close it with a "
                                      "taper into the main chamber")
    return out


# ---- builder ------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class _Placed:
    s: float
    shape: Shape
    name: str = ""


class WallBuilder:
    """Sections of a chamber. Methods return the builder, so calls can be
    chained. Two sections at one place make a step; the order of the calls
    is the order along s there.

    All x and y are those of the lattice. up: which of "+y" and "-y" points
    up in the real chamber. No number is changed by it: it is written to the
    wall file and used to draw the wall the right way up. ``insert_profile``
    sets it from the CAD part if it is not given."""

    def __init__(self, up=None):
        check_up(up)
        self.up = up
        self._main: list = []
        self._subs: list = []           # (name, [placed])
        self._joints: list = []         # (s, name)

    @classmethod
    def from_wall(cls, wall: Wall3D) -> "WallBuilder":
        """Continue from an existing wall, for example a file."""
        b = cls(wall.up)
        b._joints = list(wall.joints)
        for sub, secs in wall.tubes():
            placed = [_Placed(x.s, wall.shapes[x.shape], x.name) for x in secs]
            if sub == "" and not secs[0].edge:
                b._main = placed
            elif secs[0].edge:
                b._subs.append((sub, placed))
            else:
                raise ValueError(f"side chamber {sub!r} without START and END")
        return b

    # -- main chamber

    def add(self, s, shape: Shape, name="") -> "WallBuilder":
        """Place one section."""
        new = _Placed(float(s), shape, name)
        i = len(self._main)
        while i and self._main[i - 1].s > new.s:
            i -= 1
        self._main.insert(i, new)
        return self

    def pipe(self, s0, s1, shape: Shape, name="") -> "WallBuilder":
        """Constant cross-section from s0 to s1."""
        return self.taper(s0, s1, shape, shape, name)

    def taper(self, s0, s1, start: Shape, end: Shape, name="") -> "WallBuilder":
        """Linear change from one shape at s0 to another at s1."""
        if not s1 > s0:
            raise ValueError(f"s1 = {s1} is not after s0 = {s0}")
        return self.add(s0, start, name).add(s1, end, name)

    def at(self, s, side="after") -> Shape:
        """The main chamber's shape at s; at a step, the one before or after."""
        m = self._main
        if side not in ("before", "after"):
            raise ValueError("side must be 'before' or 'after'")
        if not m or s < m[0].s - _SAME or s > m[-1].s + _SAME:
            raise ValueError(f"no main chamber at s = {s}")
        here = [q for q in m if abs(q.s - s) <= _SAME]
        if here:
            return here[0 if side == "before" else -1].shape
        k = max(i for i, q in enumerate(m) if q.s < s)
        a, b = m[k], m[k + 1]
        return interpolated(a.shape, b.shape, (s - a.s) / (b.s - a.s))

    def insert(self, s0, s1, sections, name="") -> "WallBuilder":
        """Replace the main chamber between s0 and s1 by sections
        [(ds, shape), ...], with ds from s0. The chamber outside keeps its
        shape; where the first or last inserted section differs from it, or
        lies inside the range, the wall steps or tapers to it."""
        s0, s1 = float(s0), float(s1)
        if not s1 > s0:
            raise ValueError(f"s1 = {s1} is not after s0 = {s0}")
        new = [_Placed(s0 + ds, shp, name) for ds, shp in sections]
        if any(q.s < s0 - _SAME or q.s > s1 + _SAME for q in new):
            raise ValueError("inserted sections outside the range")
        if any(b.s < a.s for a, b in zip(new, new[1:])):
            raise ValueError("inserted sections are not in order")
        first, last = self.at(s0, "before"), self.at(s1, "after")
        new = _join([_Placed(s0, first, name)], new)
        new = _join(new, [_Placed(s1, last, name)])
        self._main = [q for q in self._main if q.s < s0 - _SAME] + new + \
                     [q for q in self._main if q.s > s1 + _SAME]
        return self

    def modify(self, s0, s1, change, ramp=(0.0, 0.0), name="") -> "WallBuilder":
        """Apply ``change(shape) -> shape`` to the main chamber between s0
        and s1, for example a mask: ``modify(3, 3.2, lambda q: cut(q,
        x_max=0.03), ramp=(0.05, 0.02))``. ramp: lengths before s0 and
        after s1 over which the chamber tapers to the changed shape; 0 is a
        step."""
        r0, r1 = ramp
        if r0 < 0 or r1 < 0:
            raise ValueError("ramp lengths must not be negative")
        a, b = s0 - r0, s1 + r1
        inner = [(s0, self.at(s0, "after"))] + \
                [(q.s, q.shape) for q in self._main if s0 + _SAME < q.s < s1 - _SAME] + \
                [(s1, self.at(s1, "before"))]
        done = {}
        for _, q in inner:                       # one new shape for one old shape
            done.setdefault(id(q), change(q))
        return self.insert(a, b, [(s - a, done[id(q)]) for s, q in inner], name)

    def shift(self, s0, s1, dx=0.0, dy=0.0) -> "WallBuilder":
        """Move the main chamber between s0 and s1 sideways. dx, dy: a
        number, or the values at (s0, s1) with a linear change between."""
        def value(d, s):
            if np.ndim(d) == 0:
                return float(d)
            return d[0] + (d[1] - d[0]) * (s - s0) / (s1 - s0)

        inner = [(s0, self.at(s0, "after"))] + \
                [(q.s, q.shape) for q in self._main if s0 + _SAME < q.s < s1 - _SAME] + \
                [(s1, self.at(s1, "before"))]
        return self.insert(s0, s1, [(s - s0, shifted(q, value(dx, s), value(dy, s)))
                                    for s, q in inner])

    def joint(self, s, name="") -> "WallBuilder":
        """Note that two flanges meet at s (``Wall3D.joints``). It changes no
        wall; ``shinku.kosen.joints`` looks for light there."""
        self._joints.append((float(s), name))
        return self

    # -- side chambers

    def side_chamber(self, name, sections) -> "WallBuilder":
        """A chamber beside the main one, from the first to the last of
        sections [(s, shape), ...]: an antechamber, a pump port. The vacuum
        is the union, so its shapes must overlap the main chamber (a shared
        edge alone leaves a wall there); both ends should lie inside it."""
        _name_ok(name, "side chamber")
        if not name:
            raise ValueError("a side chamber needs a name")
        placed = [_Placed(float(s), shp) for s, shp in sections]
        if len(placed) < 2 or any(b.s < a.s for a, b in zip(placed, placed[1:])):
            raise ValueError("a side chamber needs two or more sections in order")
        for other, q in self._subs:
            if other == name and placed[0].s <= q[-1].s and q[0].s <= placed[-1].s:
                raise ValueError(f"side chamber {name!r} overlaps itself at s = {placed[0].s:g}")
        self._subs.append((name, placed))
        return self

    def insert_pieces(self, s0, s1, pieces, name="", overlap=1e-4) -> "WallBuilder":
        """Replace the main chamber between s0 and s1 by a constant
        cross-section given in pieces (main shape, [side shapes]), as from
        ``Outline.pieces``: a collimator. The side chambers reach `overlap`
        into the chamber before and after, so that no wall is seen between
        them (synrad3d closes a side chamber that ends exactly at a step)."""
        main, sides = pieces
        name = name or main.name
        self.insert(s0, s1, [(0.0, main), (s1 - s0, main)], name)
        for i, q in enumerate(sides, 1):
            self.side_chamber(f"{name}_{i}", [(s0 - overlap, q), (s1 + overlap, q)])
        return self

    def insert_profile(self, s0, profile, name="step", overlap=1e-4) -> "WallBuilder":
        """Replace the main chamber from s0 on by the cross-sections of a CAD
        part (``StepPart.profile``). Its side chambers reach `overlap`
        beyond each of their ends, as in ``insert_pieces``. The part must
        have been read for the same lattice (``up``)."""
        if profile.up is not None:
            if self.up is None:
                self.up = profile.up
            elif self.up != profile.up:
                raise ValueError(f"the part was read for a lattice with up = {profile.up}, the "
                                 f"wall has up = {self.up}: use read_step(lattice_up=...)")
        self.insert(s0, s0 + profile.length, [(q.z, q.main) for q in profile.sections], name)
        for i, run in enumerate(profile.runs, 1):
            for k in range(len(run[0].sides)):
                secs = [(s0 + q.z, q.sides[k]) for q in run]
                secs = [(secs[0][0] - overlap, secs[0][1]), *secs,
                        (secs[-1][0] + overlap, secs[-1][1])] if overlap else secs
                self.side_chamber(f"{name}_{i}_{k + 1}", secs)
        return self

    # -- result

    def build(self) -> Wall3D:
        """The wall, not checked. Shapes that are equal are stored once;
        different ones with one name get a number."""
        shapes = {}

        def key(shp):
            base, k = shp.name, 1
            _name_ok(base, "shape")
            if not base:
                raise ValueError("a shape needs a name")
            n = base
            while n in shapes and not _same_shape(shapes[n], shp):
                k += 1
                n = f"{base}.{k}"
            shapes.setdefault(n, replace(shp, name=n, _polar=None))
            return n

        def sections(sub, placed, edges):
            out = []
            for i, q in enumerate(placed):
                edge = "" if not edges else "START" if i == 0 else \
                    "END" if i == len(placed) - 1 else ""
                out.append(Section(q.s, q.name, sub, key(q.shape), edge))
            return out

        secs = sections("", self._main, False)
        for sub, placed in sorted(self._subs, key=lambda x: x[1][0].s):
            secs += sections(sub, placed, True)
        return Wall3D(secs, shapes, self.up, self._joints)

    def check(self, length=None) -> list:
        """List of problems (``Problem``), empty when none is found."""
        return check_wall(self.build(), length)

    def write(self, path, length=None, title="") -> Wall3D:
        """Check, and write a synrad3d wall file. Errors raise ``WallError``
        and nothing is written. Warns if it matters which way is up and the
        builder was not told (``WallBuilder(up=...)``)."""
        wall = self.build()
        errors = [str(p) for p in check_wall(wall, length) if p.level == "error"]
        if errors:
            raise WallError("\n".join(errors))
        if self.up is None and not all(map(_level, wall.shapes.values())):
            warnings.warn("the chamber is not symmetric about y = 0 and up is not given; x and y "
                          "must be those of the lattice (usual for SAD: +y points down). Say it "
                          "with WallBuilder(up='-y') or up='+y'", stacklevel=2)
        wall.write(path, title)
        return wall


def _level(shape: Shape) -> bool:
    """Symmetric about the plane y = 0 (within 1 um)?"""
    th = TWO_PI * np.arange(360) / 360
    return abs(shape.r0[1]) < 1e-6 and \
        bool(np.all(np.abs(shape.radius(th) - shape.radius(-th)) < 1e-6))


def _join(a, b):
    """Concatenate, dropping a repeated section where they meet."""
    if a and b and abs(a[-1].s - b[0].s) <= _SAME and _same_shape(a[-1].shape, b[0].shape):
        return a + b[1:]
    return a + b


def _name_ok(name, what):
    if any(c in name for c in ":@\"'") or not name.isprintable():
        raise ValueError(f"{what} name {name!r}: quotes, ':' and '@' are not allowed")
