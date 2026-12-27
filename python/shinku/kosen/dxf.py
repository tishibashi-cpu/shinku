"""Chamber cross-sections from CAD drawings (DXF).

``read_outlines`` joins the lines and arcs of a drawing to closed outlines,
``read_outline`` picks the one that bounds the vacuum around the beam axis,
and an ``Outline`` becomes one shape for ``WallBuilder`` or, where it cannot
be seen as a whole from the beam axis (a collimator gap, an antechamber
behind a slot), a main shape and side shapes that overlap it.

Needs the package ezdxf: ``pip install shinku-sim[cad]``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .builder import MAX_VERTICES, _polygon_shape, _shape, check_shape
from .wall3d import Shape, lattice_sign

# $INSUNITS codes of the DXF reference
_UNITS = {1: 0.0254, 2: 0.3048, 4: 1e-3, 5: 1e-2, 6: 1.0, 13: 1e-6}
_DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
_NAMES = {"in": 0.0254, "ft": 0.3048, "mm": 1e-3, "cm": 1e-2, "m": 1.0, "um": 1e-6}


# ---- segments: a line or arc from (x, y) to the next vertex ----------------------
# bulge = tan(angle / 4), positive for counter-clockwise arcs, as in DXF

def _arc(p, q, bulge):
    """(centre, radius, start angle, swept angle)."""
    d = q - p
    sweep = 4 * math.atan(bulge)
    c = 0.5 * (p + q) + np.array([-d[1], d[0]]) * 0.5 / math.tan(sweep / 2)
    return c, float(np.hypot(*(p - c))), math.atan2(*(p - c)[::-1]), sweep


def _split_segment(p, q, bulge, fractions):
    """Vertices (x, y, bulge) of the segment divided at sorted fractions."""
    f = np.r_[0.0, fractions, 1.0]
    if bulge == 0:
        return [(*(p + a * (q - p)), 0.0) for a in f[:-1]]
    c, r, a0, sweep = _arc(p, q, bulge)
    out = [(*p, 0.0)] + [(c[0] + r * math.cos(a0 + a * sweep),
                          c[1] + r * math.sin(a0 + a * sweep), 0.0) for a in f[1:-1]]
    return [(x, y, math.tan((b - a) * sweep / 4))
            for (x, y, _), a, b in zip(out, f, f[1:])]


@dataclass(eq=False)
class Outline:
    """Closed counter-clockwise outline; v: (n, 3) x, y [m] and the bulge of
    the segment to the next vertex."""
    v: np.ndarray
    layer: str = ""
    _points: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        v = np.array(self.v, dtype=float).reshape(-1, 3)
        out = []
        for i, a in enumerate(v if np.any(v[:, 2]) else []):     # arcs of 90 degrees at most
            b = v[(i + 1) % len(v)]
            n = max(1, math.ceil(abs(4 * math.atan(a[2])) / (math.pi / 2) - 1e-9))
            out += _split_segment(a[:2], b[:2], a[2], np.arange(1, n) / n)
        self.v = np.array(out) if out else v
        if self.area < 0:
            w = self.v[::-1].copy()
            w[:, 2] = -np.roll(w[:, 2], -1)
            self.v, self._points = w, None

    def points(self, step=math.radians(2.0)) -> np.ndarray:
        """Polygon with arcs sampled every `step` of their angle."""
        if not np.any(self.v[:, 2]):
            return self.v[:, :2]
        if self._points is None or step != math.radians(2.0):
            out = []
            for a, b in zip(self.v, np.roll(self.v, -1, axis=0)):
                n = max(1, math.ceil(abs(4 * math.atan(a[2])) / step))
                out += [q[:2] for q in _split_segment(a[:2], b[:2], a[2], np.arange(1, n) / n)]
            p = np.array(out)
            if step != math.radians(2.0):
                return p
            self._points = p
        return self._points

    @property
    def area(self) -> float:
        """Enclosed area, exact."""
        p, q = self.v, np.roll(self.v, -1, axis=0)
        a = 0.5 * np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
        sweep = 4 * np.arctan(p[:, 2])
        chord = np.hypot(*(q - p)[:, :2].T)
        m = sweep != 0
        r2 = (chord[m] / 2 / np.sin(sweep[m] / 2)) ** 2
        return float(a + np.sum(0.5 * r2 * (sweep[m] - np.sin(sweep[m]))))

    @property
    def bounds(self):
        """(x_min, y_min, x_max, y_max)"""
        p = self.points()
        return (*p.min(axis=0), *p.max(axis=0))

    def contains(self, point) -> bool:
        """Whether the point (x, y) lies inside."""
        p = self.points() - np.asarray(point, dtype=float)
        q = np.roll(p, -1, axis=0)
        up = (p[:, 1] <= 0) != (q[:, 1] <= 0)
        x = p[up, 0] - p[up, 1] * (q[up, 0] - p[up, 0]) / (q[up, 1] - p[up, 1])
        return bool(np.count_nonzero(x > 0) % 2)

    def transformed(self, dx=0.0, dy=0.0, angle=0.0, mirror_x=False) -> "Outline":
        """Mirrored (x to -x), then rotated by `angle` about the origin, then
        moved."""
        w = self.v.copy()
        if mirror_x:
            w[:, 0] *= -1
            w[:, 2] *= -1
        c, s = math.cos(angle), math.sin(angle)
        w[:, :2] = w[:, :2] @ np.array([[c, s], [-s, c]]) + [dx, dy]
        return Outline(w, self.layer)

    def to_lattice(self, seen, up="+y", lattice_up="-y") -> "Outline":
        """From the drawing to the lattice's x and y. seen: "+s" if the
        drawing shows the section as seen looking along +s, "-s" if looking
        against s. up: the direction in the drawing ("+y", "-y", "+x", "-x")
        that points up in the real chamber. lattice_up: what points up in
        the lattice, "-y" in the usual SAD lattice."""
        if seen not in ("+s", "-s"):
            raise ValueError(f"seen must be '+s' or '-s', not {seen!r}")
        if up not in _DIRECTIONS:
            raise ValueError(f"up must be one of {', '.join(_DIRECTIONS)}, not {up!r}")
        sign = lattice_sign(lattice_up)
        u = np.array(_DIRECTIONS[up])
        right = np.array([u[1], -u[0]]) * (1 if seen == "+s" else -1)   # looking along +s
        m = np.array([-sign * right, sign * u])        # +x is to the right if +y points down
        w = self.v.copy()
        w[:, :2] = self.v[:, :2] @ m.T + 0.0
        w[:, 2] *= round(np.linalg.det(m))
        return Outline(w, self.layer)

    def symmetric(self, tol=1e-6) -> bool:
        """Same outline when mirrored in x and in y (seen from the axis)?"""
        p = self.points()
        q = np.roll(p, -1, axis=0)
        d = q - p
        for m in ([-1, 1], [1, -1]):
            t = p * m - p[:, None]                      # [segment, point]
            f = np.clip((t * d[:, None]).sum(-1) /
                        np.maximum((d * d).sum(-1), 1e-30)[:, None], 0, 1)
            if np.hypot(*np.moveaxis(t - f[..., None] * d[:, None], -1, 0)).min(0).max() > tol:
                return False
        return True

    # -- to shapes

    def shape(self, name, center=(0.0, 0.0), tol=1e-5) -> Shape:
        """One shape with its origin at `center`, which must see the whole
        outline (else ValueError; use ``pieces``). Lines and arcs stay
        exact; with more than 99 vertices they become a polygon within
        tol."""
        shp = self._shape(name, np.asarray(center, dtype=float), tol)
        bad = [p.message for p in check_shape(shp) if p.level == "error"]
        if bad:
            raise ValueError(f"outline {name!r}: " + "; ".join(bad))
        return shp

    def _shape(self, name, center, tol):
        v = self.v.copy()
        v[:, :2] -= center
        # a list of vertices on one side of an axis would mean a mirrored half
        while (np.all(v[:, 1] >= 0) or np.all(v[:, 0] >= 0)) and np.any(v[:, 2]) \
                and len(v) <= MAX_VERTICES:
            v = np.array([q for a, b in zip(v, np.roll(v, -1, axis=0))
                          for q in _split_segment(a[:2], b[:2], a[2], [0.5] if a[2] else [])])
        if len(v) > MAX_VERTICES:
            return _polygon_shape(name, self.points() - center, center, tol)
        out = []
        for i, q in enumerate(v):
            p = v[i - 1]                       # the radius belongs to the end of the arc
            r = 0.0
            if p[2] != 0:
                c, r, _, _ = _arc(p[:2], q[:2], p[2])
                other = p[:2] + q[:2] - c      # centre on the other side of the chord
                if np.hypot(*c) > np.hypot(*other):
                    r = -r
            out.append((q[0], q[1], r))
        return _shape(name, out, center)

    def pieces(self, name, center=(0.0, 0.0), x=None, y=None, overlap=2e-4, tol=1e-5):
        """(main shape, [side shapes]) whose union is the outline.

        x or y: the position(s) of the vertical or horizontal lines at which
        side pieces are cut off, such as the side walls of a collimator's
        blades. Without them an outline that is visible from `center` stays
        whole, and otherwise lines through its corners are tried: the
        fewest pieces are taken, then the largest main piece. A side piece
        reaches `overlap` over its line into the main piece, so that the
        union has no wall there."""
        parts, _ = self._layout(name, np.asarray(center, dtype=float), x, y, overlap)
        return self._shapes(name, parts, tol)

    def _shapes(self, name, parts, tol):
        (main, center), sides = parts
        return (main.shape(name, center, tol),
                [q.shape(f"{name}_side{i}", c, tol) for i, (q, c) in enumerate(sides, 1)])

    def _layout(self, name, center, x, y, overlap):
        """The pieces and how they were made: (axis, line, line), or None if
        the outline is whole. See ``_repeat``."""
        center = np.asarray(center, dtype=float)
        if not self.contains(center):
            raise ValueError(f"outline {name!r}: the centre is outside")
        if x is not None and y is not None:
            raise ValueError("give lines in x or in y, not both")
        if x is not None or y is not None:
            axis = 0 if y is None else 1
            lines = np.atleast_1d(np.asarray(x if y is None else y, dtype=float))
            hi, lo = lines[lines > center[axis]], lines[lines < center[axis]]
            if len(hi) + len(lo) != len(lines) or len(hi) > 1 or len(lo) > 1:
                raise ValueError("one line on each side of the centre at most")
            how = (axis, lo[0] if len(lo) else None, hi[0] if len(hi) else None)
            parts = self._cut(*how, center, overlap)
            if isinstance(parts, str):
                raise ValueError(f"outline {name!r}: {parts}")
        elif _sees(self.points(), center):
            parts, how = ((self, center), []), None
        else:
            found = self._search(center, overlap)
            if found is None:
                raise ValueError(f"outline {name!r}: no pair of lines through its corners "
                                 "gives pieces that can be seen from one point")
            parts, how = found
        return parts, how

    def _repeat(self, how, centers, overlap):
        """Pieces cut like those of a neighbouring cross-section, with the
        same origins, or None if that is not possible."""
        if how is None:
            return ((self, np.zeros(2)), []) if _sees(self.points(), np.zeros(2)) else None
        parts = self._cut(*how, np.zeros(2), overlap)
        if isinstance(parts, str) or len(parts[1]) != len(centers):
            return None
        if not all(_sees(q.points(), c) for (q, _), c in zip(parts[1], centers)):
            return None
        return parts[0], [(q, c) for (q, _), c in zip(parts[1], centers)]

    def _search(self, center, overlap):
        """The edges that are hidden from the centre must lie beyond the
        lines, so the lines through the innermost of them leave the largest
        main piece; others further in are tried if a side piece then cannot
        be seen from one point."""
        best = None
        p = self.points()
        q = np.roll(p, -1, axis=0)
        a, b = p - center, q - center
        hidden = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] <= 1e-13
        for axis in (0, 1):
            ends = np.array([a[hidden, axis], b[hidden, axis]])
            low, high = ends.max(axis=0) < 0, ends.min(axis=0) > 0
            if not np.all(low | high):
                continue                         # one passes beside the centre
            at = np.unique(np.round(p[:, axis], 9))
            lows, highs = [None], [None]
            if np.any(low):
                x = center[axis] + ends[:, low].max()
                lows = _some(at[(at >= x - 1e-8) & (at < center[axis] - overlap)])
            if np.any(high):
                x = center[axis] + ends[:, high].min()
                highs = _some(at[(at <= x + 1e-8) & (at > center[axis] + overlap)][::-1])
            pairs = [(i, j) for i in range(len(lows)) for j in range(len(highs))]
            for i, j in sorted(pairs, key=sum):          # the largest main pieces first
                parts = self._cut(axis, lows[i], highs[j], center, overlap)
                if isinstance(parts, str):
                    continue
                rank = (len(parts[1]), -parts[0][0].area)
                if best is None or rank < best[0]:
                    best = rank, (parts, (axis, lows[i], highs[j]))
                break
        return best and best[1]

    def _cut(self, axis, lo, hi, center, overlap):
        """((main, centre), [(side, centre), ...]), or why not."""
        main = self
        near = 1e-6                     # the main piece ends just before the line
        for at, sign in ((lo, 1), (hi, -1)):
            if at is not None:
                parts = [q for q in main._half(axis, at + sign * near, sign) if q.contains(center)]
                if len(parts) != 1:
                    return "the main piece is not closed"
                main = parts[0]
        if not _sees(main.points(), center):
            return "part of the main piece is hidden from the centre"
        sides = []
        for at, sign in ((lo, -1), (hi, 1)):
            if at is None:
                continue
            for q in self._half(axis, at - sign * overlap, sign):
                p = q.points()[:, axis]
                if (sign * (p - at)).max() <= near:
                    continue                    # ends before the line
                c = _kernel_center(q.points())
                if c is None:
                    return "a side piece cannot be seen from one point"
                sides.append((q, c))
        return (main, center), sides

    def _half(self, axis, at, sign) -> list:
        """Closed pieces of the part with sign * (coordinate - at) > 0."""
        for shift in (0.0, 1e-8, -1e-8, 3e-8, -3e-8):   # off corners on the line
            level = at + shift
            if np.abs(self.v[:, axis] - level).min() > 1e-9:
                break
        verts, cross = [], []
        nxt = np.roll(self.v, -1, axis=0)
        plain = (self.v[:, 2] == 0) & (
            (self.v[:, axis] > level) == (nxt[:, axis] > level))
        for a, b, no in zip(self.v, nxt, plain):
            if no:
                verts.append(a)
                continue
            f = _crossings(a[:2], b[:2], a[2], axis, level)
            k = len(verts)
            verts += _split_segment(a[:2], b[:2], a[2], f)
            cross += range(k + 1, k + 1 + len(f))
        v = np.array(verts)
        if not cross:
            return [self] if sign * (v[0, axis] - level) > 0 else []
        # the line runs inside the outline between crossings 1-2, 3-4, ...
        order = sorted(cross, key=lambda i: v[i, 1 - axis])
        partner = {}
        for i, j in zip(order[::2], order[1::2]):
            partner[i], partner[j] = j, i
        n, crossing, out = len(v), set(cross), []

        def kept(i):                          # is the segment after vertex i kept?
            p, q = v[i, :2], v[(i + 1) % n, :2]
            m = np.array(_split_segment(p, q, v[i, 2], [0.5])[1][:2])
            return sign * (m[axis] - level) > 0

        starts = {i for i in crossing if kept(i)}
        while starts:
            i = first = starts.pop()
            loop = []
            while True:
                loop.append(v[i])
                i = (i + 1) % n
                if i in crossing:
                    loop.append([*v[i, :2], 0.0])
                    i = partner[i]
                    if i == first:
                        break
                    starts.discard(i)
            out.append(Outline(np.array(loop), self.layer))
        return [q for q in out if q.area > 1e-14]


def _some(x, n=8) -> list:
    """The first value and up to n others, spread over the rest."""
    return list(x[np.unique(np.linspace(0, len(x) - 1, n + 1).astype(int))]) if len(x) else []


def _crossings(p, q, bulge, axis, at) -> list:
    """Fractions (0, 1) at which the segment crosses coordinate = at."""
    if bulge == 0:
        d = q[axis] - p[axis]
        f = [(at - p[axis]) / d] if d != 0 else []
    else:
        c, r, a0, sweep = _arc(p, q, bulge)
        u = (at - c[axis]) / r
        if abs(u) >= 1:
            return []
        h = math.acos(u) if axis == 0 else math.asin(u)
        turn = math.copysign(2 * math.pi, sweep)
        f = [math.fmod(math.fmod(a - a0, turn) + turn, turn) / sweep
             for a in ((h, -h) if axis == 0 else (h, math.pi - h))]
    return sorted(x for x in f if 0 < x < 1)


def _sees(p, c) -> bool:
    q = p - c
    n = np.roll(q, -1, axis=0)
    return bool(np.all(q[:, 0] * n[:, 1] - q[:, 1] * n[:, 0] > 1e-13))


def _kernel_center(p):
    """Middle of the region from which the whole polygon is visible, or None."""
    lo, hi = p.min(axis=0), p.max(axis=0)
    k = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        d = b - a
        h = d[0] * (k[:, 1] - a[1]) - d[1] * (k[:, 0] - a[0])      # > 0: left of the edge
        if np.all(h >= 0):
            continue
        g = np.roll(h, -1)
        out = []
        for u, w, hu, hw in zip(k, np.roll(k, -1, axis=0), h, g):
            if hu >= 0:
                out.append(u)
            if (hu < 0) != (hw < 0):
                out.append(u + (w - u) * hu / (hu - hw))
        if len(out) < 3:
            return None
        k = np.array(out)
    c = k.mean(axis=0)
    return c if _sees(p, c) else None


# ---- reading --------------------------------------------------------------------

def _scale(doc, unit, path):
    if unit is None:
        code = doc.header.get("$INSUNITS", 0) or 0
        if code not in _UNITS:
            raise ValueError(f"{path}: the drawing does not name its unit; give unit='mm'")
        return _UNITS[code]
    if isinstance(unit, str):
        if unit not in _NAMES:
            raise ValueError(f"unit {unit!r} is not one of {', '.join(_NAMES)}")
        return _NAMES[unit]
    return float(unit)


def _entity_paths(e, flat):
    """[(vertices (x, y, bulge), closed)] of an entity, in drawing units."""
    kind = e.dxftype()
    if kind == "LINE":
        a, b = e.dxf.start, e.dxf.end
        return [([(a.x, a.y, 0.0), (b.x, b.y, 0.0)], False)]
    if kind in ("ARC", "CIRCLE", "LWPOLYLINE") or (kind == "POLYLINE" and e.is_2d_polyline):
        if kind == "LWPOLYLINE":
            v, closed = [tuple(q) for q in e.get_points("xyb")], e.closed
        elif kind == "POLYLINE":
            v = [(q.dxf.location.x, q.dxf.location.y, q.dxf.get("bulge", 0.0))
                 for q in e.vertices if not q.dxf.flags & 16]
            closed = e.is_closed
        else:
            c, r = e.dxf.center, e.dxf.radius
            if kind == "CIRCLE":
                a0, sweep, closed = 0.0, 360.0, True
            else:
                a0, closed = e.dxf.start_angle, False
                sweep = (e.dxf.end_angle - a0) % 360 or 360.0
            n = math.ceil(sweep / 90 - 1e-9)
            b = math.tan(math.radians(sweep) / n / 4)
            v = [(c.x + r * math.cos(math.radians(a0 + i * sweep / n)),
                  c.y + r * math.sin(math.radians(a0 + i * sweep / n)), b)
                 for i in range(n if closed else n + 1)]
        ez = e.dxf.extrusion                    # entities drawn from behind
        if abs(ez.x) > 1e-6 or abs(ez.y) > 1e-6:
            raise ValueError(f"{kind} on layer {e.dxf.layer!r} is not in the xy plane")
        if ez.z < 0:
            v = [(-x, y, -b) for x, y, b in v]
        return [(v, closed)]
    if kind in ("ELLIPSE", "SPLINE", "POLYLINE"):
        from ezdxf import path as ezpath
        p = ezpath.make_path(e)
        v = [(q.x, q.y, 0.0) for q in p.flattening(flat)]
        return [(v, False)]
    return []


def read_outlines(path, unit=None, layers=None, axis=(0.0, 0.0), join=1e-6) -> list:
    """All closed outlines of a drawing, largest first.

    unit: "mm", "cm", "m", "in", ... or metres per drawing unit; by default
    what the file says. layers: names of the layers to use (all). axis: the
    beam axis in the drawing, in drawing units; it becomes the origin.
    join [m]: ends closer than this are joined.

    Lines, arcs, circles and polylines stay exact; ellipses and splines
    become lines within 1 um. Blocks are expanded; texts, dimensions and
    hatches are ignored."""
    try:
        import ezdxf
        from ezdxf.disassemble import recursive_decompose
    except ImportError as e:
        raise ImportError("reading DXF needs ezdxf: pip install shinku-sim[cad]") from e
    doc = ezdxf.readfile(str(path))
    k = _scale(doc, unit, path)
    want = None if layers is None else \
        {q.lower() for q in ([layers] if isinstance(layers, str) else layers)}
    chains, out = {}, []
    # what a dimension or hatch draws is not part of the outline
    drawn = [e for e in doc.modelspace()
             if e.dxftype() in ("INSERT", "LINE", "ARC", "CIRCLE", "LWPOLYLINE", "POLYLINE",
                                "ELLIPSE", "SPLINE")]
    for e in recursive_decompose(drawn):
        if want is not None and e.dxf.layer.lower() not in want:
            continue
        for v, closed in _entity_paths(e, 1e-6 / k):
            v = np.array(v, dtype=float)
            v[:, :2] = (v[:, :2] - np.asarray(axis, dtype=float)) * k
            far = np.r_[np.hypot(*np.diff(v[:, :2], axis=0).T) > 1e-10, True]
            v = v[far]                          # no segments of length zero
            if len(v) > 1 and np.hypot(*(v[-1, :2] - v[0, :2])) <= join:
                v, closed = v[:-1], True
            if closed:
                if len(v) > 1:
                    out.append(Outline(v, e.dxf.layer))
            elif len(v) > 1:
                chains.setdefault(e.dxf.layer, []).append(v)
    gaps = []
    for layer, parts in chains.items():
        done, left = _chain(parts, join)
        out += [Outline(v, layer) for v in done]
        gaps += left
    out = [q for q in out if abs(q.area) > 1e-12]
    if not out:
        at = "".join(f"\n  ({a[0] / k + axis[0]:.6g}, {a[1] / k + axis[1]:.6g})"
                     for a in gaps[:10])
        raise ValueError(f"{path}: no closed outline" +
                         (f"; open ends (drawing units) at{at}" if at else ""))
    return sorted(out, key=lambda q: -q.area)


def _chain(parts, join):
    """Join open paths end to end: (closed paths, points of open ends)."""
    ends = np.array([[p[0, :2], p[-1, :2]] for p in parts])          # (n, 2, 2)
    free = np.ones(len(parts), dtype=bool)
    closed, gaps = [], []

    def reverse(p):
        q = p[::-1].copy()
        q[:, 2] = np.r_[-q[1:, 2], 0.0]
        return q

    for i in range(len(parts)):
        if not free[i]:
            continue
        free[i] = False
        path = parts[i]
        for turn in (0, 1):                     # forward, then from the other end
            while np.hypot(*(path[-1, :2] - path[0, :2])) > join:
                d = np.hypot(*np.moveaxis(ends - path[-1, :2], -1, 0))
                d[~free] = np.inf
                near = np.argwhere(d <= join)
                if len(near) == 0:
                    break
                if len(near) > 1:
                    x, y = path[-1, :2]
                    raise ValueError(f"more than two lines meet at x = {x:.6g}, y = {y:.6g} m; "
                                     "choose the layers of one outline")
                j, side = near[0]
                free[j] = False
                nxt = parts[j] if side == 0 else reverse(parts[j])
                path = np.vstack([path[:-1], [[*nxt[0, :2], nxt[0, 2]]], nxt[1:]])
            else:
                break
            path = reverse(path)
        if np.hypot(*(path[-1, :2] - path[0, :2])) <= join and len(path) > 2:
            closed.append(path[:-1])
        else:
            gaps += [path[0, :2], path[-1, :2]]
    return closed, gaps


def read_outline(path, unit=None, layers=None, axis=(0.0, 0.0), which="inner",
                 join=1e-6, seen=None, up="+y", lattice_up="-y") -> Outline:
    """The outline around the beam axis. A drawing of a chamber has several,
    of which the innermost ("inner") bounds the vacuum; which="outer" takes
    the outermost. Arguments as ``read_outlines``.

    seen, up, lattice_up: how the drawing lies in the lattice, see
    ``Outline.to_lattice``: seen="+s" for a drawing that shows the section
    looking along +s, "-s" for one looking against it. Without `seen` the
    x and y of the drawing are kept, with a warning if it matters."""
    if which not in ("inner", "outer"):
        raise ValueError("which must be 'inner' or 'outer'")
    every = read_outlines(path, unit, layers, axis, join)
    found = [q for q in every if q.contains((0.0, 0.0))]
    if not found:
        raise ValueError(f"{path}: none of the {len(every)} outlines contains the beam axis; "
                         "give axis=(x, y) in the drawing")
    q = found[-1 if which == "inner" else 0]
    if seen is not None:
        return q.to_lattice(seen, up, lattice_up)
    if not q.symmetric():
        warnings.warn(f"{path}: the section is not symmetric, and its x and y are taken as those "
                      "of the lattice. Say how it is drawn with seen='+s' or seen='-s' (see "
                      "Outline.to_lattice)", stacklevel=2)
    return q


def read_shape(path, name=None, **options) -> Shape:
    """The vacuum outline of a drawing as one shape, named after the file."""
    return read_outline(path, **options).shape(name or Path(path).stem)
