"""Chamber parts from 3D CAD models (STEP).

A ``StepPart`` is a model with a straight beam axis in it. It can be used

* as cross-sections: ``profile`` cuts the model perpendicular to the axis,
  at as many places as its shape needs, for ``WallBuilder.insert_profile``
  (and so for a synrad3d wall file);
* as it is: ``add_to_scene`` places its surfaces, as triangles, in a scene.

The solids are either the vacuum itself, as prepared for field solvers, or
the metal around it.

Needs the package cadquery-ocp: ``pip install shinku-sim[step]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .builder import MAX_VERTICES
from .dxf import Outline, _split_segment
from .wall3d import TWO_PI, Shape, lattice_sign

_MM = 1e-3
_SIDE = 1e-6            # distance from a step at which its two sides are cut [m]


@dataclass(eq=False)
class ProfileSection:
    """One cross section of a part: the main piece and side pieces."""

    z: float                          # from the start of the part [m]
    main: Shape
    sides: list                       # [Shape]


@dataclass(eq=False)
class Profile:
    """Cross-sections of a part. Runs are separated by steps, or by places
    where the number of side chambers changes; inside a run the wall is
    linear between the sections."""
    length: float
    runs: list                        # [[ProfileSection, ...], ...]
    warnings: list = field(default_factory=list)
    up: str = None                    # "+y" or "-y" of the lattice, see ``Wall3D.up``

    @property
    def sections(self) -> list:
        """The sections of all runs, in order."""
        return [q for run in self.runs for q in run]


class StepPart:
    """solids: OCP shapes in mm; start, end: the beam axis [mm, CAD
    coordinates]; up: direction in the model that points up in the real
    chamber; lattice_up: which of the lattice's "+y" and "-y" does; kind:
    "vacuum" or "metal"."""

    def __init__(self, solids, start, end, up, kind="vacuum", lattice_up="-y"):
        self.lattice_up = lattice_up
        sign = lattice_sign(lattice_up)
        if kind not in ("vacuum", "metal"):
            raise ValueError("kind must be 'vacuum' or 'metal'")
        self.solids, self.kind = list(solids), kind
        self.start = np.asarray(start, dtype=float)
        d = np.asarray(end, dtype=float) - self.start
        if np.linalg.norm(d) == 0:
            raise ValueError("start and end are the same point")
        self.length = float(np.linalg.norm(d)) * _MM
        es = d / np.linalg.norm(d)
        ey = np.asarray(up, dtype=float)
        ey = ey - es * (ey @ es)
        if np.linalg.norm(ey) < 1e-9 * np.linalg.norm(up):
            raise ValueError("up is along the axis")
        ey /= np.linalg.norm(ey)
        ey = sign * ey + 0.0
        self.axes = np.array([np.cross(ey, es), ey, es])         # x, y, s in CAD coordinates
        self._boxes = [_bounds(s) for s in self.solids]
        self._triangles = {}
        self.repaired = []            # z of the cuts of damaged places, see ``outline``

    def _local(self, p):
        """CAD coordinates [mm] to (x, y, z) [m]."""
        return (np.asarray(p, dtype=float) - self.start) @ self.axes.T * _MM

    @property
    def bounds(self) -> np.ndarray:
        """Smallest and largest (x, y, z) [m] relative to the axis, from the
        boxes of the solids."""
        c = np.vstack([self._local(_corners(b)) for b in self._boxes])
        return np.array([c.min(axis=0), c.max(axis=0)])

    # -- cutting

    def outline(self, z) -> Outline:
        """The vacuum around the axis at the distance z [m] from the start.
        Straight edges and circles are exact.

        Surfaces of a damaged model may not give closed lines. Then its
        triangles are cut instead, and if these are open too, a place up to
        0.1 mm away is taken; such z are added to ``repaired``."""
        q, free = self._outlines(z)
        if free:
            raise ValueError(f"z = {z:g} m: something stands free inside the vacuum")
        return q

    def _outlines(self, z):
        """(outline around the axis, [outlines of what stands free in it])"""
        o = self.start + self.axes[2] * z / _MM
        try:
            q = self._cut_exact(o)
        except _BadCut:
            q = None
        if q is None and self.kind == "vacuum":
            for dz in (0.0, 2e-5, -2e-5, 5e-5, -5e-5, 1e-4, -1e-4):
                q = self._cut_triangles(o + self.axes[2] * dz / _MM)
                if q is not None:
                    self.repaired.append(float(z))
                    break
        if q is None:
            raise ValueError(f"z = {z:g} m: no closed {self.kind} outline around the axis")
        return q[0], q[1:]

    def _near(self, o) -> list:
        """Solids that the plane through o may cut."""
        out = []
        for s, b in zip(self.solids, self._boxes):
            d = (_corners(b) - o) @ self.axes[2]
            if d.min() <= 1e-6 and d.max() >= -1e-6:
                out.append(s)
        return out

    def _cut_triangles(self, o):
        found = []
        for s in self._near(o):
            if id(s) not in self._triangles:
                self._triangles[id(s)] = _triangles(s)
            segs = _slice(self._triangles[id(s)], o, self.axes)
            for tol in (1e-3, 1e-4, 5e-3, 1e-5):      # [mm]; short edges may confuse one
                around = [q for q in _join(segs, tol, 0.05) if q.contains((0.0, 0.0))]
                if len(around) == 1:                  # with 2 the axis is in a hole
                    found += around
                if around:
                    break
        return [max(found, key=lambda q: q.area)] if found else None

    def _cut_exact(self, o):
        """[outline around the axis, outlines inside it], or None."""
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

        near = self._near(o)
        lo, hi = self.bounds
        half = 2.0 * max(np.abs(lo[:2]).max(), np.abs(hi[:2]).max()) / _MM + 1.0
        plane = gp_Pln(gp_Ax3(gp_Pnt(*o), gp_Dir(*self.axes[2]), gp_Dir(*self.axes[0])))
        sheet = BRepBuilderAPI_MakeFace(plane, -half, half, -half, half).Face()
        if self.kind == "vacuum":
            faces = [f for s in near for f in _explore(BRepAlgoAPI_Common(sheet, s).Shape(),
                                                       "FACE")]
            faces = _merge_faces(faces)
        else:
            rest = sheet
            for s in near:
                rest = BRepAlgoAPI_Cut(rest, s).Shape()
            faces = _explore(rest, "FACE")
        for f in faces:
            rings = self._rings(f, o)
            if not rings[0].contains((0.0, 0.0)):
                continue
            if any(q.contains((0.0, 0.0)) for q in rings[1:]):
                continue                                # the axis is in a hole of this face
            if max(np.abs(rings[0].bounds)) > 0.999 * half * _MM:
                break
            return rings
        return None

    def _rings(self, face, o) -> list:
        """Outlines of a plane face, the outer one first."""
        from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
        from OCP.TopoDS import TopoDS

        outer = BRepTools.OuterWire_s(face)
        wires = [outer] + [w for w in _explore(face, "WIRE") if not w.IsSame(outer)]
        out = []
        for w in wires:
            v = []
            ex = BRepTools_WireExplorer(TopoDS.Wire_s(w) if hasattr(TopoDS, "Wire_s") else w, face)
            while ex.More():
                v += self._edge(ex.Current(), o)
                ex.Next()
            v = np.array(v)
            if len(v) < 2:
                raise _BadCut
            step = np.hypot(*(np.roll(v[:, :2], -1, axis=0) - v[:, :2]).T)
            out.append(Outline(v[step > 1e-9]))
        return out

    def _edge(self, edge, o) -> list:
        """Vertices (x, y, bulge) of an edge, without its last point."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GCPnts import GCPnts_QuasiUniformDeflection
        from OCP.GeomAbs import GeomAbs_CurveType as T
        from OCP.TopAbs import TopAbs_Orientation

        c = BRepAdaptor_Curve(edge)
        a, b = c.FirstParameter(), c.LastParameter()
        if edge.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
            a, b = b, a

        def at(t):
            q = c.Value(float(t))
            p = (np.array([q.X(), q.Y(), q.Z()]) - o) * _MM
            return self.axes[:2] @ p

        kind = c.GetType()
        if kind == T.GeomAbs_Line:
            return [(*at(a), 0.0)]
        if kind == T.GeomAbs_Circle:
            n = max(1, math.ceil(abs(b - a) / (math.pi / 2) - 1e-9))
            t = np.linspace(a, b, n + 1)
            bulge = math.tan(abs(b - a) / n / 4)
            out = []
            for u, w in zip(t, t[1:]):
                p, m, q = at(u), at((u + w) / 2), at(w)
                turn = (m - p)[0] * (q - m)[1] - (m - p)[1] * (q - m)[0]
                out.append((*p, math.copysign(bulge, turn)))
            return out
        d = GCPnts_QuasiUniformDeflection(c, 1e-3)              # 1 um
        t = [d.Parameter(i) for i in range(1, d.NbPoints() + 1)]
        if a > b:
            t = t[::-1]
        return _arcs(np.array([at(x) for x in t]), 1e-6)

    def _places(self) -> np.ndarray:
        """z of all corners of the model on the way: where its surfaces, and
        so the way in which the cross-section changes, begin and end."""
        from OCP.BRep import BRep_Tool

        z = []
        for s in self.solids:
            for q in _explore(s, "VERTEX"):
                p = BRep_Tool.Pnt_s(q)
                z.append(self._local([p.X(), p.Y(), p.Z()])[2])
        z = np.sort(np.array(z))
        z = z[(z > 1e-5) & (z < self.length - 1e-5)]
        return z[np.r_[True, np.diff(z) > 1e-5]] if len(z) else z

    def profile(self, tol=2e-5, max_step=0.02, min_step=2e-4, x=None, y=None,
                name="step") -> Profile:
        """Cross-sections from which the linear interpolation of the wall
        reproduces the model within tol [m], measured at the middle between
        sections. max_step: largest distance between the places that are
        examined; min_step: smallest one, below which a change becomes a
        step. x, y: lines at which side pieces are cut off, as in
        ``Outline.pieces``. An outline that cannot be divided so is replaced
        by the part of it that is visible from the axis, and so is one with
        an object inside, such as the button of a beam position monitor, both
        with a warning."""
        if not (0 < min_step < max_step and tol > 0):
            raise ValueError("0 < min_step < max_step and tol > 0 are needed")
        # The overlap of the pieces is a slit beside the main piece, which moves
        # with a slanted wall and is not interpolated well: within tol.
        overlap = min(2e-4, 0.9 * tol)
        ends = np.r_[0.0, self._places(), self.length]
        warnings, runs, steps, hidden, rough, objects = [], [], [], [], [], []

        def cut(z, *like, at=None, new=True):
            """like: cuts whose lines and origins are tried first, so that
            the pieces of neighbours belong together."""
            line, free = self._outlines(z)
            if free:
                objects.append(z)
                line = _visible(line, free)
            if x is None and y is None and new:
                like = (_WHOLE, *like)
            for c in like:
                how, origins = c.how, [q.r0 for q in c.sides]
                parts = line._repeat(how, origins, overlap)
                if parts is not None:
                    break
            else:
                if not new:
                    return None
                try:
                    parts, how = line._layout(name, np.zeros(2), x, y, overlap)
                except ValueError:
                    if x is not None or y is not None:
                        raise
                    seen = _visible(line)
                    if line.area - seen.area > 1e-10:             # else a fold
                        hidden.append((z, line.area - seen.area))
                    line, how = seen, None
                    parts = (line, np.zeros(2)), []
            main, sides = line._shapes(name, parts, tol / 4)
            return _Cut(z if at is None else at, line.points(), main, sides, how)

        def between(a, b):
            """Runs from a to b, two cuts without a step between them."""
            m = cut((a.z + b.z) / 2, a, b)
            m.own = _deviation(m, m, m)
            m.tol = max(tol, 1.5 * m.own)
            if m.own > tol:                   # not better with the vertices of a shape
                rough.append((m.z, m.own))
            fits = _deviation(a, b, m) <= m.tol
            if fits or b.z - a.z <= min_step:
                if fits:
                    return [[a, m, b] if m.fits(a) and m.fits(b) else [a, b]]
                if _deviation(a, a, b) > tol:
                    steps.append(m.z)
                return [[a, cut(m.z, a, new=False) or a.moved(m.z)],
                        [cut(m.z, b, new=False) or b.moved(m.z), b]]
            left, right = between(a, m), between(m, b)
            return left[:-1] + [left[-1] + right[0][1:]] + right[1:]

        last, self.repaired = None, []
        for z0, z1 in zip(ends, ends[1:]):
            side = min(_SIDE, (z1 - z0) / 4)
            n = max(1, math.ceil((z1 - z0) / max_step - 1e-9))
            a = cut(z0 + side, *([last] if last else []), at=z0)
            grid = [a]
            for q in np.linspace(z0, z1, n + 1)[1:-1]:
                grid.append(cut(q, grid[-1]))
            grid.append(cut(z1 - side, grid[-1], at=z1))
            for u, w in zip(grid, grid[1:]):
                got = between(u, w)
                joined = last is not None and (u is not a or _deviation(last, last, u) <= tol / 4)
                if joined and last.fits(u):
                    runs[-1] += got[0][1:]
                    got = got[1:]
                runs += got
                last = runs[-1][-1]
        out = []
        for run in runs:
            out.append([ProfileSection(q.z, _rounded(q.main, name),
                                       [_rounded(p, f"{name}_side") for p in q.sides])
                        for q in _thin(run, tol)])
        for n in sorted({len(p.verts) for q in runs for c in q for p in [c.main, *c.sides]}):
            if n > MAX_VERTICES:
                warnings.append(f"a shape has {n} vertices")
        if steps:
            warnings.append(f"changes over less than {min_step:g} m became steps "
                            f"({_ranges(steps)})")
        if hidden:
            warnings.append("parts that cannot be seen from the axis are left out, up to "
                            f"{1e6 * max(a for _, a in hidden):.3g} mm2 "
                            f"({_ranges([z for z, _ in hidden])})")
        if objects:
            warnings.append("something stands free inside the vacuum: only what the axis sees is "
                            f"kept ({_ranges(objects)})")
        if rough:
            warnings.append(f"shapes with {MAX_VERTICES} vertices reach only "
                            f"{max(e for _, e in rough):.2g} m ({_ranges([z for z, _ in rough])})")
        if self.repaired:
            warnings.append("the model is damaged, and was cut through triangles; look at these "
                            f"places ({_ranges(self.repaired)})")
        assert all(len(q.sides) == len(run[0].sides) for run in out for q in run)
        return Profile(self.length, out, list(dict.fromkeys(warnings)), self.lattice_up)

    # -- surfaces

    def mesh(self, tol=2e-5, angle=0.1, tags="wall", ends=True):
        """(vertices (n, 3) as x, y, z [m], faces, tags) of all surfaces.

        tol [m] and angle [rad]: largest distance and angle between the
        surface and its triangles. tags: a name, or a function of the middle
        (x, y, z), the normal and the area [m2] of a CAD face that returns
        its name, or None to leave the face out. ends: leave out the plane
        faces that close the part at its start and end, through which the
        beam passes."""
        from OCP.BRep import BRep_Tool
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.TopLoc import TopLoc_Location

        verts, faces, names, n = [], [], [], 0
        for s in self.solids:
            BRepMesh_IncrementalMesh(s, tol / _MM, False, angle, True)
            for f in _explore(s, "FACE"):
                loc = TopLoc_Location()
                t = BRep_Tool.Triangulation_s(f, loc)
                if t is None:
                    raise ValueError("a surface of the model could not be divided into triangles")
                move = loc.Transformation()
                p = [t.Node(i).Transformed(move) for i in range(1, t.NbNodes() + 1)]
                v = self._local([[q.X(), q.Y(), q.Z()] for q in p])
                k = np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1
                cr = np.cross(v[k[:, 1]] - v[k[:, 0]], v[k[:, 2]] - v[k[:, 0]])
                area = 0.5 * np.linalg.norm(cr, axis=1)
                k, cr, area = k[area > 0], cr[area > 0], area[area > 0]
                if len(k) == 0:
                    continue
                if ends and self.kind == "vacuum" and any(
                        np.abs(v[:, 2] - z).max() < 1e-7 for z in (0.0, self.length)):
                    continue
                mid = (v[k].mean(axis=1) * area[:, None]).sum(axis=0) / area.sum()
                normal = cr.sum(axis=0)
                normal = normal / (np.linalg.norm(normal) or 1.0)
                tag = tags if isinstance(tags, str) else tags(mid, normal, float(area.sum()))
                if tag is None:
                    continue
                verts.append(v)
                faces.append(k + n)
                names += [tag] * len(k)
                n += len(v)
        if not verts:
            raise ValueError("no surfaces")
        return np.vstack(verts), np.vstack(faces), names

    def add_to_scene(self, scene, table, s0, **options) -> int:
        """Place the surfaces in a scene with the start of the axis on the
        reference orbit at s0; the axis follows its direction there. Options
        as for ``mesh``. Returns the object's number; hits have the wall
        coordinates of ``scene.interpolate("sxy", ...)``."""
        from .wall import reference_frame

        v, f, names = self.mesh(**options)
        pos, ex, ey, es = reference_frame(table, s0)
        o = scene.add_instance(scene.add_part(v, f, names), pos, np.array([ex, ey, es]))
        scene.vertex_data.setdefault("sxy", {})[o] = np.c_[s0 + v[:, 2], v[:, :2]]
        return o


class _BadCut(Exception):
    """The lines of a cut do not make outlines."""


def _ranges(z) -> str:
    """"z = 0.1, 0.2 to 0.25 m": places closer than 5 mm together."""
    z = np.unique(z)
    cut = np.nonzero(np.diff(z) > 5e-3)[0] + 1
    parts = [f"{g[0]:.4f}" + (f" to {g[-1]:.4f}" if g[-1] - g[0] > 1e-4 else "")
             for g in np.split(z, cut)]
    more = f" and {len(parts) - 12} more" if len(parts) > 12 else ""
    return "z = " + ", ".join(parts[:12]) + more + " m"


def _visible(line, free=()) -> Outline:
    """The part of an outline that is visible from the axis, past the free
    outlines inside it."""
    p = [line.points(), *(q.points() for q in free)]
    e = np.vstack([np.roll(q, -1, axis=0) - q for q in p])
    a = p = np.vstack(p)
    corner = np.arctan2(p[:, 1], p[:, 0])
    th = np.sort(np.concatenate([corner - 1e-6, corner + 1e-6, _ANGLES - math.pi]))
    r = np.empty(len(th))
    for i in range(0, len(th), 256):
        d = np.stack([np.cos(th[i:i + 256]), np.sin(th[i:i + 256])], axis=1)
        den = d[:, None, 0] * e[:, 1] - d[:, None, 1] * e[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
            w = (a[:, 0] * d[:, None, 1] - a[:, 1] * d[:, None, 0]) / den
        r[i:i + 256] = np.where((t > 0) & (w >= -1e-9) & (w <= 1 + 1e-9), t, np.inf).min(axis=1)
    ok = np.isfinite(r)
    q = r[ok, None] * np.stack([np.cos(th[ok]), np.sin(th[ok])], axis=1)
    q = q[np.hypot(*(np.roll(q, -1, axis=0) - q).T) > 1e-7]
    d = np.roll(q, -1, axis=0) - q                  # smooth runs between corners to arcs
    way = np.arctan2(d[:, 1], d[:, 0])
    turn = np.mod(way - np.roll(way, 1) + math.pi, TWO_PI) - math.pi
    at = np.nonzero(np.abs(turn) > 0.1)[0]
    if len(at) == 0:
        at = np.array([0])
    q = np.roll(q, -at[0], axis=0)
    at = np.r_[at - at[0], len(q)]
    q = np.vstack([q, q[:1]])

    def smooth(i, j):
        run = _arcs(q[i:j + 1], 2e-4 * np.abs(q).max())   # points on chords of 2 degrees
        ends = np.array([*run, (*q[j], 0.0)])
        p = np.array([w[:2] for a, b in zip(ends, ends[1:])
                      for w in _split_segment(a[:2], b[:2], a[2], np.arange(1, 8) / 8)])
        if np.any(p[:-1, 0] * p[1:, 1] - p[:-1, 1] * p[1:, 0] <= 1e-12):
            m = (i + j) // 2                              # along the line of sight
            return smooth(i, m) + smooth(m, j) if m > i else [(*q[i], 0.0)]
        return run

    return Outline(np.array([v for i, j in zip(at, at[1:]) for v in smooth(i, j)]))


# ---- cuts -------------------------------------------------------------------------

@dataclass(eq=False)
class _Cut:
    z: float
    points: np.ndarray                # the exact outline
    main: Shape
    sides: list
    how: tuple | None                 # lines of the cuts between the pieces
    tol: float = 0.0                  # precision that its shapes can have [m]
    own: float | None = None          # distance of its shapes from the outline [m]

    def moved(self, z) -> _Cut:
        return _Cut(z, self.points, self.main, self.sides, self.how)

    def fits(self, other) -> bool:
        """Are the pieces cut alike?"""
        return self.how == other.how and len(self.sides) == len(other.sides) and all(
            np.allclose(p.r0, q.r0, atol=1e-9) for p, q in zip(self.sides, other.sides))


_WHOLE = _Cut(0.0, None, None, [], None)        # one piece, seen from the axis
_ANGLES = TWO_PI * np.arange(360) / 360


def _same(a, b) -> bool:
    return len(a.sides) == len(b.sides) and all(
        p.verts.shape == q.verts.shape and np.abs(p.verts - q.verts).max() < 1e-8
        and np.abs(p.r0 - q.r0).max() < 1e-8
        for p, q in zip([a.main, *a.sides], [b.main, *b.sides]))


def _deviation(a, b, m) -> float:
    """Largest distance of the outline m from the wall interpolated between
    the cuts a and b; inf if they are made of different pieces."""
    if len(a.sides) != len(b.sides):
        return math.inf
    if a is not m and _same(a, m) and _same(b, m):
        return m.own if m.own is not None else _deviation(m, m, m)
    f = 0.0 if b.z == a.z else (m.z - a.z) / (b.z - a.z)
    p = _fill(m.points)
    inside = np.zeros(len(p))                 # depth inside the union
    outside = np.full(len(p), np.inf)
    for q0, q1 in zip([a.main, *a.sides], [b.main, *b.sides]):
        th = np.sort(np.concatenate([_ANGLES, q0.polar()[0], q1.polar()[0]]))
        r = (1 - f) * q0.radius(th) + f * q1.radius(th)
        o = (1 - f) * q0.r0 + f * q1.r0
        ring = o + r[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
        d = _distance(p, ring)
        e = p - o
        t = np.arctan2(e[:, 1], e[:, 0])
        within = np.hypot(*e.T) < (1 - f) * q0.radius(t) + f * q1.radius(t)
        inside = np.where(within, np.maximum(inside, d), inside)
        outside = np.where(within, 0.0, np.minimum(outside, d))
    return float(np.maximum(inside, outside).max())


def _fill(p, step=1e-3):
    """Points of a polygon with none further apart than step."""
    out = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        n = max(1, math.ceil(np.hypot(*(b - a)) / step))
        out.append(a + np.arange(n)[:, None] / n * (b - a))
    return np.vstack(out)


def _distance(p, ring):
    """Distance of points to a closed polygon."""
    a, d = ring, np.roll(ring, -1, axis=0) - ring
    n2 = np.maximum((d * d).sum(axis=1), 1e-30)
    out = np.empty(len(p))
    for i in range(0, len(p), 256):
        q = p[i:i + 256, None] - a
        t = np.clip((q * d).sum(axis=2) / n2, 0, 1)
        out[i:i + 256] = np.sqrt(((q - t[..., None] * d) ** 2).sum(axis=2).min(axis=1))
    return out


def _thin(run, tol) -> list:
    """Leave out the cuts that interpolation between others reproduces."""
    def spans(i, j):
        # from the middle outwards: where interpolation usually fails first
        inner = sorted(range(i + 1, j), key=lambda k: abs(2 * k - i - j))
        return all(_deviation(run[i], run[j], run[k]) <= max(tol, run[k].tol) for k in inner)

    keep, i, n = [run[0]], 0, len(run) - 1
    while i < n:
        good, bad, step = i + 1, n + 1, 2
        while bad - good > 1:                       # doubling, then halving
            j = min(i + step, n) if bad > n else (good + bad) // 2
            if spans(i, j):
                good = j
                step *= 2
            else:
                bad = j
        keep.append(run[good])
        i = good
    return keep


def _rounded(shape, name) -> Shape:
    """Numbers to 1 nm, so that equal cross-sections are one shape."""
    return Shape(name, np.round(shape.verts, 9) + 0.0, np.round(shape.r0, 9) + 0.0)


# ---- OCP --------------------------------------------------------------------------

def _explore(shape, what) -> list:
    from OCP import TopAbs
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    name = what.capitalize()
    cast = getattr(TopoDS, name + "_s", None) or getattr(TopoDS, name)
    ex = TopExp_Explorer(shape, getattr(TopAbs.TopAbs_ShapeEnum, "TopAbs_" + what))
    out = []
    while ex.More():
        out.append(cast(ex.Current()))
        ex.Next()
    return out


def _bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b)
    lo, hi = b.CornerMin(), b.CornerMax()
    return np.array([[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]])


def _corners(b):
    return np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])


def _triangles(solid, tol=5e-3) -> list:
    """(points, triangles) of every face, within tol [mm] of it. Both sides
    of an edge share its points, also where surfaces do not quite meet."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(solid, tol, False, 0.05, True)
    out = []
    for f in _explore(solid, "FACE"):
        loc = TopLoc_Location()
        t = BRep_Tool.Triangulation_s(f, loc)
        if t is None:
            continue
        move = loc.Transformation()
        p = [t.Node(i).Transformed(move) for i in range(1, t.NbNodes() + 1)]
        out.append((np.array([[q.X(), q.Y(), q.Z()] for q in p]),
                    np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1))
    return out


def _slice(triangles, o, axes) -> list:
    """Segments of the cut of a triangulated solid by the plane through o [mm]."""
    segs = []
    for p, tri in triangles:
        p = (p - o) @ axes.T
        above = p[:, 2] > 0
        for k in tri[above[tri].any(axis=1) & ~above[tri].all(axis=1)]:
            segs.append([p[a, :2] + (p[b, :2] - p[a, :2]) * p[a, 2] / (p[a, 2] - p[b, 2])
                         for a, b in ((k[0], k[1]), (k[1], k[2]), (k[2], k[0]))
                         if above[a] != above[b]])
    return segs


def _arcs(p, tol) -> list:
    """Vertices (x, y, bulge) of arcs of up to 90 degrees through points of a
    smooth curve, within tol; without the last point."""
    def fit(i, j):
        """Bulge of the arc from point i to j, or None if the others are off it."""
        a, b, m = p[i], p[j], p[(i + j) // 2]
        chord = np.hypot(*(b - a))
        if chord == 0:
            return None
        ex = (b - a) / chord
        ey = np.array([-ex[1], ex[0]])
        q = p[i:j + 1] - a
        u, w = q @ ex, q @ ey
        x, y = (m - a) @ ex, (m - a) @ ey
        if abs(y) <= 0.1 * tol:
            return 0.0 if np.abs(w).max() <= tol and np.all(np.diff(u) > 0) else None
        k = (x * x + y * y - x * chord) / (2 * y)          # centre (chord / 2, k)
        r = math.hypot(chord / 2, k)
        sweep = 2 * math.asin(min(1.0, chord / 2 / r))
        if sweep > math.pi / 2 or np.abs(np.hypot(u - chord / 2, w - k) - r).max() > tol \
                or np.any(np.diff(u) <= 0):
            return None
        return math.copysign(math.tan(sweep / 4), -y)
    out, i, n = [], 0, len(p) - 1
    while i < n:
        good, best = i + 1, 0.0
        bad = n + 1
        step = 2
        while bad - good > 1:                       # doubling, then halving
            j = min(i + step, n) if bad > n else (good + bad) // 2
            b = fit(i, j)
            if b is None:
                bad = j
            else:
                good, best = j, b
                if j == n:
                    break
                step *= 2
        out.append((*p[i], best))
        i = good
    return out


def _join(segs, tol, gap) -> list:
    """Outlines from segments in any order whose ends agree within
    tol. A chain that stays open is closed if its ends are within gap."""
    cells, points = {}, []

    def number(q):
        c = np.floor(q / tol).astype(int)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for n in cells.get((c[0] + i, c[1] + j), ()):
                    if np.hypot(*(points[n] - q)) <= tol:
                        return n
        points.append(q)
        cells.setdefault((c[0], c[1]), []).append(len(points) - 1)
        return len(points) - 1

    edges = {}
    for a, b in segs:
        a, b = number(a), number(b)
        if a != b:                            # twice the same edge: a fold of no width
            edges.setdefault(a, set()).symmetric_difference_update({b})
            edges.setdefault(b, set()).symmetric_difference_update({a})
    out = []
    while edges:
        first = q = next((k for k, e in edges.items() if len(e) == 1), next(iter(edges)))
        loop = []
        while edges.get(q):
            loop.append(q)
            n = edges[q].pop()
            edges.get(n, set()).discard(q)
            q = n
            if q == first:
                break
        else:
            for k in [k for k, e in edges.items() if not e]:
                del edges[k]
            if not loop or np.hypot(*(points[q] - points[first])) > gap:
                continue
            loop.append(q)
        if len(loop) > 2:
            v = np.array([points[i] for i in loop]) * _MM
            out.append(Outline(np.c_[v, np.zeros(len(v))]))
    return out


def _merge_faces(faces) -> list:
    """Union of plane faces, without the lines between them."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    if len(faces) < 2:
        return faces
    whole = faces[0]
    for f in faces[1:]:
        whole = BRepAlgoAPI_Fuse(whole, f).Shape()
    u = ShapeUpgrade_UnifySameDomain(whole, True, True, False)
    u.Build()
    return _explore(u.Shape(), "FACE")


def read_step(path, start, end, up=(0.0, 1.0, 0.0), kind="vacuum",
              lattice_up="-y") -> StepPart:
    """Read a STEP file.

    start, end: the beam axis from the upstream to the downstream end of the
    part (in the direction of s), as points (x, y, z) in the model [mm; other
    units in the file are converted]. up: the direction in the model that
    points up in the real chamber. kind: whether the solids are the "vacuum"
    or the "metal". lattice_up: what points up in the lattice, "-y" in the
    usual SAD lattice.

    The result is in the lattice's x, y and s ("Coordinates" in
    docs/geometry.md); no sign has to be changed by hand."""
    try:
        from OCP.IFSelect import IFSelect_ReturnStatus
        from OCP.STEPControl import STEPControl_Reader
    except ImportError as e:
        raise ImportError("reading STEP needs cadquery-ocp: pip install shinku-sim[step]") from e
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ValueError(f"{path}: not a readable STEP file")
    r.TransferRoots()
    solids = _explore(r.OneShape(), "SOLID") if r.NbShapes() else []
    if not solids:
        raise ValueError(f"{path}: no solids (surfaces alone are not enough)")
    return StepPart(solids, start, end, up, kind, lattice_up)
