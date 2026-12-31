"""Scenes: the surfaces that rays (photons now, molecules later) can hit.

A ``Scene`` holds

* parts: triangle meshes in their own coordinates, each triangle with a
  surface tag, placed any number of times by rigid frames (instances), so a
  repeated component (a pump port, a flange, a bellows) is stored once;
* perforated plates: plates with arrays of holes (circles, slots,
  rectangles) that are evaluated exactly at the hit point, so that pumping
  screens with thousands of small holes cost no triangles and have no
  polygon error. Rays go through a hole or hit its wall (with the plate
  thickness) as in the real geometry.

Surface tags are names ("wall", "screen", "screen_hole", "neg", ...)
mapped to integers; materials and other surface properties are attached to
tags by the physics that use them (reflectivity, sticking, desorption).

``Scene.to_mesh()`` expands everything into one closed triangle mesh, for
export to other programs (e.g. CAD viewers or field solvers that need the
fine structure as real geometry) and for checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .. import _kosen
from .wall import Wall

SHAPES = {"circle": 0, "slot": 1, "rectangle": 2}


@dataclass
class HoleArray:
    """Holes at (u0 + i pu, v0 + j pv), i < nu, j < nv, in plate coordinates [m].

    shape "circle": radius a. "slot": straight part of half length a along u
    and round ends of radius b. "rectangle": half sizes a (along u) and b
    (along v). Every hole must fit in its cell (pu by pv).
    """

    shape: str
    u0: float
    v0: float
    pu: float
    pv: float
    nu: int
    nv: int
    a: float
    b: float = 0.0

    def row(self) -> list:
        """The array as numbers, for the C++ code."""
        return [SHAPES[self.shape], self.u0, self.v0, self.pu, self.pv, self.nu, self.nv,
                self.a, self.b]

    @property
    def half_sizes(self):
        """Half width along u and v of one hole [m]."""
        if self.shape == "circle":
            return self.a, self.a
        if self.shape == "slot":
            return self.a + self.b, self.b
        return self.a, self.b

    @property
    def open_area(self) -> float:
        """Area of all holes [m^2]."""
        if self.shape == "circle":
            one = np.pi * self.a**2
        elif self.shape == "slot":
            one = 4 * self.a * self.b + np.pi * self.b**2
        else:
            one = 4 * self.a * self.b
        return one * self.nu * self.nv

    @property
    def perimeter(self) -> float:
        """Length of the outlines of all holes [m]."""
        if self.shape == "circle":
            one = 2 * np.pi * self.a
        elif self.shape == "slot":
            one = 4 * self.a + 2 * np.pi * self.b
        else:
            one = 4 * (self.a + self.b)
        return one * self.nu * self.nv

    def boundary(self, theta: np.ndarray) -> np.ndarray:
        """Points (n, 2) of one hole's outline at polar angles theta, relative
        to its centre (the holes are star-shaped about their centres)."""
        c, s = np.cos(theta), np.sin(theta)
        if self.shape == "circle":
            r = np.full_like(theta, self.a, dtype=float)
        elif self.shape == "rectangle":
            with np.errstate(divide="ignore"):
                r = np.minimum(self.a / np.abs(c), self.b / np.abs(s))
        else:
            # slot: |max(|x| - a, 0), y| = b along the ray (x, y) = r (c, s)
            with np.errstate(divide="ignore", invalid="ignore"):
                r_side = self.b / np.abs(s)
                ac = self.a * np.abs(c)
                r_cap = ac + np.sqrt(ac**2 - self.a**2 + self.b**2)
            r = np.where(np.abs(r_side * c) <= self.a, r_side, r_cap)
        return np.stack([r * c, r * s], axis=1)


@dataclass
class Plate:
    """Perforated plate 0 <= u <= lu, 0 <= v <= lv, 0 <= w <= thick.

    origin: global position of (0, 0, 0); axes: rows u, v, w (orthonormal,
    global frame). Its four narrow sides are not surfaces for rays.
    """

    origin: np.ndarray
    axes: np.ndarray
    lu: float
    lv: float
    thick: float
    holes: list = field(default_factory=list)
    tag_face: str = "screen"
    tag_hole: str = "screen_hole"

    @property
    def open_fraction(self) -> float:
        """Area of the holes over that of the plate."""
        return sum(h.open_area for h in self.holes) / (self.lu * self.lv)


class Hit(NamedTuple):
    """Where rays hit a scene, one entry for each ray."""

    t: np.ndarray        # distance in units of |dir|; inf for a miss
    object: np.ndarray   # object index; -1 for a miss
    prim: np.ndarray     # mesh: triangle of the part; plate: 0, 1 faces, 2 hole wall
    tag: np.ndarray      # surface tag (integer, see Scene.tags)
    u: np.ndarray        # mesh: barycentric; plate: plate coordinates
    v: np.ndarray
    normal: np.ndarray   # (n, 3) unit normal towards the side the ray came from


def frame_axes(axes=None) -> np.ndarray:
    """Three orthonormal rows, checked; None: the unit matrix."""
    a = np.eye(3) if axes is None else np.asarray(axes, dtype=float)
    if a.shape != (3, 3) or not np.allclose(a @ a.T, np.eye(3), atol=1e-9):
        raise ValueError("axes must be 3 orthonormal rows")
    return a


class Scene:
    """What rays can hit: meshes and perforated plates, each surface with a tag (text). ``trace``
    follows rays to the first hit.

    Most scenes come from ``Wall3D.to_scene`` or ``Scene.from_wall``; parts can be added with
    ``add_mesh``, ``add_wall`` and ``add_plate``."""

    def __init__(self):
        self.tags: dict = {}
        self.parts: list = []      # (vertices, faces, tag ids)
        self.objects: list = []    # ("mesh", part, origin, axes) or ("plate", Plate)
        self.unions: list = []     # (objects, test): hits that test rejects are skipped
        self.vertex_data: dict = {}  # name -> {object: (n_vertices, k) array}
        self.chambers: dict = {}   # object -> name of its (sub-)chamber, for wall3d meshes
        self._core = None

    @classmethod
    def from_wall(cls, wall: Wall, tags="wall") -> "Scene":
        """A scene with one ``Wall``."""
        sc = cls()
        sc.add_wall(wall, tags)
        return sc

    # ---- building -----------------------------------------------------

    def tag(self, name: str) -> int:
        """Integer of a surface tag (registered on first use)."""
        return self.tags.setdefault(name, len(self.tags))

    def tag_name(self, i: int) -> str:
        """The tag with this integer."""
        for k, v in self.tags.items():
            if v == i:
                return k
        raise KeyError(i)

    def add_part(self, vertices, faces, tags="wall") -> int:
        """A mesh in its own coordinates; tags: one name, or one per triangle
        (names or integers from ``tag``)."""
        v = np.ascontiguousarray(vertices, dtype=float)
        f = np.ascontiguousarray(faces, dtype=np.int64)
        if isinstance(tags, str):
            t = np.full(len(f), self.tag(tags), dtype=np.int32)
        else:
            t = np.array([self.tag(x) if isinstance(x, str) else int(x) for x in tags],
                         dtype=np.int32)
        if len(t) != len(f):
            raise ValueError("one tag per triangle")
        self.parts.append((v, f, t))
        self._core = None
        return len(self.parts) - 1

    def add_instance(self, part: int, origin=(0, 0, 0), axes=None) -> int:
        """Place a part: global = origin + local @ axes."""
        self.objects.append(("mesh", part, np.asarray(origin, dtype=float), frame_axes(axes)))
        self._core = None
        return len(self.objects) - 1

    def add_mesh(self, vertices, faces, tags="wall") -> int:
        """A mesh given in the global frame (one part, one instance)."""
        return self.add_instance(self.add_part(vertices, faces, tags))

    def add_wall(self, wall: Wall, tags="wall") -> int:
        """Add a ``Wall``; as ``add_mesh``."""
        return self.add_mesh(wall.vertices, wall.faces, tags)

    def add_plate(self, plate: Plate) -> int:
        """Add a perforated ``Plate``; returns the index of the object."""
        frame_axes(plate.axes)
        for h in plate.holes:
            hu, hv = h.half_sizes
            if not (h.pu > 0 and h.pv > 0 and 2 * hu <= h.pu and 2 * hv <= h.pv):
                raise ValueError("every hole must fit in its cell")
        self.tag(plate.tag_face)
        self.tag(plate.tag_hole)
        self.objects.append(("plate", plate))
        self._core = None
        return len(self.objects) - 1

    def add_union(self, objects, test):
        """Objects whose enclosed volumes form one chamber (a union): a hit on
        one of them is skipped when test(scene, object, prim, u, v) says it
        lies inside another (e.g. synrad3d's sub-chambers)."""
        self.unions.append((np.asarray(objects, dtype=np.int64), test))

    def _build(self):
        core = _kosen.Scene()
        for v, f, t in self.parts:
            core.add_part(v, f, t)
        for ob in self.objects:
            if ob[0] == "mesh":
                core.add_instance(ob[1], ob[2], ob[3])
            else:
                p = ob[1]
                rows = np.array([h.row() for h in p.holes], dtype=float).reshape(-1, 9)
                core.add_plate(np.asarray(p.origin, dtype=float), frame_axes(p.axes), p.lu, p.lv,
                               p.thick, rows, self.tags[p.tag_face], self.tags[p.tag_hole])
        core.build()
        self._core = core

    # ---- queries --------------------------------------------------------

    def trace(self, origins, dirs, t_min: float = 1e-12, skip=None) -> Hit:
        """Closest hit of each ray. skip: (object, prim) arrays of the mesh
        triangle each ray starts from, or None."""
        if self._core is None:
            self._build()
        o = np.ascontiguousarray(origins, dtype=float)
        d = np.ascontiguousarray(dirs, dtype=float)
        if skip is None:
            r = list(self._core.trace(o, d, t_min))
        else:
            r = list(self._core.trace(o, d, t_min, np.asarray(skip[0], dtype=np.int64),
                                      np.asarray(skip[1], dtype=np.int64)))
        # skip hits inside other members of a union, tracing on from the hit
        i = np.arange(len(o)) if self.unions else np.zeros(0, dtype=np.int64)
        for _ in range(1000):
            bad = np.zeros(len(i), dtype=bool)        # of the rays that moved
            for objs, test in self.unions:
                m = np.nonzero(np.isin(r[1][i], objs))[0]
                if len(m):
                    j = i[m]
                    if not hasattr(test, "look"):
                        bad[m[test(self, r[1][j], r[2][j], r[4][j], r[5][j])]] = True
                        continue
                    # walls that lie on each other: the hit belongs to the one that stays
                    no, (rows, obj, prim, u, v) = test.look(self, r[1][j], r[2][j], r[4][j], r[5][j])
                    bad[m[no]] = True
                    j = j[rows]
                    r[1][j], r[2][j], r[4][j], r[5][j] = obj, prim, u, v
                    for k in np.unique(obj):
                        r[3][j[obj == k]] = self.parts[self.objects[k][1]][2][prim[obj == k]]
            i = i[bad]
            if len(i) == 0:
                break
            start = o[i] + r[0][i, None] * d[i]
            q = self._core.trace(start, d[i], t_min, r[1][i].astype(np.int64), r[2][i])
            q = list(q)
            q[0] = q[0] + r[0][i]
            for k in range(7):
                r[k][i] = q[k]
        else:
            raise RuntimeError("union: rays keep hitting walls inside other members")
        return Hit(*r)

    def interpolate(self, name: str, obj, prim, u, v) -> np.ndarray:
        """Per-vertex data `name` (e.g. "sxy": s, x, y of wall3d meshes) at
        mesh hits; nan for objects without it."""
        data = self.vertex_data[name]
        k = next(iter(data.values())).shape[1]
        out = np.full((len(obj), k), np.nan)
        for o, arr in data.items():
            m = obj == o
            if not np.any(m):
                continue
            f = self.parts[self.objects[o][1]][1][prim[m]]
            out[m] = ((1 - u[m] - v[m])[:, None] * arr[f[:, 0]] + u[m, None] * arr[f[:, 1]]
                      + v[m, None] * arr[f[:, 2]])
        return out

    def areas(self, obj: int) -> np.ndarray:
        """Area [m^2] of every triangle of an object, or for a plate of its two
        faces (without the holes) and of the walls of all its holes."""
        ob = self.objects[obj]
        if ob[0] == "mesh":
            v, f, _ = self.parts[ob[1]]
            return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]),
                                        axis=1)
        p = ob[1]
        face = p.lu * p.lv - sum(h.open_area for h in p.holes)
        return np.array([face, face, p.thick * sum(h.perimeter for h in p.holes)])

    # ---- explicit triangles -----------------------------------------------

    def to_mesh(self, n_arc: int = 32) -> Wall:
        """All surfaces as triangles in the global frame (labels = tag
        integers). Holes are polygons with n_arc corners (plus the cell
        corners); every plate becomes a closed solid including its sides."""
        verts, faces, labels = [], [], []
        nv = 0
        for ob in self.objects:
            if ob[0] == "mesh":
                v, f, t = self.parts[ob[1]]
                g = ob[2] + v @ ob[3]
            else:
                p = ob[1]
                lv, f, t = plate_mesh(p, n_arc, self.tags[p.tag_face], self.tags[p.tag_hole])
                g = np.asarray(p.origin, dtype=float) + lv @ frame_axes(p.axes)
            verts.append(g)
            faces.append(f + nv)
            labels.append(t)
            nv += len(g)
        return Wall(np.vstack(verts), np.vstack(faces), np.concatenate(labels).astype(np.int64))

    def write_obj(self, path, n_arc: int = 32):
        """Wavefront OBJ with one group per surface tag (lengths in m)."""
        m = self.to_mesh(n_arc)
        with open(path, "w") as fh:
            fh.write("# Shinku scene\n")
            for x in m.vertices:
                fh.write(f"v {x[0]:.9g} {x[1]:.9g} {x[2]:.9g}\n")
            for name, i in self.tags.items():
                sel = m.faces[m.labels == i]
                if len(sel) == 0:
                    continue
                fh.write(f"g {name}\n")
                for a, b, c in sel + 1:
                    fh.write(f"f {a} {b} {c}\n")

    def write_stl(self, path, n_arc: int = 32):
        """Binary STL of all surfaces (lengths in m)."""
        m = self.to_mesh(n_arc)
        c = m.corners.astype("<f4")
        n = m.normals.astype("<f4")
        rec = np.zeros(len(c), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                               ("a", "<u2")]))
        rec["n"], rec["v"] = n, c
        with open(path, "wb") as fh:
            fh.write(b"Shinku scene".ljust(80, b" "))
            fh.write(np.uint32(len(c)).tobytes())
            fh.write(rec.tobytes())


def plate_mesh(p: Plate, n_arc: int, tag_face: int, tag_hole: int):
    """Closed triangle mesh of a perforated plate in its own frame (u, v, w).

    The plate is cut into the cells of its hole arrays (one hole each) and
    the rectangles left between the arrays; points shared by neighbouring
    cells coincide, so the mesh is watertight.
    """
    if n_arc % 4:
        raise ValueError("n_arc must be a multiple of 4")
    tri2d = []          # (k, 3, 2) triangles of the face w = 0
    hole_rings = []     # (m, 2) outlines of the holes, counter-clockwise
    tol = 1e-9 * max(p.lu, p.lv)
    cells = []          # (array, i, j, u_lo, u_hi, v_lo, v_hi)
    for h in p.holes:
        hu, hv = 0.5 * h.pu, 0.5 * h.pv
        if (h.u0 - hu < -tol or h.u0 + (h.nu - 0.5) * h.pu > p.lu + tol
                or h.v0 - hv < -tol or h.v0 + (h.nv - 0.5) * h.pv > p.lv + tol):
            raise ValueError("hole array extends beyond the plate")
        for i in range(h.nu):
            for j in range(h.nv):
                cu, cv = h.u0 + i * h.pu, h.v0 + j * h.pv
                cells.append((h, cu, cv, cu - hu, cu + hu, cv - hv, cv + hv))
    rect = np.array([c[3:] for c in cells], dtype=float).reshape(-1, 4)

    def grid(x):
        # distinct coordinates, merging those closer than the tolerance
        x = np.sort(x)
        return x[np.r_[True, np.diff(x) > tol]]

    # the plate is cut along all cell edges; cells get points where the cuts
    # meet their sides, so that neighbouring pieces share their points
    us = grid(np.concatenate([[0.0, p.lu], rect[:, 0], rect[:, 1]]))
    vs = grid(np.concatenate([[0.0, p.lv], rect[:, 2], rect[:, 3]]))
    base = 2 * np.pi * np.arange(n_arc) / n_arc
    for h, cu, cv, u0, u1, v0, v1 in cells:
        hu, hv = 0.5 * h.pu, 0.5 * h.pv
        uc = us[(us > u0 + tol) & (us < u1 - tol)] - cu
        vc = vs[(vs > v0 + tol) & (vs < v1 - tol)] - cv
        extra = np.concatenate([
            np.arctan2([hv, hv, -hv, -hv], [hu, -hu, -hu, hu]),
            np.arctan2(np.full(len(uc), hv), uc), np.arctan2(np.full(len(uc), -hv), uc),
            np.arctan2(vc, np.full(len(vc), hu)), np.arctan2(vc, np.full(len(vc), -hu))])
        if h.shape != "circle":          # corners of a rectangle, ends of a slot's sides
            c = np.arctan2(h.b, h.a)
            extra = np.r_[extra, c, np.pi - c, np.pi + c, -c]
        theta = np.sort(np.mod(np.concatenate([base, extra]), 2 * np.pi))
        theta = theta[np.r_[True, np.diff(theta) > 1e-12]]
        c, sn = np.cos(theta), np.sin(theta)
        with np.errstate(divide="ignore"):
            r = np.minimum(hu / np.abs(c), hv / np.abs(sn))
        outer = np.stack([r * c, r * sn], axis=1)
        # put the points on the sides exactly on the cut coordinates
        outer[np.abs(outer[:, 0] - hu) < tol, 0] = hu
        outer[np.abs(outer[:, 0] + hu) < tol, 0] = -hu
        outer[np.abs(outer[:, 1] - hv) < tol, 1] = hv
        outer[np.abs(outer[:, 1] + hv) < tol, 1] = -hv
        ctr = np.array([cu, cv])
        ia, ib = h.boundary(theta) + ctr, outer + ctr
        m = len(theta)
        for k in range(m):
            k1 = (k + 1) % m
            tri2d.append((ia[k], ib[k], ib[k1]))
            tri2d.append((ia[k], ib[k1], ia[k1]))
        hole_rings.append(ia)
    cells = rect
    pts = np.array([q for t in tri2d for q in t]).reshape(-1, 2) if tri2d else np.zeros((0, 2))
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            u0, u1, v0, v1 = us[i], us[i + 1], vs[j], vs[j + 1]
            mid = (0.5 * (u0 + u1), 0.5 * (v0 + v1))
            covered = np.any((cells[:, 0] <= mid[0]) & (mid[0] <= cells[:, 1])
                             & (cells[:, 2] <= mid[1]) & (mid[1] <= cells[:, 3]))
            if covered:
                continue
            tl = tol
            on = (((np.abs(pts[:, 0] - u0) < tl) | (np.abs(pts[:, 0] - u1) < tl))
                  & (pts[:, 1] > v0 - tl) & (pts[:, 1] < v1 + tl)) | \
                 (((np.abs(pts[:, 1] - v0) < tl) | (np.abs(pts[:, 1] - v1) < tl))
                  & (pts[:, 0] > u0 - tl) & (pts[:, 0] < u1 + tl))
            ring = np.vstack([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]], pts[on]])
            ring = np.unique(np.round(ring / tol) * tol, axis=0)
            ang = np.arctan2(ring[:, 1] - mid[1], ring[:, 0] - mid[0])
            ring = ring[np.argsort(ang)]
            for k in range(len(ring)):
                tri2d.append((np.array(mid), ring[k], ring[(k + 1) % len(ring)]))
    tri2d = np.array(tri2d, dtype=float).reshape(-1, 3, 2)
    # weld the 2D points
    flat = tri2d.reshape(-1, 2)
    key = np.round(flat / tol).astype(np.int64)
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    pts2 = flat[first]
    f2 = inv.reshape(-1, 3)
    # orient counter-clockwise in (u, v)
    a, b, c = pts2[f2[:, 0]], pts2[f2[:, 1]], pts2[f2[:, 2]]
    cw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    f2[cw] = f2[cw][:, ::-1]
    n2 = len(pts2)
    verts = np.vstack([np.c_[pts2, np.zeros(n2)], np.c_[pts2, np.full(n2, p.thick)]])
    faces = [f2[:, ::-1], f2 + n2]           # w = 0 faces -w, w = thick faces +w
    tags = [np.full(len(f2), tag_face), np.full(len(f2), tag_face)]

    lookup = {tuple(k): i for i, k in enumerate(uniq)}

    def idx(points):
        return np.array([lookup[tuple(k)] for k in np.round(points / tol).astype(np.int64)])

    def band(ring_idx, tag, outward):
        # quads between w = 0 and w = thick along a counter-clockwise ring of
        # 2D points; normals away from the ring's inside if outward
        i0 = ring_idx
        i1 = np.roll(ring_idx, -1)
        if outward:
            q = [np.c_[i0, i1, i1 + n2], np.c_[i0, i1 + n2, i0 + n2]]
        else:
            q = [np.c_[i0, i1 + n2, i1], np.c_[i0, i0 + n2, i1 + n2]]
        faces.extend(q)
        tags.extend([np.full(len(i0), tag)] * 2)

    for ring in hole_rings:
        band(idx(ring), tag_hole, outward=False)
    # outer sides: boundary points of the plate rectangle, counter-clockwise
    onb = (np.abs(pts2[:, 0]) < tol) | (np.abs(pts2[:, 0] - p.lu) < tol) | \
          (np.abs(pts2[:, 1]) < tol) | (np.abs(pts2[:, 1] - p.lv) < tol)
    bi = np.nonzero(onb)[0]
    ang = np.arctan2(pts2[bi, 1] - 0.5 * p.lv, pts2[bi, 0] - 0.5 * p.lu)
    band(bi[np.argsort(ang)], tag_face, outward=True)
    return verts, np.vstack(faces), np.concatenate(tags)
