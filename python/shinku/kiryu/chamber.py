"""Vacuum chambers of any kind, without an accelerator: pipes, boxes, bends, branches
and meshes from CAD, put together into one closed volume.

Every part is a hollow body: a cross-section swept along a straight line or an arc.
Parts that overlap form one volume (walls inside another part vanish), so a branch is a
pipe that starts inside the main one. Where walls of two parts lie on each other in the same
plane, they count once: the one with a tag of its own, or that of the part added first.
``after`` joins a part to the end of an earlier one, with a step where the sections differ.
``solid=True`` makes an obstacle instead.

Coordinates in metres, in one global frame. Surfaces carry tags: the name of the part for
its side wall, and names of your choice for its ends. Pumps, gas sources and openings
are given by tag.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..kosen.scene import Scene
from .patches import Patches

MARGIN = 1e-6       # a wall counts as inside another part from this depth on [m]


# ---- cross-sections ---------------------------------------------------------

@dataclass(frozen=True)
class Shape:
    """A cross-section around the origin: its outline as the distance r(angle)."""

    kind: str
    size: tuple

    def radius(self, theta):
        """Distance [m] from the origin to the outline in the directions theta [rad]."""
        c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == "circle":
                return np.full_like(c, self.size[0] / 2)
            if self.kind == "polygon":
                return _polygon_radius(np.reshape(self.size, (-1, 2)), theta)
            a, b = self.size[0] / 2, self.size[1] / 2
            if self.kind == "ellipse":
                return 1 / np.hypot(c / a, s / b)
            if self.kind == "rectangle":
                return np.minimum(a / c, b / s)
            # racetrack: half circles at the ends of the longer side
            if a < b:
                a, b, c, s = b, a, s, c
            flat, d = b / s, a - b
            return np.where(flat * c <= d, flat, d * c + np.sqrt(np.maximum(b * b - (d * s) ** 2, 0)))

    def corners(self):
        """Directions [rad] of the places where the outline has a corner or changes its form."""
        if self.kind == "polygon":
            p = np.reshape(self.size, (-1, 2))
        elif self.kind == "rectangle":
            p = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * np.array(self.size) / 2
        elif self.kind == "racetrack":
            a, b = np.array(self.size) / 2
            d = (a - b, b) if a > b else (a, b - a)
            p = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * d
        else:
            return np.zeros(0)
        return np.arctan2(p[:, 1], p[:, 0])


def circle(diameter) -> Shape:
    """Cross section: a circle of this diameter [m]."""
    return Shape("circle", (float(diameter),))


def rectangle(width, height) -> Shape:
    """Cross section: a rectangle, full width and height [m]."""
    return Shape("rectangle", (float(width), float(height)))


def ellipse(width, height) -> Shape:
    """Cross section: an ellipse, full width and height [m]."""
    return Shape("ellipse", (float(width), float(height)))


def racetrack(width, height) -> Shape:
    """Width and height over all; the shorter one is the diameter of the round ends."""
    return Shape("racetrack", (float(width), float(height)))


def polygon(points) -> Shape:
    """Corners (n, 2) in order. Every point of the outline must be seen from the origin."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    q = np.roll(p, -1, axis=0)
    turn = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    if np.all(turn < 0):
        p, turn = p[::-1], -turn
    if not np.all(turn > 0):
        raise ValueError("polygon: the whole outline must be seen from the origin")
    return Shape("polygon", tuple(map(float, p.ravel())))


def _polygon_radius(p, theta):
    """Distance to a star-shaped polygon (counterclockwise) in the directions theta."""
    a = np.arctan2(p[:, 1], p[:, 0])
    k0 = int(np.argmin(a))
    p, a = np.roll(p, -k0, axis=0), np.roll(a, -k0)
    t = (np.asarray(theta, dtype=float) - a[0]) % (2 * np.pi)
    k = np.searchsorted(a - a[0], t, side="right") - 1
    u, v = p[k], p[(k + 1) % len(p)]
    d = v - u
    c, s = np.cos(theta), np.sin(theta)
    return (u[..., 0] * d[..., 1] - u[..., 1] * d[..., 0]) / (c * d[..., 1] - s * d[..., 0])


# ---- parts --------------------------------------------------------------------

@dataclass
class Body:
    """A swept part: frame of its start (rows of axes: x, y, direction), rings of
    points (stations, angles, 2) at the lengths w. bend: radius of the arc towards
    +x of the frame (0: straight)."""

    name: str
    origin: np.ndarray
    axes: np.ndarray
    w: np.ndarray
    rings: np.ndarray
    bend: float = 0.0
    solid: bool = False

    def place(self, x, y, w):
        """Global points."""
        if self.bend:
            phi, r = w / self.bend, self.bend - x
            x, w = self.bend - r * np.cos(phi), r * np.sin(phi)
        return self.origin + np.stack([x, y, w], axis=-1) @ self.axes

    def end(self):
        """Frame at the end: origin, axes."""
        o = self.place(np.zeros(1), np.zeros(1), self.w[-1:])[0]
        if not self.bend:
            return o, self.axes
        c, s = np.cos(self.w[-1] / self.bend), np.sin(self.w[-1] / self.bend)
        ex, ey, ez = self.axes
        return o, np.array([c * ex - s * ez, ey, s * ex + c * ez])

    def depth(self, points):
        """How deep points are inside the part [m] (negative: outside)."""
        q = (points - self.origin) @ self.axes.T
        x, y, w = q.T
        if self.bend:
            phi = np.arctan2(w, self.bend - x)
            middle = self.w[-1] / self.bend / 2
            phi = middle + (phi - middle + np.pi) % (2 * np.pi) - np.pi
            x, w = self.bend - np.hypot(self.bend - x, w), phi * self.bend
        out = np.minimum(w - self.w[0], self.w[-1] - w)
        i = np.nonzero(out > -MARGIN)[0]
        if len(i) == 0:
            return out
        x, y, w = x[i], y[i], w[i]
        k = np.clip(np.searchsorted(self.w, w, side="right") - 1, 0, len(self.w) - 2)
        f = np.clip((w - self.w[k]) / (self.w[k + 1] - self.w[k]), 0, 1)[:, None]
        a = np.arctan2(self.rings[0, :, 1], self.rings[0, :, 0]) % (2 * np.pi)
        j = np.searchsorted(a, np.arctan2(y, x) % (2 * np.pi), side="right") - 1
        n = (j + 1) % len(a)
        p = (1 - f) * self.rings[k, j] + f * self.rings[k + 1, j]
        q = (1 - f) * self.rings[k, n] + f * self.rings[k + 1, n]
        d = q - p
        side = (d[:, 0] * (y - p[:, 1]) - d[:, 1] * (x - p[:, 0])) / np.hypot(*d.T)
        out[i] = np.minimum(out[i], side)
        return out


def _frame(direction, up):
    ez = np.asarray(direction, dtype=float)
    ez = ez / np.linalg.norm(ez)
    if up is None:
        up = [0, 1.0, 0] if abs(ez[1]) < 0.9 else [0, 0, 1.0]
    ey = np.asarray(up, dtype=float) - (np.asarray(up, dtype=float) @ ez) * ez
    if np.linalg.norm(ey) < 1e-6:
        raise ValueError("up must not be parallel to the direction")
    ey /= np.linalg.norm(ey)
    return np.array([np.cross(ey, ez), ey, ez])


class Chamber:
    """Parts put together. See the module docstring and docs/chambers.md."""

    def __init__(self, n_arc: int = 48):
        self.n_arc = int(n_arc)         # corners of a round section
        self.bodies: dict[str, Body] = {}
        self._mesh: dict[str, tuple] = {}       # name -> vertices, faces, tags per face
        self._ends: dict[str, list] = {}        # name -> tags of start and end (None: open)
        self._marks: list = []

    # ---- parts

    def pipe(self, name, shape, length, start=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0), up=None,
             to=None, after=None, ends=(None, None), solid=False):
        """A straight part. shape: a ``Shape`` or a diameter [m]; to: section at the far
        end (a taper). start, direction, up (the y axis of the section), or after: name
        of the part to continue. ends: tags of the two end faces (default: the tag of the
        part, "name")."""
        last = shape if to is None else to
        return self._add(name, [shape, last], [0.0, float(length)], start, direction, up, after,
                         ends, 0.0, solid)

    def box(self, name, size, center=(0.0, 0.0, 0.0), solid=False):
        """A rectangular part with its sides along x, y, z: size (3,), middle."""
        sx, sy, sz = size
        x, y, z = center
        return self.pipe(name, rectangle(sx, sy), sz, (x, y, z - sz / 2), solid=solid)

    def bend(self, name, shape, radius, angle, start=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0),
             toward=(1.0, 0.0, 0.0), after=None, ends=(None, None)):
        """An arc: radius of its axis [m], angle [deg], turning towards the vector
        ``toward``. The x axis of the section points to the centre of the arc."""
        t = np.asarray(toward, dtype=float)
        if after is not None:
            direction = self.bodies[after].end()[1][2]
        d = np.asarray(direction, dtype=float)
        d = d / np.linalg.norm(d)
        if np.linalg.norm(np.cross(d, t)) < 1e-6 * np.linalg.norm(t):
            raise ValueError("toward must not be parallel to the direction")
        total = np.radians(angle) * radius
        n = max(2, int(np.ceil(angle / 360 * 2 * self.n_arc)))
        return self._add(name, [shape] * (n + 1), np.linspace(0, total, n + 1), start, d,
                         np.cross(d, t), after, ends, float(radius), False)

    def mesh(self, name, vertices, faces, solid=False):
        """A closed triangle mesh [m], for example from ``read_step(...).mesh()``. It
        cannot be cut by other parts: give the whole volume as one mesh."""
        v, f = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)
        v, inv = np.unique(np.round(v, 9), axis=0, return_inverse=True)
        f = inv.ravel()[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        c = v[f] - v.mean(axis=0)
        if np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])) > 0:     # outward normals
            f = f[:, ::-1]
        if name in self._mesh:
            raise ValueError(f"there is already a part {name!r}")
        self._mesh[name] = (v, f if not solid else f[:, ::-1], np.full(len(f), name, dtype=object))
        return self

    def stl(self, name, path, scale=1.0, solid=False):
        """The same from an STL file, binary or text; scale: 1e-3 for a file in mm."""
        v = read_stl(path) * scale
        return self.mesh(name, v.reshape(-1, 3), np.arange(3 * len(v)).reshape(-1, 3), solid)

    def mark(self, tag, center, size, of=None):
        """Give the surfaces inside a region a tag of their own (a pump, a leak, a
        heated area). size: a radius, or the three sides of a box [m]; of: only surfaces
        with this tag. Follows the triangles, which are at most a cell large."""
        self._marks.append((tag, np.asarray(center, dtype=float),
                            np.asarray(size, dtype=float), of))
        return self

    def _add(self, name, shapes, w, start, direction, up, after, ends, bend, solid):
        shapes = [q if isinstance(q, Shape) else circle(q) for q in shapes]
        th = np.concatenate([2 * np.pi * np.arange(self.n_arc) / self.n_arc,
                             *[q.corners() % (2 * np.pi) for q in shapes]])
        th = np.unique(np.round(th, 9) % round(2 * np.pi, 9))
        rings = np.array([q.radius(th)[:, None] * np.column_stack([np.cos(th), np.sin(th)])
                          for q in shapes])
        origin, axes = np.asarray(start, dtype=float), None
        step = None
        if name in self._mesh:
            raise ValueError(f"there is already a part {name!r}")
        if after is not None:
            if after not in self.bodies:
                raise KeyError(f"no part {after!r}")
            origin, before = self.bodies[after].end()
            axes = _frame(before[2], up if up is not None else before[1])
            if self._ends[after][1] is None:
                raise ValueError(f"something already follows {after!r}, or its end is open")
            step = self._step(after, axes, rings[0], th)
            self._open_end(after)
        else:
            axes = _frame(direction, up)
        b = Body(name, origin, axes, np.asarray(w, dtype=float), rings, bend, solid)
        n, m = len(th), len(rings)
        v = np.concatenate([b.place(r[:, 0], r[:, 1], np.full(n, z)) for r, z in zip(rings, b.w)])
        k = np.arange(n)
        j = (k + 1) % n
        f = np.concatenate([np.vstack([np.c_[k, k + n, j], np.c_[j, k + n, j + n]]) + i * n
                            for i in range(m - 1)])                 # normals inwards
        tags = [np.full(len(f), name, dtype=object)]
        ends = [name if e is None else e for e in ends]
        faces, base = [f], len(v)
        for end, tag in enumerate(ends):
            if end == 0 and after is not None:
                continue
            z = b.w[-1 if end else 0]
            v = np.vstack([v, b.place(np.zeros(1), np.zeros(1), np.array([z]))])
            q = np.c_[k, j, np.full(n, base)]
            if end:
                q = np.c_[j, k, np.full(n, base)] + np.array([(m - 1) * n, (m - 1) * n, 0])
            faces.append(q)
            tags.append(np.full(n, tag, dtype=object))
            base += 1
        if step is not None:
            faces.append(step[1] + base)
            v = np.vstack([v, step[0]])
            tags.append(np.full(len(step[1]), name, dtype=object))
        f, tags = np.vstack(faces), np.concatenate(tags)
        self.bodies[name] = b
        self._mesh[name] = (v, f if not solid else f[:, ::-1], tags)
        self._ends[name] = ends
        return self

    def _step(self, after, axes, ring, th):
        """The flat ring between the end of a part and the start of the next one."""
        b = self.bodies[after]
        o, before = b.end()
        turn = before[:2] @ axes[:2].T              # old section seen in the new frame
        old = b.rings[-1] @ turn
        t = np.unique(np.round(np.concatenate(
            [th, np.arctan2(old[:, 1], old[:, 0]) % (2 * np.pi)]), 9))
        u = np.column_stack([np.cos(t), np.sin(t)])
        r0, r1 = _polygon_radius(old, t), _polygon_radius(ring, t)
        if np.max(np.abs(r0 - r1)) < 1e-7:
            return None
        n, k = len(t), np.arange(len(t))
        j = (k + 1) % n
        p = np.vstack([r0[:, None] * u, r1[:, None] * u])
        v = o + p @ axes[:2]
        f = np.vstack([np.c_[k, k + n, j], np.c_[j, k + n, j + n]])    # normal: as of a wall
        size = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        return v, f[size > 1e-14]

    def _open_end(self, name):
        v, f, t = self._mesh[name]
        b = self.bodies[name]
        n = b.rings.shape[1]
        middle = np.argmin(np.linalg.norm(v - b.end()[0], axis=1))
        keep = ~np.any(f == middle, axis=1)
        if (~keep).sum() != n:
            raise ValueError(f"the end of {name!r} is not a plain end")
        self._mesh[name] = (v, f[keep], t[keep])
        self._ends[name][1] = None

    # ---- the volume

    def depth(self, points):
        """How deep points are inside the chamber [m] (negative: outside, or in an
        obstacle). Swept parts only."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        out = np.full(len(points), -np.inf)
        for b in self.bodies.values():
            if not b.solid:
                out = np.maximum(out, b.depth(points))
        for b in self.bodies.values():
            if b.solid:
                out = np.minimum(out, -b.depth(points))
        return out

    def scene(self, size=None) -> Scene:
        """The surfaces, with triangles not longer than size [m]."""
        sc, names = Scene(), []
        for name, (v, f, t) in self._mesh.items():
            if size is not None:
                v, f, t = refine(v, f, t, size)
            t = t.copy()
            c = v[f].mean(axis=1)
            for tag, middle, extent, of in self._marks:
                d = np.abs(c - middle)
                m = np.all(d <= extent / 2, axis=1) if extent.size == 3 \
                    else np.linalg.norm(d, axis=1) <= extent
                t[m & ((t == of) if of is not None else True)] = tag
            sc.add_mesh(v, f, list(t))
            names.append(name)
        for tag, *_ in self._marks:
            if tag not in sc.tags:
                raise ValueError(f"mark {tag!r}: no surface in its region")
        if len(self.bodies) > 1:
            body = [self.bodies.get(n) for n in names]
            test = _Together(sc, body)
            sc.add_union(test.hollow + test.solids, test)
        return sc


class _Together:
    """What is left of the walls of parts that form one volume. Called with hits (or points on
    the triangles) it tells which are no wall: those inside another part or an obstacle, those
    where an obstacle stands on a wall, and all but one of the walls that lie on each other in
    the same plane and face the same way. Of these, a surface with a tag of its own (an end or a
    mark) stays, otherwise that of the part added first."""

    def __init__(self, scene, bodies):
        self.bodies = bodies
        self.hollow = [k for k, b in enumerate(bodies) if b is not None and not b.solid]
        self.solids = [k for k, b in enumerate(bodies) if b is not None and b.solid]
        self._own = [scene.tags.get(b.name, -1) if b is not None else -1 for b in bodies]
        self._single = {}

    def __call__(self, scene, obj, prim, u, v):
        bad, (rows, *_) = self.look(scene, obj, prim, u, v)
        bad[rows] = True
        return bad

    def look(self, scene, obj, prim, u, v):
        """(no wall, (rows, object, triangle, u, v)): the second for hits on a wall that lies on
        another one, with the place on the one that stays."""
        c = np.empty((len(obj), 3, 3))
        for o in np.unique(obj):
            m = obj == o
            q = scene.parts[scene.objects[o][1]]
            c[m] = q[0][q[1][prim[m]]]
        p = (1 - u - v)[:, None] * c[:, 0] + u[:, None] * c[:, 1] + v[:, None] * c[:, 2]
        bad, inside, deep_in = (np.zeros(len(obj), dtype=bool) for _ in range(3))
        touch = np.zeros(len(obj), dtype=bool)          # on the surface of another part
        on_solid = np.zeros(len(obj), dtype=bool)
        wall = np.isin(obj, self.hollow)
        for k in self.hollow:
            deep = self.bodies[k].depth(p)
            bad |= wall & (obj != k) & (deep > MARGIN)
            inside |= deep > -MARGIN
            deep_in |= deep > MARGIN
            touch |= (obj != k) & (np.abs(deep) <= MARGIN)
        bad |= ~wall & ~inside
        for k in self.solids:
            deep = self.bodies[k].depth(p)
            bad |= (obj != k) & (deep > MARGIN)
            on_solid |= (obj != k) & (np.abs(deep) <= MARGIN)
        touch |= on_solid
        i = np.nonzero(touch & ~bad)[0]
        none = np.zeros(0, dtype=np.int64)
        if len(i) == 0:
            return bad, (none, none, none, np.zeros(0), np.zeros(0))
        n = np.cross(c[i, 1] - c[i, 0], c[i, 2] - c[i, 0])          # towards the gas
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        # an obstacle that stands on a wall or on another obstacle: no gas between them
        q = np.nonzero(on_solid[i] | (~wall[i] & ~deep_in[i]))[0]
        if len(q):
            front = p[i[q]] + 10 * MARGIN * n[q]
            shut = ~wall[i[q]]
            for k in self.hollow:
                shut &= self.bodies[k].depth(front) <= -MARGIN
            for k in self.solids:
                shut |= (obj[i[q]] != k) & (self.bodies[k].depth(front) > 0)
            bad[i[q[shut]]] = True
            keep = ~bad[i]
            i, n = i[keep], n[keep]
        return bad, self._first(scene, obj, prim, u, v, p, n, i)

    def _first(self, scene, obj, prim, u, v, p, n, i):
        """The wall that stays, for the points i that may lie on several."""
        def rank(k, tri):       # smaller: stays
            tag = scene.parts[scene.objects[k][1]][2][tri]
            return np.where(tag == self._own[k], len(self.bodies), 0) + k

        best = np.empty(len(i), dtype=np.int64)
        for o in np.unique(obj[i]):
            m = obj[i] == o
            best[m] = rank(o, prim[i[m]])
        new = [obj[i].copy(), prim[i].copy(), u[i].copy(), v[i].copy()]
        moved = np.zeros(len(i), dtype=bool)
        for k in self.hollow + self.solids:
            m = np.nonzero(obj[i] != k)[0]
            if len(m) == 0:
                continue
            h = self._alone(scene, k).trace(p[i[m]] + 10 * MARGIN * n[m], -n[m])
            on = np.abs(h.t - 10 * MARGIN) <= 2 * MARGIN
            m, h = m[on], type(h)(*(x[on] for x in h))
            v0, f, _ = scene.parts[scene.objects[k][1]]
            c = v0[f[h.prim]]
            a = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
            along = np.einsum("ij,ij->i", a, n[m]) / np.maximum(np.linalg.norm(a, axis=1), 1e-300)
            r = rank(k, h.prim)
            on = (along > 1 - 1e-6) & (r < best[m])
            m = m[on]
            best[m], moved[m] = r[on], True
            for x, y in zip(new, (np.full(len(m), k), h.prim[on], h.u[on], h.v[on])):
                x[m] = y
        return i[moved], *(x[moved] for x in new)

    def _alone(self, scene, k):
        if k not in self._single:
            v, f, _ = scene.parts[scene.objects[k][1]]
            self._single[k] = Scene()
            self._single[k].add_mesh(v, f, "")
        return self._single[k]


def refine(v, f, t, size):
    """Halve the edges longer than size until none is left. An edge is halved in both
    triangles that share it: no gaps open."""
    v, f, t = np.asarray(v, dtype=float), np.asarray(f), np.asarray(t)
    done_f, done_t = [], []
    while len(f):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        key = e[:, 0] * (len(v) + 1) + e[:, 1]
        long = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) > size
        hit = long.reshape(3, -1).any(axis=0)
        done_f.append(f[~hit])
        done_t.append(t[~hit])
        if not hit.any():
            break
        new = np.full(len(e), -1)
        _, first, inv = np.unique(key[long], return_index=True, return_inverse=True)
        new[long] = len(v) + inv
        ends = e[long][first]
        v = np.vstack([v, v[ends].mean(axis=1)])
        m = new.reshape(3, -1).T[hit]
        f, t = f[hit], t[hit]
        out, tags = [], []
        for cut in range(1, 8):
            q = (m >= 0) @ np.array([1, 2, 4]) == cut
            if not q.any():
                continue
            a, b, c = f[q].T
            ab, bc, ca = m[q].T
            tri = {1: [(a, ab, c), (ab, b, c)], 2: [(b, bc, a), (bc, c, a)],
                   4: [(c, ca, b), (ca, a, b)],
                   3: [(b, bc, ab), (ab, bc, a), (bc, c, a)],
                   6: [(c, ca, bc), (bc, ca, b), (ca, a, b)],
                   5: [(a, ab, ca), (ca, ab, c), (ab, b, c)],
                   7: [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]}[cut]
            out += [np.column_stack(x) for x in tri]
            tags += [t[q]] * len(tri)
        f, t = np.vstack(out), np.concatenate(tags)
    return v, np.vstack(done_f), np.concatenate(done_t)


def read_stl(path):
    """Corners (n, 3, 3) of the triangles of an STL file, in the unit of the file."""
    with open(path, "rb") as fh:
        data = fh.read()
    n = int(np.frombuffer(data[80:84], "<u4")[0]) if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n:
        rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                       ("a", "<u2")]))
        return rec["v"].astype(float)
    rows = [q.split()[1:4] for q in data.decode("ascii", "replace").splitlines()
            if q.split()[:1] == ["vertex"]]
    if not rows or len(rows) % 3:
        raise ValueError(f"{path}: not an STL file")
    return np.array(rows, dtype=float).reshape(-1, 3, 3)


class SurfacePatches(Patches):
    """Patches of a scene without an axis: triangles grouped by cubes of the given
    size, by the side they face, and by tag and part. The triangles must not be larger
    than the cells (``Chamber.scene(size)``), their normals must point to the gas."""

    def __init__(self, scene: Scene, size: float):
        self.scene, self.size, self.axis = scene, float(size), None
        c, tag, obj = [], [], []
        self.offset = np.zeros(len(scene.objects), dtype=np.int64)
        for o, ob in enumerate(scene.objects):
            if ob[0] != "mesh":
                raise NotImplementedError("perforated plates in Kiryu: use add_screen or a port")
            v, f, t = scene.parts[ob[1]]
            self.offset[o] = sum(map(len, tag))
            c.append((ob[2] + v @ ob[3])[f])
            tag.append(t)
            obj.append(np.full(len(f), o))
        self.corners, self.tag, self.object = (np.concatenate(q) for q in (c, tag, obj))
        c = self.corners
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        double = np.linalg.norm(n, axis=1)
        self.tri_area = double / 2
        self.normal = n / np.where(double > 0, double, 1.0)[:, None]
        self.sign = np.ones(len(scene.objects))
        middle = c.mean(axis=1)
        lo = middle.min(axis=0)
        cell = np.floor((middle - lo) / size + 1e-6).astype(np.int64)
        side = np.argmax(np.abs(self.normal) + [2e-6, 1e-6, 0], axis=1)
        side = 2 * side + (np.take_along_axis(self.normal, side[:, None], axis=1)[:, 0] > 0)
        key = np.column_stack([self.object, self.tag, side, cell])
        self.keys, pid = np.unique(key, axis=0, return_inverse=True)
        pid = pid.ravel()
        order = np.argsort(pid, kind="stable")
        self.tri_patch, self.strip_tri, self.strip_patch = pid, order, pid[order]
        self.strip_area = self.tri_area[order]
        self.area = np.bincount(pid, weights=self.tri_area, minlength=len(self.keys))
        first = order[np.searchsorted(self.strip_patch, np.arange(len(self.keys)))]
        self.patch_tag, self.patch_object = self.tag[first], self.object[first]
        self.center = np.stack([np.bincount(pid, weights=self.tri_area * middle[:, k])
                                for k in range(3)], axis=1) / self.area[:, None]
        self.piece = np.unique(np.floor((self.center - lo) / (4 * size)).astype(np.int64), axis=0,
                               return_inverse=True)[1].ravel()

    def points(self, strip, x, y):
        """Points on the strips from two random numbers x, y in [0, 1] each: (positions, triangles,
        barycentric coordinates)."""
        t = self.strip_tri[strip]
        r = np.sqrt(x)
        bary = np.column_stack([1 - r, r * (1 - y), r * y])
        return np.einsum("ij,ijk->ik", bary, self.corners[t]), t, bary

    def find(self, obj, tri, u, v):
        """Patch at a hit (object, triangle) of the scene; -1 for a miss."""
        obj = np.asarray(obj)
        ok = obj >= 0
        out = np.full(len(ok), -1, dtype=np.int64)
        out[ok] = self.tri_patch[self.offset[obj[ok]] + np.asarray(tri)[ok]]
        return out

    def select(self, tag=None, center=None, radius=None):
        """Mask over the triangles, for ``Kiryu.add_pump``: by tag (one or several),
        or within a radius of a point."""
        t = self.strip_tri
        m = np.ones(len(t), dtype=bool)
        if tag is not None:
            tags = [tag] if isinstance(tag, str) else list(tag)
            for q in tags:
                if q not in self.scene.tags:
                    raise KeyError(f"no surface has the tag {q!r}")
            m &= np.isin(self.tag[t], [self.scene.tags[q] for q in tags])
        if center is not None:
            m &= np.linalg.norm(self.corners[t].mean(axis=1) - np.asarray(center), axis=1) <= radius
        return m
