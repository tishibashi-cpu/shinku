"""Pumping ports: the effective speed of a pump behind a screen with slots.

A port is a small scene of its own: the screen between the chamber and the pump
(flat, or bent around the chamber), the housing behind it, and the surfaces that
pump. Coordinates: u along the chamber, v across, w from the inner face of the
screen (its lowest line, if it is bent) towards the pump. Origin in the middle of
the screen.

``Port.speed`` follows molecules that enter the openings of the screen with the
cosine distribution, until they are pumped or come back through an opening. What is
pumped, divided by what arrives, gives the effective speed at the chamber wall

    S = (area of the openings) (v / 4) (pumped part),

relative to the pressure of the gas arriving at the screen: the ``speed`` of
``Kiryu.add_pump``. The paths do not depend on the gas. Each molecule carries one
weight per gas, so that all gases come from the same paths.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..kosen.scene import HoleArray, Plate, Scene, plate_mesh
from .gas import mean_speed
from .patches import _cosine

OPENING = "opening"


def slots(length, width, pitch_u, pitch_v, n_u, n_v, shape="rectangle") -> HoleArray:
    """n_u by n_v equal openings around the middle of the screen [m]. length: along the
    chamber; width: across, on the inner face; shape "rectangle", "slot" (round ends,
    length included) or "circle" (diameter = length)."""
    a, b = length / 2, width / 2
    if shape == "circle":
        b = 0.0
    elif shape == "slot":
        if length < width:
            raise ValueError("slot: the length includes the round ends")
        a -= b
    return HoleArray(shape, -(n_u - 1) / 2 * pitch_u, -(n_v - 1) / 2 * pitch_v,
                     pitch_u, pitch_v, n_u, n_v, a, b)


def add_screen(scene: Scene, holes, thickness, size, radius=None, n_arc=None) -> float:
    """A screen with openings (``slots``; several arrays may be given), closed by
    surfaces with the tag "opening" on the chamber side. size: (along u, along v) [m],
    must cover the housing; radius: inner radius of a round chamber around which the
    screen is bent (v is then the length of the arc, at most half the circle).
    Returns the area of the openings [m^2]."""
    holes = [holes] if isinstance(holes, HoleArray) else list(holes)
    lu, lv = size
    if n_arc is None:       # sides of the polygon of a round opening: 0.3 % of the area
        n_arc = 4 if all(h.shape == "rectangle" for h in holes) else 48
    if radius is not None and lv > np.pi * radius * (1 + 1e-12):
        raise ValueError("a bent screen covers at most half the circle")
    moved = [HoleArray(h.shape, h.u0 + lu / 2, h.v0 + lv / 2, h.pu, h.pv, h.nu, h.nv, h.a, h.b)
             for h in holes]
    for h in moved:
        if 2 * h.half_sizes[0] > h.pu or 2 * h.half_sizes[1] > h.pv:
            raise ValueError("the openings overlap: the pitch is too small")
    p = Plate(np.zeros(3), np.eye(3), lu, lv, thickness, moved)
    v, f, t = plate_mesh(p, n_arc, 0, 1)
    # caps: from the middle of each opening to the edges of its wall at w = 0
    wall = f[t == 1]
    e = np.concatenate([wall[:, [0, 1]], wall[:, [1, 2]], wall[:, [2, 0]]])
    e = e[np.all(v[e, 2] == 0, axis=1)]
    middle = np.concatenate([
        np.stack(np.meshgrid(h.u0 + np.arange(h.nu) * h.pu, h.v0 + np.arange(h.nv) * h.pv,
                             indexing="ij"), axis=-1).reshape(-1, 2) for h in moved])
    m = v[e].mean(axis=1)[:, :2]
    own = np.concatenate([np.argmin(((m[k:k + 2000, None] - middle[None]) ** 2
                                     / _cell(moved)[None]).sum(axis=2), axis=1)
                          for k in range(0, len(m), 2000)])
    cap_v = np.vstack([v, np.c_[middle, np.zeros(len(middle))]])
    cap_f = np.column_stack([e, len(v) + own])

    def place(q):
        x, y, w = q[:, 0] - lu / 2, q[:, 1] - lv / 2, q[:, 2]
        if radius is None:
            return np.column_stack([x, y, w])
        phi = y / radius
        return np.column_stack([x, (radius + w) * np.sin(phi),
                                (radius + w) * np.cos(phi) - radius])

    if radius is not None:
        v, f, t = _split(v, f, t, radius)
    scene.add_mesh(place(v), f, [("screen", "screen_hole")[k] for k in t])
    # normals of the caps point into the port
    g = place(cap_v)
    into = place(cap_v[cap_f].mean(axis=1) + [0, 0, 1e-3 * thickness]) \
        - place(cap_v[cap_f].mean(axis=1))
    n = np.cross(g[cap_f[:, 1]] - g[cap_f[:, 0]], g[cap_f[:, 2]] - g[cap_f[:, 0]])
    back = np.einsum("ij,ij->i", n, into) < 0
    cap_f[back] = cap_f[back][:, ::-1]
    scene.add_mesh(g, cap_f, OPENING)
    return float(0.5 * np.linalg.norm(n, axis=1).sum())


def _cell(holes):
    return np.concatenate([np.tile([h.pu**2, h.pv**2], (h.nu * h.nv, 1)) for h in holes])


def _split(v, f, t, radius, step=np.radians(12)):
    """Halve the triangles that are too wide to be bent, until none is left. Edges are
    halved in all triangles that share them, so no gaps open."""
    limit = step * radius
    while True:
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        wide = np.abs(v[e[:, 0], 1] - v[e[:, 1], 1]) > limit
        if not wide.any():
            return v, f, t
        edges, inv = np.unique(e, axis=0, return_inverse=True)
        cut = np.zeros(len(edges), dtype=bool)
        cut[inv.ravel()[wide]] = True
        new = np.full(len(edges), -1)
        new[cut] = len(v) + np.arange(cut.sum())
        v = np.vstack([v, v[edges[cut]].mean(axis=1)])
        m = new[inv.ravel()].reshape(3, -1).T              # middles of the edges 01, 12, 20
        out, tags = [], []
        for tri, q, tag in zip(f, m, t):
            ring = [p for k in range(3) for p in (tri[k], q[k]) if p >= 0]
            k0 = next((k for k in range(len(ring)) if ring[k] >= len(v) - cut.sum()), 0)
            ring = ring[k0:] + ring[:k0]
            for k in range(1, len(ring) - 1):
                out.append((ring[0], ring[k], ring[k + 1]))
                tags.append(tag)
        f, t = np.array(out), np.array(tags)


@dataclass
class Section:
    """A straight piece of the housing: shape "circle" (size = inner diameter) or
    "rectangle" (size = (along u, along v)), length along w [m]."""

    shape: str
    size: object
    length: float
    tag: str = "housing"

    def radius(self, theta):
        """Distance [m] from the axis to the wall in the directions theta [rad]."""
        c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
        if self.shape == "circle":
            return np.full_like(theta, self.size / 2)
        if self.shape != "rectangle":
            raise ValueError(f"unknown shape {self.shape!r}")
        with np.errstate(divide="ignore"):
            return np.minimum(self.size[0] / 2 / c, self.size[1] / 2 / s)

    def corners(self):
        """Directions [rad] of the corners; none for a circle."""
        if self.shape == "circle":
            return np.zeros(0)
        a = np.arctan2(self.size[1], self.size[0])
        return np.array([a, np.pi - a, np.pi + a, 2 * np.pi - a])


def add_housing(scene: Scene, start, sections, bottom="housing", n_arc=96):
    """The space behind the screen: straight pieces one after the other from w = start,
    centred on the port, closed at both ends. start: where the housing begins; for a
    flat screen its thickness (the screen is the lid); for a screen bent around a pipe
    a negative value, the housing reaching up the sides of the pipe. bottom: tag of the
    last end, e.g. "pump"."""
    th = np.concatenate([2 * np.pi * np.arange(n_arc) / n_arc, *[q.corners() for q in sections]])
    th = np.unique(np.round(th, 12))
    n, k = len(th), np.arange(len(th))
    j = (k + 1) % n

    def ring(section, w):
        r = section.radius(th) if section is not None else np.zeros(n)
        return np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n, w)])

    def band(a, b, tag):
        f = np.vstack([np.c_[k, j, j + n], np.c_[k, j + n, k + n]])
        v = np.vstack([a, b])
        size = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        if np.any(size > 0):
            scene.add_mesh(v, f[size > 0], tag)

    w, last = float(start), None
    for q in sections:
        if last is not None or start < 0:                   # a step, or the upper end
            band(ring(last, w), ring(q, w), q.tag)
        band(ring(q, w), ring(q, w + q.length), q.tag)
        w, last = w + q.length, q
    band(ring(last, w), ring(None, w), bottom)


def add_panel(scene: Scene, center, half_u, half_v, tag):
    """A thin rectangle inside the housing (a getter strip): middle and the two half
    sides as vectors. Both faces are met by the gas and have the tag."""
    c, a, b = (np.asarray(x, dtype=float) for x in (center, half_u, half_v))
    return scene.add_mesh(np.array([c - a - b, c + a - b, c + a + b, c - a + b]),
                          np.array([[0, 1, 2], [0, 2, 3]]), tag)


@dataclass
class PortSpeed:
    """Result of ``Port.speed``; dictionaries by gas."""

    speed: dict             # effective speed at the chamber wall [m^3/s]
    error: dict             # its standard error [m^3/s]
    pumped: dict            # pumped part of the molecules entering the openings
    openings: float         # area of the openings [m^2]
    lost: float             # part of the molecules that left through gaps of the scene
    hits: float             # wall hits per molecule


class Port:
    """A port: a scene closed by openings (``add_screen``), and what pumps in it.

    pumps: {tag: sticking} or {tag: {gas: sticking}}. speeds: {tag: {gas: m^3/s}}
    for a pump whose nominal speed is known: it is spread over the surface with that
    tag, relative to the gas arriving there. Gases that are not named are not pumped."""

    def __init__(self, scene: Scene, pumps=None, speeds=None, opening=OPENING):
        self.scene, self.opening, self._seen = scene, opening, {}
        self.pumps, self.speeds = dict(pumps or {}), dict(speeds or {})
        for name in [opening, *self.pumps, *self.speeds]:
            if name not in scene.tags:
                raise KeyError(f"no surface has the tag {name!r}")
        if set(self.pumps) & set(self.speeds):
            raise ValueError("give either sticking or speed for a surface")

    def area(self, tag, faces=1) -> float:
        """Area of the surfaces with a tag [m^2]. What is hidden inside or below another part of a
        ``Chamber`` does not count (by random points, to about 0.3 %)."""
        k, out = self.scene.tags[tag], 0.0
        for i, ob in enumerate(self.scene.objects):
            out += self.scene.areas(i)[self.scene.parts[ob[1]][2] == k].sum()
        if self.scene.unions and tag not in self._seen:
            ob, tri, c, size = self._surface(tag)
            m, rng = 2**17, np.random.default_rng(0)
            j = np.searchsorted(np.cumsum(size) / size.sum(), (np.arange(m) + rng.random(m)) / m)
            j = np.minimum(j, len(c) - 1)
            a, b = rng.random((2, m))
            a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
            self._seen[tag] = float(np.mean(self._free(ob[j], tri[j], a, b)))
        return faces * float(out) * self._seen.get(tag, 1.0)

    def _surface(self, tag):
        """Triangles with a tag: object, number, corners, twice the area."""
        sc, rows = self.scene, []
        for i, ob in enumerate(sc.objects):
            v, f, t = sc.parts[ob[1]]
            j = np.nonzero(t == sc.tags[tag])[0]
            rows.append((np.full(len(j), i), j, (ob[2] + v @ ob[3])[f[j]]))
        o, j, c = (np.concatenate(q) for q in zip(*rows))
        return o, j, c, np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1)

    def _free(self, obj, tri, u, v):
        """Points on triangles that are really wall: not hidden by another part."""
        ok = np.ones(len(obj), dtype=bool)
        for objs, test in self.scene.unions:
            m = np.nonzero(np.isin(obj, objs))[0]
            if len(m):
                ok[m] &= ~test(self.scene, obj[m], tri[m], u[m], v[m])
        return ok

    def sticking(self, gas, temperature=293.15) -> dict:
        """{tag: part of the arriving molecules that stays} for a gas."""
        out = {t: float(c.get(gas, 0.0) if isinstance(c, dict) else c)
               for t, c in self.pumps.items()}
        for t, s in self.speeds.items():
            out[t] = 4 * s.get(gas, 0.0) / (self.area(t) * mean_speed(gas, temperature))
        for t, c in out.items():
            if not 0 <= c <= 1:
                raise ValueError(f"{t!r}, {gas}: {c:.3g} of the arriving molecules would "
                                 "have to stay; the surface is too small for this speed")
        return out

    def speed(self, gases=("H2", "CO", "CO2", "CH4"), n=200_000, temperature=293.15,
              seed=1) -> PortSpeed:
        """Effective speeds. n: number of molecules."""
        return self._follow(gases, n, temperature, seed)[0]

    def _follow(self, gases, n, temperature, seed, catch=None):
        """``PortSpeed``, and where and in what direction molecules arrived at the surface with the
        tag ``catch``: position, direction, cosine of the angle to its normal, and the weight per
        molecule that entered (of the first gas)."""
        gases = [gases] if isinstance(gases, str) else list(gases)
        sc, rng = self.scene, np.random.default_rng(seed)
        keep = np.zeros((max(sc.tags.values()) + 1, len(gases)))
        for k, g in enumerate(gases):
            for t, c in self.sticking(g, temperature).items():
                keep[sc.tags[t], k] = c
        gate = sc.tags[self.opening]
        ob, tri, c, size = self._surface(self.opening)
        nor = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        nor /= np.where(size > 0, size, 1.0)[:, None]
        area = self.area(self.opening)
        if not area > 0:
            raise ValueError(f"{self.opening!r} is hidden inside another part")
        cum = np.cumsum(size) / size.sum()
        # uniform on the openings, evenly over their area
        k = np.minimum(np.searchsorted(cum, (np.arange(n) + rng.random(n)) / n), len(c) - 1)
        a, b = rng.random((2, n))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        redo = np.nonzero(~self._free(ob[k], tri[k], a, b))[0] if sc.unions else ()
        while len(redo):        # hidden places of the opening: others instead
            k[redo] = np.minimum(np.searchsorted(cum, rng.random(len(redo))), len(c) - 1)
            p, q = rng.random((2, len(redo)))
            a[redo], b[redo] = np.where(p + q > 1, 1 - p, p), np.where(p + q > 1, 1 - q, q)
            redo = redo[~self._free(ob[k[redo]], tri[k[redo]], a[redo], b[redo])]
        x = c[k, 0] + a[:, None] * (c[k, 1] - c[k, 0]) + b[:, None] * (c[k, 2] - c[k, 0])
        normal, w, own = nor[k], np.ones((n, len(gases))), np.arange(n)
        got = np.zeros((n, len(gases)))
        lost = hits = 0
        caught = []
        while len(x):
            d = _cosine(normal, rng.random(len(x)), rng.random(len(x)))
            h = sc.trace(x + 1e-9 * normal, d)
            out = h.object < 0
            lost += out.sum()
            go = ~out & (h.tag != gate)
            hits += go.sum()
            x = x[go] + 1e-9 * normal[go] + h.t[go, None] * d[go]
            normal, w, own, s = h.normal[go], w[go], own[go], keep[h.tag[go]]
            got[own] += w * s
            if catch is not None:
                m = h.tag[go] == sc.tags[catch]
                e = d[go][m]
                caught.append((x[m], e, -np.einsum("ij,ij->i", e, normal[m]), (w * s)[m, 0] / n))
            w = w * (1 - s)
            # molecules of little weight: most are dropped, the others count for them
            top = w.max(axis=1, initial=0.0)
            low = top < 1e-2
            if low.any():
                stay = ~low | (rng.random(len(w)) < top / 1e-2)
                w[low] /= np.maximum(top[low, None] / 1e-2, 1e-300)
                x, normal, w, own = x[stay], normal[stay], w[stay], own[stay]
        if lost > 1e-4 * n:
            warnings.warn(f"{100 * lost / n:.2g}% of the molecules left through gaps of the port",
                          stacklevel=2)
        full = {g: area * mean_speed(g, temperature) / 4 for g in gases}
        part, err = got.mean(axis=0), got.std(axis=0) / np.sqrt(n)
        r = PortSpeed({g: float(full[g] * p) for g, p in zip(gases, part)},
                      {g: float(full[g] * p) for g, p in zip(gases, err)},
                      {g: float(p) for g, p in zip(gases, part)},
                      float(area), float(lost / n), float(hits / n))
        if catch is None:
            return r, None
        empty = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
        return r, tuple(np.concatenate(q) for q in zip(empty, *caught))
