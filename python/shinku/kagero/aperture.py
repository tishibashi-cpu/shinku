"""How large the amplitudes of a particle may be before it hits the chamber.

A particle with the amplitudes A_1, A_2 of the two transverse modes (``optics``) passes a
place k, over many turns, at all points A_1 v_1(phi_1) + A_2 v_2(phi_2) around the closed orbit.
It is lost if one of them is outside the chamber. ``Aperture`` holds the largest amplitudes as a
curve in the plane of A_1 and A_2, the smallest over all places. Nothing is assumed about the
shape of the chamber, the position of the orbit in it or the coupling; the motion is linear, except
for the ``Kick`` of nonlinear collimators, and all phases are taken to occur before damping matters.
"""

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass, field

import numpy as np

from ..kosen.wall3d import S_TOL, TWO_PI, Wall3D
from .optics import Optics

FAR = 1e3           # [m], no wall


@dataclass
class Jaws:
    """Limits x = (from, to), y = (from, to) in the coordinates of the lattice [m] at s, None:
    no limit. replace: length on both sides over which the wall is left out [m], so that
    a collimator drawn in the wall can also be opened."""

    name: str
    s: float
    x: tuple = None
    y: tuple = None
    replace: float = 0.0


@dataclass
class Kick:
    """A thin sextupole at s (k2, sk2: SAD's integrated K2 and SK2 [1/m^2]) in front of a
    collimator at ``to``: together a nonlinear collimator."""

    s: float
    to: float
    k2: float = 0.0
    sk2: float = 0.0


class _Tube:
    """The sections of one tube, by s."""

    def __init__(self, wall, secs):
        self.s = np.array([q.s for q in secs])
        self.shapes = [wall.shapes[q.shape] for q in secs]


def _outline(tube, s, side):
    """Outline (m, 2) of a tube at s; side: "left" or "right" of a step there."""
    ss = tube.s
    if side == "right":
        k = np.searchsorted(ss, s + S_TOL, side="right") - 1
    else:
        k = np.searchsorted(ss, s - S_TOL, side="left") - 1
    k = min(max(k, 0), len(ss) - 2)
    d = ss[k + 1] - ss[k]
    f = min(max((s - ss[k]) / d, 0.0), 1.0) if d > 0 else float(side == "right")
    a, b = tube.shapes[k], tube.shapes[k + 1]
    th = np.unique(np.concatenate([TWO_PI * np.arange(90) / 90, a.polar()[0], b.polar()[0]]))
    r = (1 - f) * a.radius(th) + f * b.radius(th)
    return (1 - f) * a.r0 + f * b.r0 + r[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)


def _crossings(poly, origin, u):
    """Distances from origin at which rays u (n, 2) cross a closed polygon (m, n), inf if not."""
    p = poly - origin
    d = np.roll(p, -1, axis=0) - p
    den = u[:, 0] * d[:, 1, None] - u[:, 1] * d[:, 0, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0])[:, None] / den
        w = (p[:, 0, None] * u[:, 1] - p[:, 1, None] * u[:, 0]) / den
    return np.where((t > 0) & (w >= -1e-12) & (w <= 1 + 1e-12), t, np.inf)


def _free(polys, origin, u):
    """Free distance from origin along u in the union of polygons; 0 outside."""
    reach = np.zeros(len(u))
    cross = [_crossings(p, origin, u) for p in polys]
    for _ in range(2 * len(polys)):
        new = reach.copy()
        for c in cross:
            at = reach + 1e-9
            beyond = np.where(c > at, c, np.inf)
            inside = np.isfinite(beyond).sum(0) % 2 == 1
            new = np.where(inside, np.maximum(new, beyond.min(0)), new)
        if np.array_equal(new, reach):
            break
        reach = new
    return reach


def clearance(wall: Wall3D, s, orbit, n_angles=144, workers=None) -> np.ndarray:
    """Free distance (n, n_angles) [m] from the orbit (n, 2) at the places s to the wall, in the
    directions of ``directions(n_angles)``; the smaller one at a step. workers: processes, by
    default one per core for many places."""
    s, orbit = np.asarray(s, dtype=float), np.asarray(orbit, dtype=float)[:, :2]
    tubes = [_Tube(wall, q) for _, q in wall.tubes()]
    lo, hi = tubes[0].s[[0, -1]]
    if len(s) and (s.min() < lo - S_TOL or s.max() > hi + S_TOL):
        raise ValueError(f"the wall covers s = {lo:g} to {hi:g} m, not {s.min():g} to {s.max():g} m")
    if workers is None:
        workers = (os.cpu_count() or 1) if len(s) > 4000 else 1
    if workers < 2 or "fork" not in multiprocessing.get_all_start_methods():
        return _clearance((tubes, s, orbit, n_angles))
    parts = np.array_split(np.arange(len(s)), 4 * workers)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return np.concatenate(pool.map(_clearance, [(_near(tubes, s[k]), s[k], orbit[k], n_angles)
                                                    for k in parts]))


def _near(tubes, s):
    """The tubes that reach into the range of the places s; the main tube stays the first."""
    return tubes[:1] + [t for t in tubes[1:]
                         if t.s[0] <= s.max() + S_TOL and t.s[-1] >= s.min() - S_TOL]


def _clearance(job):
    tubes, s, orbit, n_angles = job
    u = directions(n_angles)
    lo, hi = tubes[0].s[[0, -1]]
    steps = np.unique(np.concatenate([q.s for q in tubes]))
    out = np.zeros((len(s), n_angles))
    for i, (z, o) in enumerate(zip(s, orbit)):
        near = [q for q in tubes if q.s[0] - S_TOL <= z <= q.s[-1] + S_TOL]
        k = np.searchsorted(steps, z - S_TOL)
        step = k < len(steps) and steps[k] <= z + S_TOL
        r = np.full(n_angles, np.inf)
        for side in ("left", "right") if step else ("right",):
            here = [q for q in near if (q.s[0] < z - S_TOL or q.s[0] <= lo + S_TOL if side == "left"
                                        else q.s[-1] > z + S_TOL or q.s[-1] >= hi - S_TOL)]
            r = np.minimum(r, _free([_outline(q, z, side) for q in here], o, u))
        out[i] = r
    return out


def directions(n):
    """n unit vectors (n, 2) around the beam, at equal angles in x and y."""
    t = _angles(n)
    return np.stack([np.cos(t), np.sin(t)], axis=1)


def _angles(n):
    return TWO_PI * (np.arange(n) + 0.5) / n + 1.2345e-7


def _box(x, y, orbit, n):
    """Free distance in a rectangle, as ``clearance``."""
    u, r = directions(n), np.full(n, FAR)
    for k, lim in enumerate((x, y)):
        if lim is not None:
            lo, hi = lim[0] - orbit[k], lim[1] - orbit[k]
            if not lo < 0 < hi:
                return np.zeros(n)
            r = np.minimum(r, np.where(u[:, k] > 0, hi, lo) / u[:, k])
    return r


@dataclass
class Limit:
    """A place that limits the amplitudes: twice the action it lets pass in each mode [m]."""

    s: float
    name: str
    two_j: tuple
    half_gap: tuple         # smallest distance from the orbit along x and along y [m]


@dataclass
class Aperture:
    """Largest amplitudes: A_1 = a[0] r cos(t), A_2 = a[1] r sin(t) with r(t) in ``radius``."""

    a: np.ndarray                       # limits of A_1 alone and A_2 alone [m^1/2]
    t: np.ndarray
    radius: np.ndarray
    limits: list = field(default_factory=list)      # the tightest places, one Limit each
    walls: tuple = None                 # (s, free distance (n, n_angles), envelopes) for ``momentum``
    boxes: tuple = None                 # (s, free distance (n, 4) to -x, +x, -y, +y [m])
    jaws: list = field(default_factory=list)        # one Limit for each collimator, alone

    @property
    def two_j(self) -> tuple:
        """Twice the largest action of each mode alone [m]."""
        return tuple(float(v)**2 for v in self.a)

    def amplitude(self, g1, g2) -> np.ndarray:
        """Largest f for which the amplitudes (f g1, f g2) survive."""
        p, q = np.asarray(g1) / self.a[0], np.asarray(g2) / self.a[1]
        with np.errstate(divide="ignore"):
            return np.interp(np.arctan2(q, p), self.t, self.radius) / np.hypot(p, q)

    def momentum(self, o: Optics) -> np.ndarray:
        """Largest |delta| that a sudden change of energy at each place of o may have: with it the
        particle also oscillates around the orbit of its new momentum, in all three modes."""
        if self.walls is None:
            return np.full(len(o.s), np.inf)
        inv, env = self.walls[1], self.walls[2]
        kick = o.normal[:, :, 5]
        amp = np.stack([np.hypot(kick[:, 2 * m], kick[:, 2 * m + 1]) for m in range(3)], axis=1)
        need = np.zeros(len(o.s))
        for lo in range(0, len(inv), 500):
            for plane in (0, 1):
                reach = amp @ env[lo:lo + 500, plane].T
                need = np.maximum(need, (reach * inv[lo:lo + 500, plane]).max(1))
        return 1 / need


def _vectors(v, mode, n):
    """Points (k, n, 2) of the ellipse of a mode at places with inverse matrices v; the first
    is the largest x (mode 0) or y (mode 1)."""
    c = v[:, [0, 2]][:, :, 2 * mode:2 * mode + 2]
    p0 = np.arctan2(c[:, mode, 1], c[:, mode, 0])
    p = p0[:, None] + TWO_PI * np.arange(n) / n
    return c[:, None, :, 0] * np.cos(p)[..., None] + c[:, None, :, 1] * np.sin(p)[..., None]


def _need(inv_r, p):
    """|p| / free distance in the direction of p, for points (k, ..., 2)."""
    n = inv_r.shape[1]
    t = np.mod((np.arctan2(p[..., 1], p[..., 0]) - _angles(n)[0]) / TWO_PI * n, n)
    j = t.astype(int) % n
    f = t - np.floor(t)
    k = np.arange(len(p)).reshape((-1,) + (1,) * (p.ndim - 2))
    return np.hypot(p[..., 0], p[..., 1]) * ((1 - f) * inv_r[k, j] + f * inv_r[k, (j + 1) % n])


def _rates(inv_r, v, a1, a2, n):
    """Largest need over the phases at each place (k,) for amplitudes a1, a2."""
    out = np.empty(len(v))
    for lo in range(0, len(v), 2000):
        c = slice(lo, lo + 2000)
        p = a1 * _vectors(v[c], 0, n)[:, :, None] + a2 * _vectors(v[c], 1, n)[:, None]
        out[c] = _need(inv_r[c], p).reshape(len(p), -1).max(1)
    return out


def _tail(o, k, inv_r, a1, a2, n=48):
    """Largest scale of (a1, a2) up to 1 that passes a nonlinear collimator."""
    first = o.at([k.s])
    v = first.inverse
    p = (a1 * _vectors(v, 0, n)[:, :, None] + a2 * _vectors(v, 1, n)[:, None])[0]
    m = o.transfer[k.s, k.to]
    # linear motion: the same phases of both modes, carried on by the matrix
    c = v[0][:4, :4]
    ph = [np.arctan2(v[0][2 * j, 2 * j + 1], v[0][2 * j, 2 * j]) + TWO_PI * np.arange(n) / n
          for j in (0, 1)]
    w = [amp * (c[:, 2 * j, None] * np.cos(ph[j]) + c[:, 2 * j + 1, None] * np.sin(ph[j]))
         for j, amp in enumerate((a1, a2))]
    line = np.einsum("ij,jab->abi", m[[0, 2], :4], w[0][:, :, None] + w[1][:, None])
    dx, dy = kick(p[..., 0], p[..., 1], k.k2, k.sk2)
    bend = m[[0, 2], 1] * dx[..., None] + m[[0, 2], 3] * dy[..., None]
    scale = np.linspace(0, 1, 201)[1:]
    q = scale[:, None, None, None] * line + scale[:, None, None, None]**2 * bend
    lost = _need(np.broadcast_to(inv_r, (len(q), inv_r.shape[1])), q).reshape(len(q), -1).max(1) >= 1
    return scale[np.argmax(lost)] if lost.any() else 1.0


def kick(x, y, k2, sk2):
    """Change of px and py in a thin sextupole of SAD's integrated strengths K2, SK2."""
    f = -0.5 * (k2 + 1j * sk2) * (x + 1j * y)**2
    return f.real, -f.imag


def aperture(o: Optics, wall: Wall3D = None, jaws=(), kicks=(), two_j=(None, None),
             n_curve=33, n_angles=144) -> Aperture:
    """The largest amplitudes in a ring. wall: from s = 0 to the circumference; jaws: list of
    ``Jaws``; kicks: list of ``Kick``, for which o.transfer must hold (s, to); two_j: limits set
    by hand for twice the actions of the two modes [m], in addition. Give ``ring_optics`` the
    sections of the wall as extra places."""
    s, orbit, v, inv_r, names = [], [], [], [], []
    if wall is not None:
        keep = np.ones(len(o.s), bool)
        for j in jaws:
            d = np.abs((o.s - j.s + 0.5 * o.circumference) % o.circumference
                       - 0.5 * o.circumference)
            keep &= d >= j.replace if j.replace > 0 else True
        r = clearance(wall, o.s[keep], o.orbit[keep][:, [0, 2]], n_angles)
        out = np.where(r.min(1) <= 0)[0]
        if len(out):
            raise ValueError(f"the closed orbit is outside the wall at s = {o.s[keep][out[0]]:g} m"
                             f" ({len(out)} places)")
        s, orbit, v, inv_r = [o.s[keep]], [o.orbit[keep]], [o.inverse[keep]], [1 / r]
        at = {}
        for q in wall.sections:
            at.setdefault(round(q.s, 6), q.name)
        names = [at.get(round(z, 6), "") for z in o.s[keep]]
    where = {}
    for j in jaws:
        q = o.at([j.s % o.circumference])
        r = _box(j.x, j.y, q.orbit[0, [0, 2]], n_angles)
        if r.min() <= 0:
            raise ValueError(f"the closed orbit is outside the jaws of {j.name}")
        where[len(names)] = j
        s.append(q.s)
        orbit.append(q.orbit)
        v.append(q.inverse)
        inv_r.append(1 / r[None])
        names.append(j.name)
    a = np.array([np.inf if q is None else np.sqrt(q) for q in two_j], dtype=float)
    walls, boxes, limits, single = None, None, [], []
    if names:
        s, v, inv_r = np.concatenate(s), np.concatenate(v), np.concatenate(inv_r)
        alone = np.stack([1 / _need(inv_r, _vectors(v, m, 48)).max(1) for m in (0, 1)])
        given, a = a, np.minimum(a, alone.min(1))
        limits = _tightest(s, alone, inv_r, names, o)
        single = [_alone(j, o) for j in jaws]
        axis = np.stack([np.maximum(_ray(inv_r, 0), _ray(inv_r, np.pi)),
                         np.maximum(_ray(inv_r, 0.5 * np.pi), _ray(inv_r, 1.5 * np.pi))], axis=1)
        env = np.stack([[np.hypot(v[:, i, 2 * m], v[:, i, 2 * m + 1]) for m in range(3)]
                        for i in (0, 2)]).transpose(2, 0, 1)
        walls = (s, axis, env)
        boxes = (s, np.stack([1 / _ray(inv_r, q * np.pi) for q in (1.0, 0.0, 1.5, 0.5)], axis=1))
    if not np.all(np.isfinite(a)):
        raise ValueError("nothing limits the amplitudes: give a wall, jaws or two_j")
    t = 0.5 * np.pi * np.arange(n_curve) / (n_curve - 1)
    radius = np.empty(n_curve)
    for i, q in enumerate(t):
        a1, a2 = a[0] * np.cos(q), a[1] * np.sin(q)
        r = np.inf
        if names:
            rough = _rates(inv_r, v, a1, a2, 8)
            sel = rough > 0.8 * rough.max()
            r = 1 / _rates(inv_r[sel], v[sel], a1, a2, 48).max()
            with np.errstate(divide="ignore"):
                r = min(r, given[0] / a1 if a1 > 0 else np.inf, given[1] / a2 if a2 > 0 else np.inf)
        else:
            r = min(1 / max(np.cos(q), 1e-9), 1 / max(np.sin(q), 1e-9))
        for k in kicks:
            near = np.abs(s - k.to) < 0.02 if names else np.zeros(1, bool)
            if not near.any():
                raise ValueError(f"no wall or jaws at the nonlinear collimator, s = {k.to:g} m")
            r *= _tail(o, k, inv_r[near].max(0)[None], a1 * r, a2 * r)
        radius[i] = r
    return Aperture(a, t, radius, limits, walls, boxes, single)


def _ray(inv_r, angle):
    """1 / free distance in one direction, at all places."""
    n = inv_r.shape[1]
    t = np.mod((angle - _angles(n)[0]) / TWO_PI * n, n)
    j, f = int(t) % n, t - np.floor(t)
    return (1 - f) * inv_r[:, j] + f * inv_r[:, (j + 1) % n]


def _alone(j, o):
    """What one collimator lets pass."""
    q = o.at([j.s % o.circumference])
    x, y = q.orbit[0, [0, 2]]
    gap = np.array([np.inf if r is None else min(c - r[0], r[1] - c)
                    for r, c in ((j.x, x), (j.y, y))])
    v = q.inverse[0]
    reach = np.array([[np.hypot(v[i, 2 * m], v[i, 2 * m + 1]) for i in (0, 2)] for m in (0, 1)])
    need = (reach / gap).max(1)
    two_j = tuple(float(1 / n**2) if n > 0 else np.inf for n in need)
    return Limit(float(q.s[0]), j.name, two_j, tuple(gap.tolist()))


def _limit(s, alone, inv_r, names, k):
    gap = tuple(float(1 / max(_ray(inv_r[k:k + 1], a)[0], _ray(inv_r[k:k + 1], a + np.pi)[0]))
                for a in (0.0, 0.5 * np.pi))
    return Limit(float(s[k]), names[k], (float(alone[0][k])**2, float(alone[1][k])**2), gap)


def _tightest(s, alone, inv_r, names, o, count=12, apart=2.0):
    """The tightest places of each mode, not closer than ``apart`` [m]."""
    out = []
    for m in (1, 0):
        seen = []
        for k in np.argsort(alone[m]):
            d = np.abs(s[k] - np.array(seen)) if seen else np.array([np.inf])
            if min(d.min(), (o.circumference - d).min() if seen else np.inf) < apart:
                continue
            seen.append(s[k])
            out.append((m, _limit(s, alone, inv_r, names, k)))
            if len(seen) == count:
                break
    return out
