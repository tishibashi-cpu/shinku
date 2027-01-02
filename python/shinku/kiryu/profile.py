"""Pressure along any line or curve in the vacuum, and along the beam.

    c = curve([(0, 0, 0), (0, 0, 1), (0.5, 0, 2)], step=0.01, smooth=True)
    q = pressure_on(patches, {"H2": solution, "CO": ...}, c)        # a Profile
    q = result.on_curve(c)                                          # from a ``Model``
    b = beam_pressure(table, patches, solutions, s)                 # on the closed orbit
    b.density["CO"], b.average(), b.average(weight=beta_y), b.write_csv("orbit.csv")

The densities on the orbit are what the loss rate from scattering on the gas needs: per
particle c * sum over gases of the average of n(s) sigma(s) around the ring.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np

from ..constants import K_BOLTZMANN
from .axis import on_orbit, orbit_offset
from .solve import view


@dataclass(frozen=True)
class Curve:
    """Points (n, 3) [m] and the distance s [m] along the curve they lie on."""

    points: np.ndarray
    s: np.ndarray


def curve(points, step=None, n=None, smooth=False) -> Curve:
    """Places at equal distances along a curve through the given points, both ends
    included. points: (k, 3), or a function of a number from 0 to 1 that returns a
    point. step: largest distance [m], or n: number of points. smooth: a cubic spline
    through the points (closed if the last is the first) instead of straight pieces."""
    if (step is None) == (n is None):
        raise ValueError("give either step or n")
    if callable(points):
        p = np.array([points(t) for t in np.linspace(0, 1, 2001)], dtype=float)
    else:
        p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("a curve needs at least two points (x, y, z)")
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0]]
    if len(p) < 2:
        raise ValueError("the points of the curve are all the same")
    if smooth and len(p) > 2 and not callable(points):
        from scipy.interpolate import CubicSpline
        t = distance(p)
        closed = np.allclose(p[0], p[-1])
        if closed:
            p[-1] = p[0]
        f = CubicSpline(t, p, bc_type="periodic" if closed else "not-a-knot")
        p = f(np.unique(np.r_[t, np.linspace(0, t[-1], 200 * len(p))]))
    s = distance(p)
    if n is None:
        n = int(np.ceil(s[-1] / step - 1e-9)) + 1
    if n < 2:
        raise ValueError("at least two points")
    at = np.linspace(0, s[-1], n)
    return Curve(np.column_stack([np.interp(at, s, p[:, k]) for k in range(3)]), at)


def _places(points, s=None):
    if isinstance(points, Curve):
        return points.points, points.s if s is None else np.asarray(s, dtype=float)
    p = np.atleast_2d(np.asarray(points, dtype=float))
    return p, distance(p) if s is None else np.asarray(s, dtype=float)


def distance(points):
    """Distance along a chain of points from the first one [m]."""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


@dataclass
class Profile:
    """Partial pressures at places along a curve or a beam."""

    s: np.ndarray                   # distance, or position in the lattice [m]
    pressure: dict                  # gas -> [Pa]
    temperature: float = 293.15
    points: np.ndarray = None       # (n, 3) in the frame of the scene [m]
    orbit: np.ndarray = None        # (n, 2) x, y of the beam [m]
    extra: dict = field(default_factory=dict)   # further columns for the file
    counted: dict = None            # gas -> density [1/m^3] where the walls differ in temperature

    @property
    def total(self):
        """Sum of the partial pressures [Pa]."""
        return sum(self.pressure.values())

    @property
    def density(self) -> dict:
        """gas -> molecules per volume [1/m^3]."""
        if self.counted is not None:
            return self.counted
        return {g: p / (K_BOLTZMANN * self.temperature) for g, p in self.pressure.items()}

    def equivalent(self, factors) -> np.ndarray:
        """Sum of the partial pressures times a factor per gas [Pa]: the sensitivities of a
        gauge give its reading, cross sections relative to N2 the pressure of N2 that
        scatters the beam as much."""
        missing = [g for g in self.pressure if g not in factors]
        if missing:
            raise ValueError(f"no factor for {', '.join(missing)}")
        return sum(factors[g] * p for g, p in self.pressure.items())

    def average(self, weight=None, period=None) -> dict:
        """Average over the length, {gas: [Pa], "total"}. weight: function values at the
        places, e.g. the beta function for losses by elastic scattering. period: length
        of a ring that the places cover once; the piece from the last back to the first
        is then included."""
        s, w = self.s, np.ones(len(self.s)) if weight is None else np.asarray(weight, dtype=float)
        if np.any(np.diff(s) <= 0):
            raise ValueError("the places must increase")
        if w.shape != s.shape:
            raise ValueError("one weight per place")
        q = {**self.pressure, "total": self.total}
        if period is not None:
            if period <= s[-1] - s[0]:
                raise ValueError("the places cover more than one period")
            s, w = np.r_[s, s[0] + period], np.r_[w, w[0]]
            q = {g: np.r_[p, p[0]] for g, p in q.items()}

        def over(y):
            return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(s)))
        return {g: over(p * w) / over(w) for g, p in q.items()}

    def write_csv(self, path):
        """s, the place, partial and total pressure [Pa], density [1/m^3]."""
        c = {"s_m": self.s}
        if self.orbit is not None:
            c |= {"x_m": self.orbit[:, 0], "y_m": self.orbit[:, 1]}
        if self.points is not None:
            c |= {f"{k}_m": self.points[:, i]
                  for i, k in enumerate("XYZ" if self.orbit is not None else "xyz")}
        c |= {f"p_{g}_Pa": p for g, p in self.pressure.items()} | {"p_total_Pa": self.total}
        c |= {f"n_{g}_m-3": n for g, n in self.density.items()} | self.extra
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(c)
            w.writerows([f"{x:.8g}" for x in row] for row in zip(*c.values()))

    def as_dict(self) -> dict:
        """{"s", gas ..., "total"}, for ``plots.plot_pressure``."""
        return {"s": self.s, **self.pressure, "total": self.total}


def pressure_on(patches, solutions, points, s=None, n_rays=4096) -> Profile:
    """Pressure along a ``curve``, or at any points (n, 3) in order; s: their positions,
    default: the distance from one to the next. solutions: {gas: Solution}, all on these
    patches."""
    points, s = _places(points, s)
    v = view(patches, points, n_rays)
    t = {q.temperature for q in solutions.values()}
    if len(t) != 1:
        raise ValueError("the solutions must have one temperature")
    r = Profile(s, {g: q.pressure_at(v) for g, q in solutions.items()}, t.pop(), points)
    if any(q.wall is not None for q in solutions.values()):
        r.counted = {g: q.density_at(v) for g, q in solutions.items()}
    return r


def beam_pressure(table, patches, solutions, s, orbit=True, n_rays=4096) -> Profile:
    """Pressure on the closed orbit of the element table (or the reference orbit) at the
    positions s [m]; s may be negative in a ring."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    r = pressure_on(patches, solutions, on_orbit(table, s, orbit), s, n_rays)
    r.orbit = orbit_offset(table, s, orbit)
    return r
