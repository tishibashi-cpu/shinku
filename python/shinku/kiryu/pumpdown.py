"""Pressure against time in a chamber: pumping down, gas loads that fall, the rise with closed pumps.

    m = Model(ch, size=0.02).pump("turbo", "pump", speed={"N2": 0.3, "H2O": 0.3})
    m.outgassing({"main": {"H2O": 5e-6}}, law=PowerLaw(1.0))        # 5e-6 one hour after the start
    h = pump_down(m, np.geomspace(0.01, 1e6, 80), start={"N2": 0.01})
    h.mean()["H2O"], h.at((0, 0, 0.5))["total"], h.state(3600.0).report()

The balance of ``solve`` with the gas in flight. A patch j sends A_j J_j molecules per second into the
chamber, which fly for the mean time l_j / v (l: mean distance to the next wall from the rays, v: mean
speed), so that A_j J_j l_j / v molecules in the volume come from it. With c the part that a pump keeps
and q the gas from the wall [1/s],

    (A l / v)_i dJ_i/dt = q_i(t) + (1 - c_i) sum_j G_ij J_j - A_i J_i .

Summed over the wall this is exactly: change of the gas in the volume = gas load - pumped gas. The sum of
A l is four times the volume. The equation holds for changes that are slow against a flight across the
chamber (milliseconds). Diffusion of gas along narrow tubes and the time that a volume needs to empty
through them are in it.

Molecules do not stay on the wall: a gas load that falls because water sticks and is freed again must be
given as a law of time. The pressure must be low enough for free molecular flow from the start.
"""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass

import numpy as np

from ..constants import K_BOLTZMANN
from .gas import mean_speed
from .model import Model, Result
from .solve import Solution, view

GAMMA = 1 - 2**-0.5
FREE_PATH = 6.6e-3          # pressure times mean free path, N2 at room temperature [Pa m]


@dataclass
class History:
    """Result of ``pump_down``. Arrays have one row per time."""

    model: Model
    time: np.ndarray        # [s]
    leaving: dict           # gas -> molecules leaving each cell, gas load included [1/(s m^2)]
    sources: list           # per time: {name: {gas: molecules/s per cell}}
    off: tuple = ()         # pumps that are closed

    def state(self, time=None) -> Result:
        """Everything at one of the times [s] (the nearest; default: the last) as a ``Result``: pressures
        along lines, 3D page, balance."""
        k = -1 if time is None else int(np.argmin(np.abs(self.time - time)))
        e = self.model.exchange
        A = np.where(e.area > 0, e.area, 1.0)
        wall, out = self.model.kiryu.wall, {}
        for g, J in self.leaving.items():
            q = sum((s[g] for s in self.sources[k].values() if g in s), np.zeros(len(A)))
            x = (e.G @ J[k]) / A
            s = Solution(e, g, self.model.temperature, x, J[k], q,
                         wall=None if wall is None else wall.copy())
            s.pumped = {n: float((c * e.area * x).sum())
                        for n, c in _pumps(self.model, g, self.off).items()}
            out[g] = s
        return Result(self.model, out, self.sources[k])

    def mean(self, tag=None) -> dict:
        """Mean pressure on the wall, or on the surface with a tag, {gas: [Pa] per time, "total"}."""
        e, p = self.model.exchange, self.model.patches
        a = e.area if tag is None else np.where(p.patch_tag == p.scene.tags[tag], e.area, 0.0)
        if not a.sum() > 0:
            raise ValueError(f"no surface {tag!r}")
        A = np.where(e.area > 0, e.area, 1.0)
        out = {g: (e.G @ J.T).T / A @ (a * self._scale(g)) / a.sum() for g, J in self.leaving.items()}
        return {**out, "total": sum(out.values())}

    def at(self, points, n_rays=4096) -> dict:
        """Pressure at points inside, {gas: [Pa] (times, points), "total"}."""
        v = view(self.model.patches, points, n_rays)
        out = {g: (v @ (J * self._scale(g)).T).T for g, J in self.leaving.items()}
        return {**out, "total": sum(out.values())}

    def _scale(self, gas):
        """Pressure [Pa] per molecule/(s m^2), for every cell."""
        t = self.model.kiryu.wall
        t = np.full(len(self.model.patches), self.model.temperature) if t is None else t
        return 4 * K_BOLTZMANN * t / mean_speed(gas, t)

    def write_csv(self, path):
        """Time [s] and mean pressure on the wall [Pa] per gas."""
        p = self.mean()
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_s", *(f"p_{g}_Pa" for g in p)])
            w.writerows([f"{x:.6g}" for x in row] for row in zip(self.time, *p.values()))


def volume(model) -> float:
    """Volume of the chamber [m^3], from the mean distance between walls (about 1%)."""
    return float(model.exchange.flight.sum() / 4)


def pump_down(model, times, start=None, off=(), breaks=(), tol=3e-4) -> History:
    """Pressures of a ``Model`` at the times [s], counted from 0.

    start: pressure at the time 0, {gas: Pa} at the temperature of the model, evenly in the chamber; or
    a ``Result`` or ``History`` of the same model, whose last state is taken; default: empty. Gas loads
    follow the ``law`` given with them in the model, or stay constant. off: names of pumps that are
    closed (they reflect the gas), for example for a measurement of the rise. breaks: times at which a
    law of your own jumps. tol: relative error allowed in one step; the steps are chosen from it."""
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if times.ndim != 1 or np.any(np.diff(times) <= 0) or not times[0] >= 0 or not np.isfinite(times[-1]):
        raise ValueError("times must increase, from 0 or later")
    off = (off,) if isinstance(off, str) else tuple(off)
    unknown = set(off) - {p.name for p in model.kiryu.pumps}
    if unknown:
        raise ValueError(f"no pump {', '.join(sorted(unknown))}")
    e = model.exchange
    if isinstance(start, (Result, History)):
        if start.model is not model:
            raise ValueError("the start belongs to another model")
        first = {g: s.leaving for g, s in start.gases.items()} if isinstance(start, Result) else {
            g: J[-1] for g, J in start.leaving.items()}
    else:
        first, t = {}, model.temperature
        for g, p in (start or {}).items():
            if not (np.isfinite(p) and p >= 0):
                raise ValueError(f"start, {g}: a pressure in Pa, 0 or more")
            first[g] = np.where(e.area > 0, p * mean_speed(g, t) / (4 * K_BOLTZMANN * t), 0.0)
        p, across = sum((start or {}).values()), e.flight.sum() / e.area.sum()
        if p * across > FREE_PATH:
            warnings.warn(f"at {p:.2g} Pa the molecules meet each other after about "
                          f"{FREE_PATH / p:.2g} m, less than the {across:.2g} m between the walls: no "
                          "free molecular flow at the start", stacklevel=2)
    gases = list(dict.fromkeys([*first, *(g for q in model.sources.values() for g in q)]))
    if not gases:
        raise ValueError("no gas: give start, or use outgassing or leak")
    zero = np.zeros(len(e.area))
    breaks = [b for b in sorted(set(map(float, breaks))) if 0 < b < times[-1]]
    leaving = {g: _follow(model, g, first.get(g, zero), times, off, breaks, tol) for g in gases}
    return History(model, times, leaving, [_sources(model, t) for t in times], off)


def _sources(model, t):
    """The gas loads at a time, {name: {gas: molecules/s per cell}}."""
    return {n: {g: r * _factor(model.laws.get(n), g, t) for g, r in q.items()}
            for n, q in model.sources.items()}


def _factor(law, gas, t):
    if isinstance(law, dict):
        law = law.get(gas)
    f = 1.0 if law is None else float(law(t))
    if not (np.isfinite(f) and f >= 0):
        raise ValueError(f"the law of a gas load gives {f} at {t:g} s")
    return f


def _pumps(model, gas, off):
    """Part of the arriving gas kept per patch, for every pump."""
    return {n: c * (n not in off) for n, c in model.kiryu.capture(gas)[1].items()}


def _follow(model, gas, J, times, off, breaks, tol):
    """What leaves the cells at the times. Two implicit stages with the same matrix (SDIRK2, L-stable);
    step sizes are powers of 2 times the first, so that few matrices are needed."""
    e, kiryu = model.exchange, model.kiryu
    A, used = np.where(e.area > 0, e.area, 1.0), e.area > 0
    c = np.minimum(sum(_pumps(model, gas, off).values(), np.zeros(len(A))), 1.0)
    t = np.full(len(A), kiryu.temperature) if kiryu.wall is None else kiryu.wall
    K = np.where(used, np.maximum(e.flight, 1e-6 * e.flight.max()), 1.0) / mean_speed(gas, t)
    back = np.nonzero((c < 1 - 1e-12) & used)[0]
    G = e.G[back]
    known = {}

    def load(at):
        q = np.zeros(len(A))
        for n, s in model.sources.items():
            if gas in s:
                q += s[gas] * _factor(model.laws.get(n), gas, at)
        return q

    def stage(q, base, h):
        """J with A J + K (J - base) / h = q + (1 - c) G J."""
        d, b = A + K / h, q + K * base / h
        out = np.where(used, b / d, 0.0)            # the cells that keep all the gas
        if len(back):
            if h not in known:
                if len(known) > 5:
                    known.pop(next(iter(known)))
                known[h] = kiryu._solver(back, d[back] / (1 - c[back]), 1e-10)
            out[back] = 0.0
            out[back] = known[h](b[back] / (1 - c[back]) + G @ out)
        return out

    def size(x):
        return np.sqrt(e.area @ x**2 / e.area.sum())

    out = np.zeros((len(times), len(A)))
    now, k = 0.0, 0
    while k < len(times) and times[k] == 0:
        out[k], k = J, k + 1
    base_step = 0.05 * K[used].sum() / A[used].sum()         # of a flight across the chamber
    two, ends = 0, [*breaks, times[-1]]
    slope = None
    while k < len(times):
        h = base_step * 2.0**two
        left = next(b for b in ends if b > now) - now
        cut = h >= left * (1 - 1e-12) and left < ends[-1] - now
        if cut:
            h = left                                         # a break: end exactly there
        # just before a jump the law still has its old value
        q1, q2 = load(now + GAMMA * h), load(np.nextafter(now + h, 0) if cut else now + h)
        J1 = stage(q1, J, GAMMA * h)
        k1 = (J1 - J) / (GAMMA * h)
        base = J + (1 - GAMMA) * h * k1
        J2 = stage(q2, base, GAMMA * h)
        level = size(J2)
        # the solution of first order differs by the square of the error per step
        wrong = np.sqrt(size(J2 - J - h * k1) / level) ** 3 / tol if level > 0 else 0.0
        if wrong > 8 and h > base_step * 2.0**-20:
            two = (int(np.floor(np.log2(h / base_step))) if cut else two) - (2 if wrong > 100 else 1)
            continue
        k2 = (J2 - base) / (GAMMA * h)
        while k < len(times) and times[k] <= now + h * (1 + 1e-12):
            out[k] = _between(J, slope if slope is not None else k1, J2, k2, h, (times[k] - now) / h)
            k += 1
        now, J, slope = now + h, J2, None if cut else k2
        if not cut and wrong < 1:
            two += 1
    return out


def _between(a, da, b, db, h, u):
    """Cubic through values and slopes, of the logarithm where it exists: exact for a decay."""
    ok = (a > 0) & (b > 0)
    la, lb = np.log(np.where(ok, a, 1.0)), np.log(np.where(ok, b, 1.0))
    sa, sb = h * da / np.where(ok, a, 1.0), h * db / np.where(ok, b, 1.0)
    # slopes that would make the curve turn back come from very fast changes
    line = lb - la
    sa, sb = (np.where(s * line > 0, np.sign(line) * np.minimum(np.abs(s), 3 * np.abs(line)), 0.0)
              for s in (sa, sb))
    y = la + u * (sa + u * (3 * line - 2 * sa - sb + u * (sa + sb - 2 * line)))
    return np.where(ok, np.exp(y), a + u * (b - a))
