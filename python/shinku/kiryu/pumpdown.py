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

Molecules may also stay on the wall (``Model.adsorption``, ``gas.Adsorption``). Of those that hit a
place that is free some stick, and those with the binding energy E leave again at the rate
nu exp(-E / R T):

    dn_iE/dt = s x_i (N_E - n_iE) / N - nu exp(-E / R T_i) n_iE ,       x_i = sum_j G_ij J_j / A_i

with N places per area, N_E of them with the energy E; what a cell takes up is missing in its J_i. This
makes the load of water fall as 1/time, and the wall may be warmed for a time (``temperature``): a
bakeout. Without it, a gas load that falls must be given as a law of time. The pressure must be low
enough for free molecular flow from the start.
"""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from ..constants import K_BOLTZMANN
from .gas import mean_speed, table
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
    wall: np.ndarray = None     # temperature of every cell [K] per time, None: that of the model
    bound: dict = field(default_factory=dict)   # gas -> molecules on the wall [1/m^2], (times, cells)
    end: dict = field(default_factory=dict)     # gas -> places taken at the last time, by energy

    def state(self, time=None) -> Result:
        """Everything at one of the times [s] (the nearest; default: the last) as a ``Result``: pressures
        along lines, 3D page, balance."""
        k = -1 if time is None else int(np.argmin(np.abs(self.time - time)))
        e = self.model.exchange
        A = np.where(e.area > 0, e.area, 1.0)
        out = {}
        for g, J in self.leaving.items():
            q = sum((s[g] for s in self.sources[k].values() if g in s), np.zeros(len(A)))
            x = (e.G @ J[k]) / A
            s = Solution(e, g, self.model.temperature, x, J[k], q,
                         wall=None if self.wall is None else self.wall[k].copy())
            s.pumped = {n: float((c * e.area * x).sum())
                        for n, c in _pumps(self.model, g, self.off).items()}
            out[g] = s
        return Result(self.model, out, self.sources[k])

    def _weights(self, tag):
        e, p = self.model.exchange, self.model.patches
        if tag is not None and tag not in p.scene.tags:
            raise ValueError(f"no surface {tag!r}")
        a = e.area if tag is None else np.where(p.patch_tag == p.scene.tags[tag], e.area, 0.0)
        return a / a.sum()

    def mean(self, tag=None) -> dict:
        """Mean pressure on the wall, or on the surface with a tag, {gas: [Pa] per time, "total"}."""
        e = self.model.exchange
        A, w = np.where(e.area > 0, e.area, 1.0), self._weights(tag)
        out = {g: ((e.G @ J.T).T / A * self._scale(g)) @ w for g, J in self.leaving.items()}
        return {**out, "total": sum(out.values())}

    def on_wall(self, gas, tag=None):
        """Molecules bound to the wall per area [1/m^2] for every time, mean of the chamber or of the
        surface with a tag."""
        return self.bound[gas] @ self._weights(tag)

    def at(self, points, n_rays=4096) -> dict:
        """Pressure at points inside, {gas: [Pa] (times, points), "total"}."""
        v = view(self.model.patches, points, n_rays)
        out = {g: (v @ (J * self._scale(g)).T).T for g, J in self.leaving.items()}
        return {**out, "total": sum(out.values())}

    def _scale(self, gas):
        """Pressure [Pa] per molecule/(s m^2), for every cell (and time)."""
        t = np.full(len(self.model.patches), self.model.temperature) if self.wall is None \
            else self.wall
        return 4 * K_BOLTZMANN * t / mean_speed(gas, t)

    def write_csv(self, path):
        """Time [s], mean pressure on the wall [Pa] per gas and molecules on the wall [1/m^2]."""
        c = {"time_s": self.time} | {f"p_{g}_Pa": p for g, p in self.mean().items()}
        c |= {f"wall_{g}_m-2": self.on_wall(g) for g in self.bound}
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(c)
            w.writerows([f"{x:.6g}" for x in row] for row in zip(*c.values()))


def volume(model) -> float:
    """Volume of the chamber [m^3], from the mean distance between walls (about 1%)."""
    return float(model.exchange.flight.sum() / 4)


def pump_down(model, times, start=None, off=(), breaks=(), temperature=None, tol=3e-4) -> History:
    """Pressures of a ``Model`` at the times [s].

    start: pressure at the time 0, {gas: Pa} at the temperature of the model, evenly in the chamber; or
    a ``Result`` of the same model; default: empty. Or the ``History`` of an earlier calculation of the
    model: it is continued from its last time, on the same clock, with what is then on the wall. Gas
    loads follow the ``law`` given with them in the model, or stay constant. off: names of pumps that
    are closed (they reflect the gas), for example for a measurement of the rise. temperature: of the
    wall against the time, as from ``gas.bake``, for the whole chamber or {tag: ...} (the rest as in the
    model). breaks: times at which a law of your own jumps. tol: error allowed in one step, relative;
    the steps are chosen from it."""
    times = np.atleast_1d(np.asarray(times, dtype=float))
    begin = float(start.time[-1]) if isinstance(start, History) else 0.0
    if times.ndim != 1 or np.any(np.diff(times) <= 0) or not times[0] >= begin \
            or not np.isfinite(times[-1]):
        raise ValueError(f"times must increase, from {begin:g} s or later")
    off = (off,) if isinstance(off, str) else tuple(off)
    unknown = set(off) - {p.name for p in model.kiryu.pumps}
    if unknown:
        raise ValueError(f"no pump {', '.join(sorted(unknown))}")
    e = model.exchange
    bound = {}
    if isinstance(start, (Result, History)):
        if start.model is not model:
            raise ValueError("the start belongs to another model")
        first = {g: s.leaving for g, s in start.gases.items()} if isinstance(start, Result) else {
            g: J[-1] for g, J in start.leaving.items()}
        bound = getattr(start, "end", {})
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
    gases = list(dict.fromkeys([*first, *(g for q in model.sources.values() for g in q),
                                *(q[0] for q in model.adsorbed)]))
    if not gases:
        raise ValueError("no gas: give start, or use outgassing, leak or adsorption")
    wall, knots = _wall(model, temperature)
    breaks = sorted({float(b) for b in (*breaks, *knots) if begin < b < times[-1]})
    leaving, on, end = {}, {}, {}
    sources = [_sources(model, t) for t in times]
    for g in gases:
        x = _Gas(model, g, off, wall)
        leaving[g], on[g], net, end[g] = x.follow(
            begin, first.get(g, np.zeros(len(e.area))), bound.get(g), times, breaks, tol)
        if x.groups:
            for s, n in zip(sources, net):
                s.setdefault("from the wall", {})[g] = n
    if any(q[0] in gases for q in model.adsorbed):
        on = {g: on[g] for g in gases if any(q[0] == g for q in model.adsorbed)}
    else:
        on = {}
    fixed = temperature is None and model.kiryu.wall is None
    return History(model, times, leaving, sources, off,
                   None if fixed else np.array([wall(t) for t in times]), on, end)


def _wall(model, temperature):
    """The temperature of the cells as a function of the time, and the times at which it bends."""
    k = model.kiryu
    base = np.full(len(model.patches), k.temperature) if k.wall is None else k.wall.copy()
    if temperature is None:
        return lambda t: base, []
    if not isinstance(temperature, dict):
        temperature = {None: temperature}
    parts = [(np.ones(len(base), dtype=bool) if tag is None else k.whole(model.patches.select(tag)),
              *table(h)) for tag, h in temperature.items()]

    def wall(t):
        out = base.copy()
        for cells, x, y in parts:
            out[cells] = np.interp(t, x, y)
        return out
    return wall, [t for _, x, _ in parts for t in x]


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


class _Gas:
    """One gas in time. Two implicit stages (SDIRK2, L-stable) for U = K J, the molecules in flight
    from each cell, and for the molecules n on the wall, by cell and binding energy."""

    def __init__(self, model, gas, off, wall):
        e = self.e = model.exchange
        self.model, self.gas, self.wall, self.kiryu = model, gas, wall, model.kiryu
        self.used = e.area > 0
        self.A = np.where(self.used, e.area, 1.0)
        c = sum(_pumps(model, gas, off).values(), np.zeros(len(self.A)))
        self.c = np.minimum(c, 1.0)
        self.flight = np.where(self.used, np.maximum(e.flight, 1e-6 * e.flight.max()), 1.0)
        self.back = np.nonzero((self.c < 1 - 1e-12) & self.used)[0]
        self.G = e.G[self.back]
        self.groups = [(np.nonzero(m & self.used)[0], a, f) for g, m, a, f in model.adsorbed
                       if g == gas]
        self.known, self.near = {}, None

    def K(self, t):
        """Molecules in flight per molecule/(s m^2) leaving [m^2 s]."""
        return self.flight / mean_speed(self.gas, self.wall(t))

    def load(self, t):
        q = np.zeros(len(self.A))
        for n, s in self.model.sources.items():
            if self.gas in s:
                q += s[self.gas] * _factor(self.model.laws.get(n), self.gas, t)
        return q

    def solve(self, d, b, c, key=None):
        """J with d J - (1 - c) G J = b."""
        out = np.where(self.used, b / d, 0.0)       # the cells that keep all the gas
        i = self.back
        if len(i):
            free = 1 - c[i]
            out[i] = 0.0
            d, b = d[i] / free, b[i] / free + self.G @ out
            if key is None:
                out[i] = self.similar(d, b)
            else:
                if key not in self.known:
                    if len(self.known) > 5:
                        self.known.pop(next(iter(self.known)))
                    self.known[key] = self.kiryu._solver(i, d, 1e-10)
                out[i] = self.known[key](b)
        return out

    def similar(self, d, b):
        """The equation with a diagonal that changes little from call to call: an earlier matrix
        helps to solve it."""
        n = len(self.back)
        if n <= 2500 and self.near is not None:
            GB = self.near[1]
            y, info = cg(LinearOperator((n, n), matvec=lambda y: d * y - GB @ y), b, rtol=1e-10,
                         atol=0.0, maxiter=12, M=LinearOperator((n, n), matvec=self.near[0]))
            if not info:
                return y
        f = self.kiryu._solver(self.back, d, 1e-10)
        if n <= 2500:
            self.near = f, self.G[:, self.back]
        return f(b)

    def stage(self, t, q, U, n, h, x, key):
        """The state after the implicit step h that ends at t: J, K, molecules on the wall, x."""
        K = self.K(t)
        d, b = self.A + K / h, q + U / h
        if not self.groups:
            J = self.solve(d, b, self.c, key)
            return J, K, n, x
        T, G = self.wall(t), self.e.G
        parts = []
        for (cells, a, _), m in zip(self.groups, n):
            u = a.sticking * (1 - self.c[cells])[:, None] / a.density       # taken per hit and place
            parts.append((cells, u, a.freed(T[cells]), a.density / m.shape[1], m))
        for _ in range(40):
            keep, rest = self.c.copy(), np.zeros(len(self.A))
            for cells, u, free, N, m in parts:
                hits = u * x[cells, None]
                D = 1 + h * (hits + free)
                taken = ((hits * (N - m) - free * m) / D).sum(axis=1)
                slope = (u * (N * (1 + h * free) - m) / D**2).sum(axis=1)
                keep[cells] += slope
                rest[cells] = slope * x[cells] - taken
            keep = np.minimum(keep, 1 - 1e-9 * (self.c < 1 - 1e-12))
            J = self.solve(d, b + self.A * rest, keep)
            new = G @ J / self.A
            change = np.abs(new - x).max()
            x = new
            if change <= 1e-8 * np.abs(x).max():
                break
        else:
            raise RuntimeError("no balance between the gas and the wall was found")
        out = [(m + h * u * x[cells, None] * N) / (1 + h * (u * x[cells, None] + free))
               for cells, u, free, N, m in parts]
        return J, K, out, x

    def size(self, x):
        return np.sqrt(self.e.area @ x**2 / self.e.area.sum())

    def follow(self, now, J, n, times, breaks, tol):
        """Rows for the times: J, molecules on the wall, molecules/s from it; and what is on the
        wall at the end, by energy. Step sizes are powers of 2 times the first, so that few
        matrices are needed."""
        e = self.e
        if n is None or not n:
            n = [np.full((len(cells), len(a.energies())), f * a.density / len(a.energies()))
                 for cells, a, f in self.groups]
        out, on, net = (np.zeros((len(times), len(self.A))) for _ in range(3))
        k, K = 0, self.K(now)
        U, slope, x = K * J, None, e.G @ J / self.A
        full = sum(m.sum() * 1.0 for m in n) if n else 0.0
        rate = [0 * m for m in n]

        def note(k, J, n, rate):
            out[k] = J
            for (cells, _, _), m, r in zip(self.groups, n, rate):
                on[k, cells] = m.sum(axis=1)
                net[k, cells] = -r.sum(axis=1) * self.A[cells]

        while k < len(times) and times[k] == now:
            note(k, J, n, rate)
            k += 1
        first = 0.05 * K[self.used].sum() / self.A[self.used].sum()     # of a flight
        steady = not self.groups and np.array_equal(self.wall(now), self.wall(0.5 * times[-1])) \
            and not any(np.any(self.wall(b) != self.wall(now)) for b in breaks)
        two = 0
        # with gas on the wall the times are met exactly, without it they are interpolated
        ends = sorted({*breaks, *times[k:]}) if self.groups else [*breaks, times[-1]]
        while k < len(times):
            h = first * 2.0**two
            left = next(b for b in ends if b > now) - now
            cut = h >= left * (1 - 1e-12)
            h, after = (left, now + left) if cut else (h, now + h)
            if cut:
                after = next(b for b in ends if b > now)
            s = GAMMA * h
            # just before a jump the law still has its old value
            q1, q2 = self.load(now + s), self.load(np.nextafter(after, 0) if cut else after)
            key = s if steady else None
            J1, K1, n1, x1 = self.stage(now + s, q1, U, n, s, x, key)
            r = (1 - GAMMA) / GAMMA
            J2, K2, n2, x2 = self.stage(after, q2, U + r * (K1 * J1 - U),
                                        [m + r * (m1 - m) for m, m1 in zip(n, n1)], s, x1, key)
            level = self.size(J2)
            # the solution of first order differs by the square of the error per step
            wrong = self.size((K2 * J2 - U - (K1 * J1 - U) / GAMMA) / K2) / level if level > 0 else 0.0
            if full > 0:
                gap = sum(np.abs(m2 - m - (m1 - m) / GAMMA).sum() for m, m1, m2 in zip(n, n1, n2))
                wrong = max(wrong, gap / full)
            wrong = wrong ** 1.5 / tol
            if wrong > 8 and h > first * 2.0**-20:
                two = (int(np.floor(np.log2(h / first))) if cut else two) - (2 if wrong > 100 else 1)
                continue
            U2 = K2 * J2
            k1, k2 = (K1 * J1 - U) / s, (U2 - U - r * (K1 * J1 - U)) / s
            rate = [(m2 - m - r * (m1 - m)) / s for m, m1, m2 in zip(n, n1, n2)]
            while k < len(times) and times[k] <= after:
                if times[k] == after:
                    note(k, J2, n2, rate)
                else:
                    f = _between(U, slope if slope is not None else k1, U2, k2, h, (times[k] - now) / h)
                    out[k] = f / self.K(times[k])
                k += 1
            jump = cut and after in breaks
            now, U, n, x, slope = after, U2, n2, x2, None if jump else k2
            if wrong < 1 and h >= 0.5 * first * 2.0**two:
                two += 1
        return out, on, net, n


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
