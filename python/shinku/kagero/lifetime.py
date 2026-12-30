"""Lifetime of the beam from scattering on the residual gas and from the Touschek effect.

    r = run(read_input("ring.toml"), folder)
    r.lifetime, r.by("section"), r.sample(), r.scan(entry)

The loss rate is 1 / tau = (1 / C) sum over gases and processes of the integral of
c n(s) sigma(s) ds, with n = P / kT.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..inputfile import InputError
from ..result import Result
from . import scatter, touschek
from .aperture import Aperture, Jaws, Kick, aperture
from .optics import Optics, ring_optics
from .pressure import Entry, combine, entry, inside

LOG_F = np.log(np.array([0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 5.0, 10.0]))


@dataclass
class Ring:
    """What does not depend on the pressure."""

    optics: Optics
    aperture: Aperture
    acceptance: np.ndarray              # largest energy loss that survives, at each place
    theta: np.ndarray = None            # (places, directions): smallest angle that is lost
    phi: np.ndarray = None
    touschek: touschek.Touschek = None  # at the current of the input
    dynamic: touschek.Dynamic = None

    def __post_init__(self):
        if self.theta is None:
            self.phi, self.theta = scatter.angles(self.optics, self.aperture)
        self._sigma = {}

    def sigma(self, gas):
        """(3, places): cross sections [m^2] for ``scatter.PROCESSES``."""
        if gas not in self._sigma:
            n, e = scatter.coulomb(self.theta, gas, self.optics.gamma)
            self._sigma[gas] = np.stack([n, e, scatter.bremsstrahlung(self.acceptance, gas)])
        return self._sigma[gas]


@dataclass(repr=False)
class Lifetime(Result):
    """The lifetime with its parts. ``lifetime``: from the gas alone, ``total``: all together [s]."""

    ring: Ring
    entries: list
    temperature: float = 293.15
    other: float = None                 # lifetime from everything else [s]
    sections: list = field(default_factory=list)    # (name, mask); default: the entries
    aperture_range: tuple = None        # 95 % ranges of factors on 2 J and on the acceptance
    momentum_range: tuple = None
    samples: int = 4000
    seed: int = 1
    title: str = "Kagero"
    measured: float = None              # measured lifetime [s], to compare
    thicker: list = field(default_factory=list)     # (vertical emittance [m], ``Touschek``)

    def report(self) -> str:
        """Lifetimes, losses by process, place and gas, apertures and notes, as text."""
        from .cli import report
        return report(self)

    def write(self, out, figures=True):
        """Report, tables and figures into the folder ``out`` (docs/kagero.md)."""
        from .cli import write
        write(self, out, figures)

    def _drawings(self) -> dict:
        from .plots import drawings
        return drawings(self)

    def __post_init__(self):
        o = self.ring.optics
        self.weight = o.weights() / o.circumference
        if not self.sections:
            self.sections = [(e.name, e.mask) for e in self.entries]
        self.gases = list(dict.fromkeys(g for e in self.entries for g in e.gases))
        # losses per particle and second at each place: (entries, gases, processes, places)
        self.local = np.zeros((len(self.entries), len(self.gases), 3, len(o.s)))
        for i, e in enumerate(self.entries):
            for g, p in e.gases.items():
                self.local[i, self.gases.index(g)] = scatter.rate(self.ring.sigma(g), p,
                                                                  self.temperature)
        self.parts = self.local @ self.weight           # (entries, gases, processes)
        if not np.isfinite(self.rate) or self.rate <= 0:
            raise InputError("the gas loss rate must be finite and positive")

    @property
    def rate(self) -> float:
        """Losses per particle and second from the gas."""
        return float(self.parts.sum())

    @property
    def lifetime(self) -> float:
        """From the gas alone [s]."""
        return 1 / self.rate

    @property
    def total(self) -> float:
        """With the Touschek effect and the other lifetime, if given [s]."""
        t = self.ring.touschek
        return 1 / (self.rate + (t.rate if t else 0.0) + (1 / self.other if self.other else 0.0))

    def by(self, what, gas=None) -> dict:
        """Loss rates [1/s] by "section", "entry", "gas" or "process"; gas: of this gas only."""
        parts, local = self.parts, self.local
        if gas is not None:
            if gas not in self.gases:
                raise ValueError(f"no gas {gas!r}; there are: {', '.join(self.gases)}")
            k = [self.gases.index(gas)]
            parts, local = parts[:, k], local[:, k]
        if what == "section":
            y = local.sum((0, 1, 2)) * self.weight
            return {name: float(y[m].sum()) for name, m in self._masks().items()}
        axis = {"entry": (1, 2), "gas": (0, 2), "process": (0, 1)}[what]
        names = {"entry": [e.name for e in self.entries], "gas": [gas] if gas else self.gases,
                 "process": scatter.PROCESSES}[what]
        return dict(zip(names, parts.sum(axis).tolist()))

    def regions(self) -> list:
        """What each section does, in a dict: name, length [m], share of the losses from the gas,
        density (share of the losses / share of the length), mean beta_x and beta_y [m], mean
        pressure [Pa], and the 95 % range of the share when the input has ranges."""
        o, w = self.ring.optics, self.weight
        y = self.local.sum((0, 1, 2)) * w
        p = sum(e.total() for e in self.entries)
        c = [y * m for m in self._masks().values()]
        q = self._shares()
        out = []
        for i, (name, m) in enumerate(self._masks().items()):
            n = max(w[m].sum(), 1e-300)
            out.append(dict(name=name, length=float(n * o.circumference), share=c[i].sum() / self.rate,
                            density=c[i].sum() / self.rate / n,
                            beta=tuple((w[m] @ o.beta[m] / n).tolist()),
                            pressure=float(w[m] @ p[m] / n),
                            range=None if q is None else tuple(np.percentile(q[i], [2.5, 97.5]))))
        return out

    def _masks(self) -> dict:
        """Each place belongs to the first section that covers it."""
        out, left = {}, np.ones(len(self.weight), bool)
        for name, m in self.sections:
            out[name] = m & left
            left = left & ~m
        if left.any():
            out["rest"] = left
        return out

    def _shares(self):
        """(sections, samples): shares of the losses for inputs drawn from their ranges."""
        x = self._draw()
        if not x:
            return None
        f = {k[1]: v for k, v in x.items() if k[0] == "entry"}
        ap = x.get(("aperture", "aperture (2 J)"), 1.0)
        mo = np.log(x.get(("momentum", "momentum acceptance"), 1.0))
        y, masks = 0.0, self._masks().values()
        for i, e in enumerate(self.entries):
            c = np.array([self._split(i, m) for m in masks])
            b = self._brems(i)
            b = b(mo) / b(0.0) if b(0.0) > 0 else 1.0
            y = y + f.get(e.name, 1.0) * (c[:, :1] / ap + c[:, 1:] * b)
        return y / y.sum(0)

    def _split(self, i, m):
        """Losses in the places m from entry i: (Coulomb scattering, bremsstrahlung)."""
        c = self.local[i][:, :, m].sum(0) @ self.weight[m]
        return c[:2].sum(), c[2]

    def map(self, width) -> np.ndarray:
        """Losses along the ring in pieces of about ``width`` [m]: rows of (from, to, share)."""
        o = self.ring.optics
        n = max(int(round(o.circumference / width)), 1)
        y = np.bincount(np.minimum((o.s / o.circumference * n).astype(int), n - 1),
                        self.local.sum((0, 1, 2)) * self.weight, n) / self.rate
        z = np.arange(n + 1) * o.circumference / n
        return np.stack([z[:-1], z[1:], y], axis=1)

    def needed(self, lifetime) -> dict:
        """{entry: factor on its pressure alone that gives this total lifetime [s]}, and the factor
        on all pressures as "all"; None where even no gas there leaves a shorter lifetime."""
        rest = 1 / self.total - self.rate
        part = {"all": self.rate, **self.by("entry")}
        out = {}
        for k, v in part.items():
            f = (1 / lifetime - rest - (self.rate - v)) / v if v > 0 else -1.0
            out[k] = float(f) if f >= 0 else None
        return out

    def rate_with(self, factors, f_aperture=1.0, f_momentum=1.0):
        """Loss rate for other pressures: factors {entry: f}, and factors on twice the action and
        on the momentum acceptance. Arrays are allowed."""
        y = 0.0
        for i, e in enumerate(self.entries):
            c = self.parts[i, :, :2].sum()
            y = y + factors.get(e.name, 1.0) * (c / f_aperture
                                                + self._brems(i)(np.log(f_momentum)))
        return y

    def _brems(self, i):
        if not hasattr(self, "_table"):
            self._table = []
            for e in self.entries:
                y = np.zeros(len(LOG_F))
                for g, p in e.gases.items():
                    m = p > 0
                    for k, f in enumerate(LOG_F):
                        s = scatter.bremsstrahlung(self.ring.acceptance[m] * np.exp(f), g)
                        y[k] += scatter.rate(s, p[m], self.temperature) @ self.weight[m]
                self._table.append(y)
        return lambda x: np.interp(x, LOG_F, self._table[i])

    def _inputs(self):
        q = {("entry", e.name): e.range for e in self.entries if e.range}
        if self.aperture_range:
            q["aperture", "aperture (2 J)"] = self.aperture_range
        if self.momentum_range:
            q["momentum", "momentum acceptance"] = self.momentum_range
        return q

    def _rates(self, x):
        n = len(next(iter(x.values()))) if x else 1
        one = np.ones(n)
        return self.rate_with({k[1]: v for k, v in x.items() if k[0] == "entry"},
                              x.get(("aperture", "aperture (2 J)"), one),
                              x.get(("momentum", "momentum acceptance"), one))

    def _draw(self) -> dict:
        rng = np.random.default_rng(self.seed)
        return {k: spread(r, rng.standard_normal(self.samples))
                for k, r in self._inputs().items()}

    def sample(self) -> np.ndarray:
        """Lifetimes [s] for inputs drawn from their ranges, all independent of each other."""
        return 1 / self._rates(self._draw())

    def influence(self) -> list:
        """(input, lifetime at the low end of its range, at the high end), the strongest first."""
        out = []
        for k, r in self._inputs().items():
            t = 1 / self._rates({k: np.array(r, dtype=float)})
            out.append((k[1], float(t[0]), float(t[1])))
        return sorted(out, key=lambda q: -abs(np.log(q[1] / q[2])))

    def scan(self, e: Entry) -> list:
        """(pressure [Pa], lifetime [s], share of the losses) for the values to try."""
        i = self.entries.index(e)
        out = []
        for v in e.scan:
            y = self.rate_with({e.name: v / e.value})
            out.append((v, 1 / y, float(self.parts[i].sum() * v / e.value / y)))
        return out


def spread(r, z):
    """Factors whose median is 1 and whose 95 % range is r, for normal numbers z."""
    return np.exp(z / 1.959964 * np.where(z < 0, -np.log(r[0]), np.log(r[1])))


def ring(d, folder=".", say=None) -> Ring:
    """Optics and aperture for the input d."""
    from ..kosen.wall3d import Wall3D
    say = say or (lambda text: None)
    folder = Path(folder)
    q, a = d["lattice"], d["aperture"]

    def path(name):
        p = folder / name
        if not p.exists():
            raise InputError(f"cannot find {p}")
        return p

    wall = Wall3D.read(path(a["wall"])) if "wall" in a else None
    jaws = [Jaws(r["name"], r["s"], r.get("x"), r.get("y"), r["replace"]) for r in d["collimator"]]
    at = {j.name: j.s for j in jaws}
    kicks = [Kick(float(r["s"]), float(at.get(r["collimator"], r["collimator"])), r["k2"], r["sk2"])
             for r in d["nonlinear"]]
    extra = [j.s for j in jaws] + [z for k in kicks for z in (k.s, k.to)]
    if wall is not None:
        extra += [s.s for s in wall.sections]
    say("closed orbit and normal modes (SAD)")
    text = path(q["file"]).read_text(encoding="utf-8", errors="replace")
    setup = path(q["setup"]).read_text(encoding="utf-8") if "setup" in q else ""
    if "seed" in q:
        setup = f"SeedRandom[{int(q['seed'])}];\n{setup}"
    o = ring_optics(text, q.get("line"), q["radiation"], q["step"], extra,
                    [(k.s, k.to) for k in kicks], errors=setup)
    say(f"aperture at {len(o.s)} places")
    ap = aperture(o, wall, jaws, kicks, (a.get("two_jx"), a.get("two_jy")))
    limit = np.minimum(ap.momentum(o), o.ring.get("bucket_height", np.inf))
    limit = np.minimum(limit, a.get("momentum", np.inf))
    if not np.all(np.isfinite(limit)):
        raise InputError("[aperture]: nothing limits the energy; give momentum")
    t = dyn = None
    if "touschek" in d:
        q, tr = d["touschek"], d.get("tracking")
        b = _beam(o, q)
        n = touschek.bunch(d["beam"]["current"], q["bunches"], o.circumference)
        if tr:
            track = touschek.Tracking(text, d["lattice"].get("line"), o, ap, tr["turns"],
                                      d["lattice"]["radiation"], setup)
            t, dyn = touschek.tracked(track, o, ap, b, n, tr["places"], tr.get("highest"), limit,
                                      tr["directions"], say)
        else:
            t = touschek.from_linear(o, b, limit, n)
        t.particles = n
    return Ring(o, ap, limit, touschek=t, dynamic=dyn)


def _beam(o, q):
    return touschek.beam(o, q.get("emittance_x"), q.get("emittance_y"), q.get("bunch_length"),
                         q.get("energy_spread"))


def run(d, folder=".", say=None, prepared: Ring = None, fresh=False) -> Lifetime:
    """The lifetime for the input d (``inputfile.complete``). prepared: the result of ``ring``,
    to try other pressures without calculating optics and aperture again; the Touschek part
    follows [beam] and [touschek], with the momentum acceptance as it was. fresh: prepared was
    made for this very input."""
    q = prepared or ring(d, folder, say)
    if q.touschek and prepared and not fresh:
        n = touschek.bunch(d["beam"]["current"], d["touschek"]["bunches"], q.optics.circumference)
        q = replace(q, touschek=q.touschek.changed(q.optics, _beam(q.optics, d["touschek"]), n,
                                                   q.acceptance))
    s, c = q.optics.s, q.optics.circumference
    entries = combine([entry(r, s, c, folder, d["beam"].get("current")) for r in d["pressure"]])
    t, thicker = q.touschek, []
    if t:
        thicker = [(e, t.changed(q.optics, _beam(q.optics, {**d["touschek"], "emittance_y": e}),
                                 t.particles, q.acceptance)) for e in d["touschek"].get("scan", [])]
    return Lifetime(q, entries, d["output"]["temperature"], d["beam"].get("other_lifetime"),
                    [(r["name"], inside(s, r["s"], c)) for r in d["section"]],
                    d["aperture"].get("range"), d["aperture"].get("momentum_range"),
                    int(d["output"]["samples"]), int(d["output"]["seed"]), d["title"],
                    d["beam"].get("measured_lifetime"), thicker)
