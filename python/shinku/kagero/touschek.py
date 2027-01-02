"""Touschek lifetime: collisions of two particles of a bunch (Moller scattering between them) that
turn transverse into longitudinal momentum.

``beam``        sizes and momenta of the beam from the normal modes, with dispersion and coupling
``loss_rate``   losses for a momentum acceptance (A. Piwinski, DESY 98-179)
``tracked``     with the local momentum acceptance from tracking in SAD: a particle that is on the
                closed orbit at a place gets a momentum change there and is tracked for many
                turns, with the wall and the jaws as APERT elements; also the dynamic aperture

Piwinski's result for a beam with horizontal and vertical dispersion is written here with the
matrix of second moments, which gives his formula without coupling and also holds with it: the
density is that of a Gaussian in (x, y, z), and the relative transverse momentum of two particles
at one place follows from the moments of (px, py) at fixed (x, y, z).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace

import numpy as np

from .._ordered import ordered
from ..constants import C_LIGHT, R_E
from ..sad.export import with_errors
from ..sad.runner import SadError, run_sad, select_line
from .aperture import Aperture
from .optics import Optics

E_CHARGE = 1.602176634e-19
_U, _W = np.polynomial.legendre.leggauss(160)


@dataclass
class Beam:
    """Second moments at the places of the optics."""

    volume: np.ndarray          # sqrt of the determinant of the moments of (x, y, z) [m^3]
    b1: np.ndarray              # Piwinski's B1 and B2
    b2: np.ndarray
    gamma: float
    sigma: np.ndarray           # (n, 6): rms x, px, y, py, z, delta


def beam(o: Optics, e1=None, e2=None, sigma_z=None, sigma_delta=None) -> Beam:
    """e1, e2: emittances of modes 1 and 2 [m]; sigma_z [m]; sigma_delta. Default: those of the
    lattice from SAD (without intrabeam scattering and bunch lengthening)."""
    e = [o.ring.get(k) if v is None else v for k, v in (("e1", e1), ("e2", e2))]
    v = o.inverse
    # the third mode: z^2 = b e3 and delta^2 = e3 / b, with b from the lattice
    rows = np.sqrt((v[:, 4:6, 4:6]**2).sum(2)).mean(0)
    sd = o.ring.get("energy_spread") if sigma_delta is None else sigma_delta
    if None in (*e, sd):
        raise ValueError("SAD gave no emittances; give emittance_x, emittance_y and energy_spread")
    e3 = (sd / rows[1])**2
    size = np.array([e[0], e[0], e[1], e[1], e3, e3])
    m = np.einsum("nij,j,nkj->nik", v, size, v)
    if sigma_z is not None:             # a longer bunch with the same energy spread
        f = sigma_z / np.sqrt(m[:, 4, 4]).mean()
        m[:, 4] *= f
        m[:, :, 4] *= f
    a, b = [0, 2, 4], [1, 3]
    space, mixed = m[:, a][:, :, a], m[:, b][:, :, a]
    fixed = m[:, b][:, :, b] - mixed @ np.linalg.solve(space, mixed.transpose(0, 2, 1))
    p = np.linalg.eigvalsh(np.linalg.inv(fixed))
    k = 1 / (2 * o.gamma**2)
    return Beam(np.sqrt(np.linalg.det(space)), k * (p[:, 1] + p[:, 0]), k * (p[:, 1] - p[:, 0]),
                o.gamma, np.sqrt(np.einsum("nii->ni", m)))


def _function(tm, b1, b2):
    """Piwinski's F(tau_m, B1, B2) / tau_m, without sqrt(pi (B1^2 - B2^2)), by quadrature."""
    from scipy.special import i0e
    low = b1 - b2
    # tau from tau_m up to where the exponential has gone, even steps in log(tau)
    top = np.log(np.maximum(40 / low, 50 * tm) + tm)
    lo = np.log(tm)
    u = 0.5 * (top + lo)[..., None] + 0.5 * (top - lo)[..., None] * _U
    t, tm = np.exp(u), tm[..., None]
    q = t / tm / (1 + t)
    f = ((2 + 1 / t)**2 * (q - 1) + 1 - np.sqrt((1 + t) * tm / t)
         - (4 + 1 / t) / (2 * t) * np.log(q))
    y = f * np.exp(-low[..., None] * t) * i0e(b2[..., None] * t) * np.sqrt(t / (1 + t)) * t
    return 0.5 * (top - lo) * (y @ _W)


def loss_rate(b: Beam, delta, particles, at=slice(None)) -> np.ndarray:
    """Losses per particle and second at the places ``at`` if a momentum change above delta
    (> 0) is lost, for a bunch of this many particles."""
    b1, b2, vol = b.b1[at], b.b2[at], b.volume[at]
    beta2 = 1 - 1 / b.gamma**2
    tm = beta2 * np.square(np.broadcast_to(np.asarray(delta, dtype=float), b1.shape))
    f = np.sqrt(np.pi * (b1**2 - b2**2)) * _function(tm, b1, b2)
    return R_E**2 * C_LIGHT * particles / (8 * np.pi * b.gamma**2 * vol) * f


def loss_rate_scan(b: Beam, delta, particles, *, workers=1):
    """Loss rates (cases, positions) for fixed optics and varying bunch charge.

    delta is a vector of positive scalar acceptances. particles is a scalar or
    one bunch population per case. Reuse quadrature for equal acceptances,
    retaining the arithmetic order of loss_rate.
    """
    ds = np.asarray(delta, dtype=float)
    if ds.ndim != 1 or not ds.size or not np.all(np.isfinite(ds) & (ds > 0)):
        raise ValueError("delta must be a non-empty vector of positive finite values")
    counts = np.broadcast_to(np.asarray(particles, dtype=float), ds.shape)
    if not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError("invalid bunch populations")
    unique, index = np.unique(ds, return_inverse=True)
    scale = np.sqrt(np.pi * (b.b1**2 - b.b2**2))
    denominator = 8 * np.pi * b.gamma**2 * b.volume
    result = np.empty((ds.size, len(b.volume)))

    def integral(d):
        tm = (1 - 1 / b.gamma**2) * np.square(np.broadcast_to(d, b.b1.shape))
        return scale * _function(tm, b.b1, b.b2)

    groups = [[] for _ in unique]
    for i, group in enumerate(index.ravel()):
        groups[group].append(i)
    for group, value in enumerate(ordered(integral, unique, workers)):
        for i in groups[group]:
            result[i] = R_E**2 * C_LIGHT * counts[i] / denominator * value
    return result


def bunch(current, bunches, circumference) -> float:
    """Particles in a bunch."""
    return current / bunches * circumference / (C_LIGHT * E_CHARGE)


@dataclass
class Touschek:
    """Losses by the Touschek effect."""

    rate: float                         # losses per particle and second
    error: float = 0.0                  # standard error from the number of places tracked
    s: np.ndarray = None                # places tracked
    low: np.ndarray = None              # largest energy loss and gain that survive there
    high: np.ndarray = None
    linear: np.ndarray = None           # the same from the linear aperture
    beam: Beam = None
    highest: float = None               # largest change tried
    turns: int = 0
    particles: float = None             # in the bunch

    @property
    def lifetime(self) -> float:
        """[s]"""
        return 1 / self.rate

    def scaled(self, particles) -> "Touschek":
        """For another bunch charge, with the same sizes."""
        f = particles / self.particles
        return replace(self, rate=self.rate * f, error=self.error * f, particles=particles)

    def changed(self, o: Optics, b: Beam, particles, limit=None) -> "Touschek":
        """For another beam (emittances, bunch length) and bunch charge, with the momentum
        acceptance that is known already. limit: the linear acceptance at the places of the
        optics, needed when nothing was tracked."""
        if self.s is None:
            return replace(from_linear(o, b, limit, particles), particles=particles)
        near = np.array([np.argmin(np.abs(o.s - z)) for z in self.s])
        k = np.argsort(self.s)

        def total(q):
            """The ratio to 1 % acceptance varies little along the ring: interpolated."""
            f = 0.5 * sum(loss_rate(q, d, 1.0, near) for d in (self.low, self.high)) \
                / loss_rate(q, 0.01, 1.0, near)
            f = np.interp(o.s, self.s[k], f[k], period=o.circumference)
            return o.weights() @ (loss_rate(q, 0.01, 1.0) * f)

        t = self.scaled(particles)
        f = float(total(b) / total(self.beam))
        return replace(t, rate=t.rate * f, error=t.error * f, beam=b)


def from_linear(o, b, limit, particles) -> Touschek:
    """With the momentum acceptance ``limit`` at the places of the optics."""
    w = o.weights() / o.circumference
    return Touschek(float(w @ loss_rate(b, limit, particles)), beam=b)


@dataclass
class Dynamic:
    """Dynamic aperture at s = 0 on momentum: the largest amplitudes that survive the tracking."""

    a: np.ndarray                       # (n, 2): A_1, A_2 [m^1/2]
    ratio: np.ndarray                   # the same relative to the linear aperture


def choose(b: Beam, o: Optics, particles, places):
    """(rows of the element table, losses at 1 % acceptance): places, each of which stands for the
    same share of the losses at a constant acceptance."""
    t = o.table
    rows = np.where(np.diff(t.s) > 1e-9)[0]
    y = loss_rate(b, 0.01, particles) * o.weights() / o.circumference
    edge = 0.5 * (t.s[rows][1:] + t.s[rows][:-1])
    c = np.cumsum(np.bincount(np.searchsorted(edge, o.s), y, len(rows)))
    at = np.searchsorted(c / c[-1], (np.arange(places) + 0.5) / places)
    return rows[np.minimum(at, len(rows) - 1)], float(y.sum())


def tracked(track, o: Optics, a: Aperture, b: Beam, particles, places=60, highest=None,
            limit=None, directions=0, say=None):
    """(``Touschek``, ``Dynamic`` or None) from tracking, both in the same runs. track: a
    ``Tracking``. places: number of places with a local momentum acceptance; highest: largest
    change of momentum tried; limit: linear acceptance, to compare; directions: number of
    directions in the plane of A_1 and A_2 for the dynamic aperture."""
    at, total = choose(b, o, particles, places)
    one, back = np.unique(at, return_inverse=True)
    if highest is None:
        highest = 1.1 * o.ring.get("bucket_height", 0.03)
    rays = np.zeros((2 * len(one) + directions, 6))
    rays[:2 * len(one), 5] = np.tile([-highest, highest], len(one))
    t = 0.5 * np.pi * (np.arange(directions) + 0.5) / max(directions, 1)
    g = np.stack([np.cos(t) * a.a[0], np.sin(t) * a.a[1]], axis=1)
    if directions:
        g = 1.2 * g * a.amplitude(g[:, 0], g[:, 1])[:, None]
        v = o.inverse[0]
        rays[2 * len(one):] = _largest(v, 0, 0) * g[:, :1] + _largest(v, 1, 2) * g[:, 1:]
    f = track.search(np.r_[np.repeat(one, 2), np.zeros(directions, int)], rays, say=say)
    low, high = highest * f[:2 * len(one)].reshape(-1, 2).T
    near = np.array([np.argmin(np.abs(o.s - z)) for z in o.table.s[one]])
    y = 0.5 * sum(loss_rate(b, q, particles, near) for q in (low, high)) \
        / loss_rate(b, 0.01, particles, near)
    y = y[back]
    r = Touschek(total * float(y.mean()), total * float(y.std() / np.sqrt(len(y))),
                 o.table.s[one], low, high, None if limit is None else limit[near], b, highest,
                 track.turns)
    f = f[2 * len(one):]
    return r, Dynamic(g * f[:, None], 1.2 * f) if directions else None


def _largest(v, mode, row):
    """The point of the ellipse of a mode with 2 J = 1 where x (row 0) or y (row 2) is largest."""
    p = np.arctan2(v[row, 2 * mode + 1], v[row, 2 * mode])
    return v[:, 2 * mode] * np.cos(p) + v[:, 2 * mode + 1] * np.sin(p)


def apert(o: Optics, a: Aperture):
    """(rows of the element table, (n, 4) limits x1, x2, y1, y2 [m]): the chamber and the jaws as
    rectangles at the entrances of thick elements. The opening of a place goes to the nearest
    entrance, scaled with the size of the beam oscillation; corners are not cut."""
    t = o.table
    rows = np.where(np.diff(t.s) > 1e-9)[0]
    if a.boxes is None:
        return rows[:0], np.zeros((0, 4))
    s, gap = a.boxes
    s = np.mod(s, o.circumference)
    here = t.s[rows]
    k = np.clip(np.searchsorted(here, s), 1, len(here) - 1)
    k = np.where(s - here[k - 1] < here[k] - s, k - 1, k)
    p, q = o.at(here), o.at(s)
    f = np.sqrt(p.beta[k] / q.beta)
    out = np.full((len(rows), 4), np.inf)
    np.minimum.at(out, k, gap * f[:, [0, 0, 1, 1]])
    ok = np.isfinite(out).all(1)
    c = p.orbit[ok][:, [0, 0, 2, 2]]
    return rows[ok], c + np.minimum(out[ok], 1.0) * [-1, 1, -1, 1]


_TRACK = """
shnkL=List@@ExtractBeamLine[];
shnkP={{{at}}};
shnkN={{{names}}};
shnkB=BeamLine@@Join[Flatten[Table[Join[Take[shnkL,{{If[i==1,1,shnkP[[i-1]]],shnkP[[i]]-1}}],
  {{shnkN[[i]]}}],{{i,Length[shnkP]}}]],Take[shnkL,{{shnkP[[-1]],Length[shnkL]}}]];
USE shnkB;
{setup}
CELL; RFSW; RAD; {cod} NOFLUC; CALC6D; CALC;
{flags}NPARA={workers};
shnkO={{"DX","DPX","DY","DPY","DZ","DDP"}};
shnkG[k_,d_]:=Module[{{n=Length[d[[1]]],b}},
  b=Table[Twiss[#,k],{{n}}]&/@shnkO;
  b=b+d;
  TrackParticles[{{k,{launch}}},LINE["LENGTH"]][[2]]];
f=OpenWrite["{out}"];
WriteString[f,ToString[LINE["S","$$$"],CForm],"\\n"];
Scan[Function[{{k}},Scan[WriteString[f,ToString[Twiss[#,k],CForm],"\\n"]&,Take[shnkO,4]]],{{{starts}}}];
shnkR={{}};
{particles}
shnkR=Table[Join@@(#[[i]]&/@shnkR),{{i,{columns}}}];
shnkR=TrackParticles[{{1,shnkR}},1,1,{turns}][[2]];
{report}
Close[f];
abort;
"""


@dataclass
class Tracking:
    """Tracks particles in SAD through the lattice with the aperture put in as APERT elements.

    Damping by radiation is on (radiation = True), its random part is not. setup: FFS commands
    after the line is selected, e.g. magnet errors; they run again in the line with the
    apertures, so they must name elements and not count them."""

    lattice: str
    use: str
    optics: Optics
    aperture: Aperture
    turns: int = 1000
    radiation: bool = True
    setup: str = ""
    sad: str = None
    timeout: float = 86400
    workers: int = None

    def survive(self, rows, offsets) -> np.ndarray:
        """Which particles are still there after the turns: offsets (groups, n, 6) from the closed
        orbit (x, px, y, py, z, delta) at the entrances ``rows`` of the element table."""
        got, _ = self._track(rows, offsets, "", "Append[b,Table[1,{n}]]", 7,
                             'Scan[WriteString[f,ToString[If[#==1,1,0]],"\\n"]&,shnkR[[7]]];')
        return np.array([v == "1" for v in got]).reshape(np.shape(offsets)[:2])

    def first_loss(self, rows, offsets):
        """(row of the element table, turn) where each particle is lost, -1 for those that survive;
        offsets as for ``survive``. The row is that of the thick element whose entrance has the
        aperture. Turn 1 ends at the first passage of the start of the line."""
        got, cut = self._track(
            rows, offsets, "NOPOL; LOSSMAP; ",
            "Join[b,{Table[1,{n}],Table[0,{n}],Table[0,{n}]}]", 9,
            r'Scan[Function[{q},Scan[WriteString[f,ToString[#,CForm],"\n"]&,q]],Take[shnkR,{7,9}]];',
            3)
        flag, at, turn = np.array([float(v.replace("*^", "e")) for v in got]).reshape(
            3, *np.shape(offsets)[:2])
        n = len(self.optics.table.s)
        # the line that SAD tracks has one more element in front of each row of cut
        origin = np.insert(np.arange(n), cut, cut)
        # the first turn is tracked by itself; SAD then gives its losses with a minus sign
        turn = np.where(at < 0, 1, turn + 1)
        lost, at = flag != 1, np.abs(at).astype(int) - 1
        if np.any(lost & ((at < 0) | (at >= len(origin)))):
            raise SadError("SAD gave no place for a lost particle")
        row = np.full(at.shape, -1)
        row[lost] = origin[at[lost]]
        return row, np.where(lost, turn, -1).astype(int)

    def _track(self, rows, offsets, flags, launch, columns, report, values=1):
        """The words that SAD writes for the particles, and the rows with an aperture in front."""
        o, rows, offsets = self.optics, np.asarray(rows), np.asarray(offsets)
        cut, lim = apert(o, self.aperture)
        ok = cut > 0                    # the line keeps its first element
        cut, lim = cut[ok], lim[ok]
        if not len(cut):
            raise ValueError("tracking needs a wall or jaws")
        names = [f"SHNKA{i}" for i in range(len(cut))]
        text = "APERT " + "\n".join(
            f"{n}=(DX1={_n(q[0])} DX2={_n(q[1])} DY1={_n(q[2])} DY2={_n(q[3])})"
            for n, q in zip(names, lim)) + ";\n"
        if self.use:
            head = select_line(self.lattice, self.use)
            at = head.rindex("FFS USE=")
            head = head[:at] + text + head[at:]
        else:                           # definitions go in front of the last FFS command
            at = [m.start() for m in re.finditer(r"(?m)^\s*FFS\b", self.lattice)]
            if not at:
                raise ValueError("give the name of the line")
            head = f"{self.lattice[:at[-1]]}\n{text}{self.lattice[at[-1]:]}\n"
        start = rows + 1 + np.searchsorted(cut, rows, side="right")
        put = "\n".join("shnkR=Append[shnkR,shnkG[%d,{%s}]];" % (k, ",\n".join(
            "{" + _list(c) + "}" for c in q.T)) for k, q in zip(start, offsets))
        out = "flags.dat"
        res = run_sad(head + _TRACK.format(
            flags=flags, launch=launch, columns=columns, report=report,
            at=_list(cut + 1), names=_list(names), setup=with_errors(self.setup), out=out,
            particles=put,
            cod="RADCOD;" if self.radiation else "NORADCOD;", starts=_list(start),
            workers=self.workers or os.cpu_count() or 1, turns=int(self.turns)),
            sad=self.sad, timeout=self.timeout, files=[out])
        got = res.files.get(out, "").split()
        n = 1 + 4 * len(rows)
        if len(got) != n + values * offsets.shape[0] * offsets.shape[1]:
            raise SadError("SAD did not finish the tracking\n" + res.log[-3000:])
        q = np.array([float(v.replace("*^", "e")) for v in got[:n]])
        off = np.abs(q[1:].reshape(-1, 4) - o.table.orbit[rows][:, :4]).max()
        if abs(q[0] - o.circumference) > 1e-6 * o.circumference or not off < 1e-5:
            raise SadError(f"the line with apertures differs: length {q[0]:g} m, closed orbit by "
                           f"up to {off:.2g} m or rad")
        return got[n:], cut

    def search(self, rows, rays, levels=(8, 4, 3), say=None) -> np.ndarray:
        """The largest part (0 to 1) of each ray (n, 6) that survives. Tried in levels[0] steps from
        zero, then with levels[1:] more points each time between the last one that survives and
        the first one lost."""
        say = say or (lambda text: None)
        n = len(rays)
        lo, hi = np.zeros(n), np.ones(n)
        for i, m in enumerate(levels):
            f = np.arange(1, m + 1) / (m if i == 0 else m + 1)      # later, the end is known
            d = lo[:, None] + (hi - lo)[:, None] * f
            say(f"tracking {d.size} particles over {self.turns} turns ({i + 1} of {len(levels)})")
            ok = self.survive(rows, d[..., None] * rays[:, None])
            first = np.where(ok.all(1), m, np.argmin(ok, axis=1))
            g = np.concatenate([lo[:, None], d, hi[:, None]], axis=1)
            lo, hi = g[np.arange(n), first], g[np.arange(n), first + 1]
        return 0.5 * (lo + hi)


def _n(v):
    return f"{v:.10f}"


def _list(v):
    q = [x if isinstance(x, str) else str(x) if isinstance(x, (int, np.integer))
         else "0" if x == 0 else f"{x:.10g}" for x in v]
    return ",\n".join(",".join(q[i:i + 12]) for i in range(0, len(q), 12))
