"""Results in numbers: where the light lands, where it comes from, at which
photon energy.

``deposits`` puts the light of ``direct_light`` or ``reflect_light`` on the
coordinates s, x, y of the wall. Everything else here takes a part of the
wall from it (``Deposits`` can be indexed with a mask) and adds it up:

    d = deposits(light, scene, sources, table)
    pipe = d[(d.s > 10) & (d.s < 12)]
    s, p, err = pipe.profile(np.linspace(10, 12, 201))       # W/m
    for row in pipe.by_element("name"): print(row)
    spec = energy_spectrum(light)                            # W and photons per energy bin

``shinku.kosen.plots`` draws all of this.
"""

from __future__ import annotations

import csv
import re
import warnings
from dataclasses import dataclass, fields, replace

import numpy as np

from ..constants import E_CHARGE
from ..sad.export import ElementTable
from . import spectrum
from .direct import Hits
from .scene import Scene
from .sources import Sources
from .wall import element_frame

KINDS = ("absorbed", "direct", "first", "reflected", "arriving")


@dataclass
class Deposits:
    """Light on the wall. s, x, y are coordinates of the lattice [m]."""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    power: np.ndarray          # [W]
    photons: np.ndarray        # [1/s]
    order: np.ndarray          # reflections before this hit (0: direct light)
    source: np.ndarray         # index of the source slice
    history: np.ndarray        # hits of one macro-photon share it; -1: deterministic
    point: np.ndarray          # (n, 3) global position [m]
    tag: np.ndarray
    n_photons: int = 0
    sources: Sources = None
    table: ElementTable = None
    object: np.ndarray = None  # object of the scene and its triangle (or plate face)
    triangle: np.ndarray = None
    e_min: float = 0.0         # only photons above this energy are counted [eV]

    def __len__(self):
        return len(self.s)

    def __getitem__(self, mask) -> "Deposits":
        cols = {f.name: getattr(self, f.name)[mask] for f in fields(self)
                if isinstance(getattr(self, f.name), np.ndarray)}
        return replace(self, **cols)

    def between(self, a, b) -> "Deposits":
        """The part from s = a to b [m]."""
        return self[(self.s >= a) & (self.s < b)]

    @property
    def angle(self) -> np.ndarray:
        """Direction seen from the reference orbit [rad]: 0 at +x, pi/2 at +y."""
        return np.arctan2(self.y, self.x)

    @property
    def emitted_at(self) -> np.ndarray:
        """s at which the light was emitted [m]."""
        return self._sources().s[self.source]

    def _sources(self) -> Sources:
        if self.sources is None:
            raise ValueError("deposits(..., sources, table) is needed for this")
        return self.sources

    def total(self, weight="power") -> tuple[float, float]:
        """Power [W] (or weight="photons" [1/s]) and its statistical error."""
        p, e = self._sum(np.zeros(len(self), dtype=int), 1, getattr(self, weight))
        return float(p[0]), float(e[0])

    def _sum(self, cell, n, weight):
        """Sums over the cells and their errors; hits of one photon in the
        same cell are not independent."""
        ok = (cell >= 0) & (cell < n)
        cell, w, h = cell[ok], weight[ok], self.history[ok]
        out = np.bincount(cell, weights=w, minlength=n)
        mc = h >= 0
        if not mc.any():
            return out, np.zeros(n)
        key, inv = np.unique(cell[mc].astype(np.int64) * (int(h.max()) + 1) + h[mc],
                             return_inverse=True)
        per = np.bincount(inv, weights=w[mc])
        c = key // (int(h.max()) + 1)
        total = np.bincount(c, weights=per, minlength=n)
        var = np.bincount(c, weights=per**2, minlength=n) - total**2 / max(self.n_photons, 1)
        return out, np.sqrt(np.maximum(var, 0.0))

    def histogram(self, values, edges, weight="power"):
        """Sum of the power [W] (or weight="photons" [1/s]) in the bins of
        any value of the hits, and its error."""
        edges = np.asarray(edges, dtype=float)
        k = np.searchsorted(edges, values, side="right") - 1
        k = np.where(np.asarray(values) == edges[-1], len(edges) - 2, k)
        k = np.where(np.isfinite(values), k, -1)
        p, e = self._sum(k, len(edges) - 1, getattr(self, weight))
        return p, e

    def profile(self, edges, weight="power"):
        """(centres of the bins, power per length [W/m], its error); photons:
        [1/s/m]."""
        edges = np.asarray(edges, dtype=float)
        p, e = self.histogram(self.s, edges, weight)
        ds = np.diff(edges)
        return 0.5 * (edges[1:] + edges[:-1]), p / ds, e / ds

    def around(self, edges_deg=None, center=(0.0, 0.0), weight="power"):
        """Power (or photons) per angle around the chamber: (centres [deg],
        [W/deg], its error). Take a part in s first, for example the face of a step."""
        edges = np.linspace(-180, 180, 73) if edges_deg is None else np.asarray(edges_deg)
        phi = np.degrees(np.arctan2(self.y - center[1], self.x - center[0]))
        phi = (phi - edges[0]) % 360.0 + edges[0]
        p, e = self.histogram(phi, edges, weight)
        d = np.diff(edges)
        return 0.5 * (edges[1:] + edges[:-1]), p / d, e / d

    def unrolled(self, s_edges, angle_edges_deg, weight="power"):
        """Power [W] (or photons [1/s]) in the cells of s and angle, shape (n_s, n_angle)."""
        phi = np.degrees(self.angle)
        a0 = angle_edges_deg[0]
        return np.histogram2d(self.s, (phi - a0) % 360.0 + a0,
                              bins=(s_edges, angle_edges_deg), weights=getattr(self, weight))[0]

    # ---- where it comes from ----

    def labels(self, by="name") -> np.ndarray:
        """A label of the source for every hit; by: see ``source_labels``."""
        names, k = source_labels(self._sources(), self.table, by)
        return names[k[self.source]]

    def by_element(self, by="name") -> list["Origin"]:
        """Power by where the light was emitted, largest first."""
        src = self._sources()
        names, k = source_labels(src, self.table, by)
        k = k[self.source]
        p, e = self._sum(k, len(names), self.power)
        n = np.bincount(k, weights=self.photons, minlength=len(names))
        total = max(p.sum(), 1e-300)
        out = []
        se = src.s[self.source]
        order = np.argsort(k, kind="stable")
        ends = np.searchsorted(k[order], np.arange(len(names) + 1))
        for i in np.argsort(-p, kind="stable"):
            if n[i] <= 0:
                continue
            q = se[order[ends[i]:ends[i + 1]]]
            out.append(Origin(str(names[i]), float(p[i]), float(e[i]), float(n[i]),
                              float(p[i] / total), float(q.min()), float(q.max())))
        return out

    def matrix(self, regions: dict, by="name", weight="power"):
        """Table of power [W] (or photons [1/s]): a row for each source label (largest first), a
        column for each region {name: (s0, s1)} of the wall."""
        names = [r.name for r in self.by_element(by)]
        lab = self.labels(by)
        out = np.zeros((len(names), len(regions)))
        for j, (a, b) in enumerate(regions.values()):
            m = (self.s >= a) & (self.s < b)
            u, inv = np.unique(lab[m], return_inverse=True)
            w = dict(zip(u, np.bincount(inv, weights=getattr(self, weight)[m]))) if len(u) else {}
            out[:, j] = [w.get(n, 0.0) for n in names]
        return names, out


@dataclass(frozen=True)
class Origin:
    """Light from one element, element type or kind of field."""

    name: str
    power: float               # [W]
    error: float
    photons: float             # [1/s]
    fraction: float            # of the power
    s_min: float               # emission points of this light [m]
    s_max: float

    @property
    def mean_energy(self) -> float:
        """Mean photon energy [eV]."""
        return self.power / (self.photons * E_CHARGE) if self.photons else 0.0


def write_table(path, rows):
    """Write a list of dataclass rows (``Origin``, ``JointLight``, ...) as CSV."""
    rows = list(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if rows:
            names = [q.name for q in fields(rows[0])]
            w.writerow(names)
            w.writerows([getattr(r, n) for n in names] for r in rows)


FIELD_OF_TYPE = {"QUAD": "quadrupole", "SEXT": "sextupole", "OCT": "octupole",
                 "MULT": "multipole", "SOL": "solenoid", "DRIFT": "solenoid"}


def source_labels(src: Sources, table: ElementTable, by="name"):
    """(labels, index into them for every source).

    by: "element" (each element by itself), "name" (elements of the same
    name in SAD together), "type" (BEND, QUAD, ...), or "field": bends
    without and in their fringe ramps, quadrupoles, sextupoles, ..., ramps of
    solenoids where these radiate on their own."""
    el = np.asarray(src.element)
    used, inv = np.unique(el, return_inverse=True)
    if by == "element":
        lab = [table.name[i] for i in used]
    elif by == "name":
        lab = [re.sub(r"\.\d+$", "", table.name[i]) for i in used]
    elif by == "type":
        lab = [table.type[i] for i in used]
    elif by == "field":
        lab = [_FIELD_BEND if table.type[i] == "BEND" else
               FIELD_OF_TYPE.get(table.type[i], table.type[i].lower()) for i in used]
        lab = np.array(lab, dtype=object)[inv]
        lab[_in_ramp(src, table) & (lab == _FIELD_BEND)] = "bend, fringe ramp"
        lab[np.asarray(src.part) == 2] = "solenoid ramp"
        names, k = np.unique(lab.astype(str), return_inverse=True)
        return names, k
    else:
        raise ValueError(f"by must be element, name, type or field, not {by!r}")
    names, k = np.unique(np.array(lab, dtype=str), return_inverse=True)
    return names, k[inv]


_FIELD_BEND = "bend"


def _in_ramp(src, table):
    """Sources in the linear fringe ramps of bends (F1 + FB1, F1 + FB2)."""
    el = np.asarray(src.element)
    p = {k: np.asarray(table.param[k], dtype=float)[el] for k in ("L", "F1", "FB1", "FB2",
                                                                  "FRINGE")}
    t = src.s - np.asarray(table.s)[el]
    on = p["FRINGE"] != 0
    a, b = on * (p["F1"] + p["FB1"]) / 2, on * (p["F1"] + p["FB2"]) / 2
    return (t < a) | (t > p["L"] - b)


def deposits(light, scene: Scene, sources: Sources = None, table: ElementTable = None,
             kind="absorbed", e_min: float = 0.0) -> Deposits:
    """The light on the wall in the coordinates of the lattice.

    light: result of ``direct_light`` or ``reflect_light``. kind (for the
    latter): "absorbed" (everything), "direct" (the direct light as it
    arrives, before reflection), "first" (what the wall absorbs of it),
    "reflected" (absorbed after at least one reflection), "arriving" (what
    arrives at the wall, before absorption, counted again at every hit).
    e_min: only the power and the number of photons above this energy [eV]
    (docs/photons.md). When ``reflect_light`` followed only photons above its
    own e_min, the photons are counted from there unless a higher energy is
    given; the power then lacks only the reflected light below it. sources, table:
    those of the light, needed for ``by_element`` and similar, and for hits on
    parts of the scene without wall coordinates (plates, CAD), which are then
    placed by their distance to the reference orbit."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    limit = _limit(light, kind)
    if 0 < e_min < limit:
        _refuse(limit)
    parts = _parts(light, kind)
    cols = []
    for q in parts:
        n = len(q.power)
        first = isinstance(q, Hits)
        if first:
            # photons of a Monte Carlo are independent; a deterministic ray has no error
            hist = np.arange(n) if q.n_photons else np.full(n, -1)
        else:
            hist = q.history + (len(light.first) if light.first.n_photons else 0)
        cols.append([scene.interpolate("sxy", q.object, q.triangle, q.u, q.v)
                     if scene.vertex_data.get("sxy") else np.full((n, 3), np.nan),
                     *_above(light, q, kind, e_min), np.zeros(n, dtype=int) if first else q.order,
                     q.source, hist, q.point, q.tag, q.object, q.triangle])
    # column by column, each freed once it is joined: there can be tens of millions of hits
    sxy, power, photons, order, source, hist, point, tag, obj, tri = (
        np.concatenate([c.pop(0) for c in cols]) for _ in range(10))
    lost = ~np.isfinite(sxy[:, 0])
    if np.any(lost) and table is not None:
        near = sources.s[source[lost]] if sources is not None else None
        sxy[lost] = locate(point[lost], table, near)
    elif power[lost].sum() > 0:
        warnings.warn(f"{power[lost].sum():.4g} W on parts without wall coordinates have no s; "
                      "give the table to place them", stacklevel=2)
    if limit > e_min:       # e_min = 0: all the power, but the photons from one energy on
        photons = np.concatenate([_above(light, q, kind, limit)[1] for q in parts])
        e_min = limit
    n_mc = max([p.n_photons for p in parts])
    return Deposits(*sxy.T, power, photons, order, source, hist, point, tag, n_mc,
                    sources, table, obj, tri, e_min)


def _parts(light, kind):
    """The hits that make up one kind of ``deposits``."""
    if hasattr(light, "first"):
        return {"absorbed": [light.first, light], "first": [light.first],
                "direct": [light.incident], "reflected": [light],
                "arriving": [light.incident, light]}[kind]
    if kind == "reflected":
        raise ValueError("this is direct light only; use the result of reflect_light")
    return [light]


def _limit(light, kind) -> float:
    """Energy above which this kind of light was computed [eV]."""
    return 0.0 if kind in ("direct", "first") else getattr(light, "e_min", 0.0)


def _refuse(limit):
    raise ValueError(f"the reflected light was followed only above {limit:g} eV (e_min of "
                     "reflect_light); choose this energy or a higher one")


def _above(light, q, kind, e_min):
    """Power and photon rate above e_min of the hits q (direct hits or the
    later hits of the reflected light) for one kind of ``deposits``."""
    if isinstance(q, Hits):
        return light.first_above(e_min) if hasattr(light, "first") and q is light.first \
            else q.above(e_min)
    m = q.energy >= e_min
    if kind == "arriving":
        return q.arriving * q.energy * E_CHARGE * m, q.arriving * m
    return q.power * m, q.photons * m


def _project(points, table, i) -> np.ndarray:
    """s, x, y of points by the reference orbit in the row i, continued
    beyond its ends."""
    s0, L = table.s[i], table.param["L"][i]
    r, ex, ey, es = element_frame(table, i, s0)
    d = points - r
    along, x, y = d @ es, d @ ex, d @ ey
    h = table.param["ANGLE"][i] / L if table.type[i] == "BEND" else 0.0
    if h == 0.0:
        return np.stack([s0 + along, x, y], axis=1)
    c, sn = np.cos(table.param["ROTATE"][i]), np.sin(table.param["ROTATE"][i])
    u, v = c * x - sn * y, sn * x + c * y
    sg = np.sign(h)                                  # turn about the centre of the arc
    turn = np.arctan2(sg * along, sg * (1.0 / h + u))
    u = sg * np.hypot(1.0 / h + u, along) - 1.0 / h
    return np.stack([s0 + turn / h, c * u + sn * v, -sn * u + c * v], axis=1)


def locate(points, table: ElementTable, near=None, reach=200.0) -> np.ndarray:
    """(n, 3) coordinates s, x, y of global points: those of the closest point
    of the reference orbit. near: s [m] of a place on the orbit not further
    than ``reach`` away from each point (needed where the orbit comes back)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    out = np.full((len(points), 3), np.nan)
    s0, L = np.asarray(table.s), np.asarray(table.param["L"], dtype=float)
    rows = np.nonzero(L > 0)[0]
    # samples: at most 0.1 m apart
    samp = [(i, a) for i in rows for a in
            s0[i] + L[i] * (np.arange(max(1, int(np.ceil(L[i] / 0.1)))) + 0.5)
            / max(1, int(np.ceil(L[i] / 0.1)))]
    ri, rs = np.array([a for a, _ in samp]), np.array([b for _, b in samp])
    pos = np.array([element_frame(table, i, a)[0] for i, a in samp])
    group = np.zeros(len(points)) if near is None else np.floor(np.asarray(near) / 20.0)
    for g in np.unique(group):
        m = np.nonzero(group == g)[0]
        use = np.arange(len(rs)) if near is None else np.nonzero(
            np.abs(rs - (g + 0.5) * 20.0) < reach + 10.0)[0]
        for q in np.array_split(m, len(m) * len(use) // 5_000_000 + 1):
            d2 = ((points[q, None, :] - pos[None, use, :]) ** 2).sum(axis=2)
            row = ri[use[np.argmin(d2, axis=1)]]
            for _ in range(3):       # beyond the end of the element: the next one
                for i in np.unique(row):
                    out[q[row == i]] = _project(points[q[row == i]], table, i)
                at = np.searchsorted(rows, row)
                step = (out[q, 0] > s0[row] + L[row] + 1e-12).astype(int) \
                    - (out[q, 0] < s0[row] - 1e-12)
                new = rows[np.clip(at + step, 0, len(rows) - 1)]
                if np.array_equal(new, row):
                    break
                row = new
    return out


# ---- photon energy -------------------------------------------------------------

@dataclass
class Spectrum:
    """Power [W] and photon rate [1/s] in bins of the photon energy. The errors are those of the
    sample of reflected photons, taken as independent of each other."""

    edges: np.ndarray          # [eV]
    power: np.ndarray
    photons: np.ndarray
    power_error: np.ndarray | None = None
    photons_error: np.ndarray | None = None

    def __post_init__(self):
        for name in ("power_error", "photons_error"):
            if getattr(self, name) is None:
                setattr(self, name, np.zeros(len(self.edges) - 1))

    @property
    def energy(self) -> np.ndarray:
        """Centres of the bins (geometric mean) [eV]."""
        return np.sqrt(self.edges[1:] * self.edges[:-1])

    @property
    def per_decade(self) -> tuple[np.ndarray, np.ndarray]:
        """Power [W] and photon rate [1/s] per decade of the energy."""
        w = np.diff(np.log10(self.edges))
        return self.power / w, self.photons / w

    @property
    def per_bandwidth(self) -> np.ndarray:
        """Photon rate per 0.1% bandwidth [1/s]."""
        return self.photons / np.diff(np.log(self.edges)) * 1e-3

    def above(self, energy) -> tuple[float, float]:
        """Power [W] and photon rate [1/s] above an energy [eV] (within a bin:
        in proportion to the logarithm of the energy)."""
        le = np.log(self.edges)
        f = np.clip((le[1:] - np.log(energy)) / np.diff(le), 0.0, 1.0)
        return float(self.power @ f), float(self.photons @ f)

    def __add__(self, other: "Spectrum") -> "Spectrum":
        self._same(other)
        return Spectrum(self.edges, self.power + other.power, self.photons + other.photons,
                        *self._errors(other))

    def __sub__(self, other: "Spectrum") -> "Spectrum":
        self._same(other)
        return Spectrum(self.edges, self.power - other.power, self.photons - other.photons,
                        *self._errors(other))

    def _errors(self, other):
        return (np.hypot(self.power_error, other.power_error),
                np.hypot(self.photons_error, other.photons_error))

    def _same(self, other):
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("the spectra have different energy bins")


def energy_edges(low=1.0, high=1e6, per_decade=20) -> np.ndarray:
    """Bins of the photon energy [eV], equal steps of the logarithm."""
    return np.geomspace(low, high, int(round(np.log10(high / low) * per_decade)) + 1)


def energy_spectrum(light, kind="absorbed", edges=None, where=None, where_later=None) -> Spectrum:
    """Spectrum of the light on the wall, or on a part of it.

    kind: as in ``deposits``, and "leaving": the light that the wall reflects
    at the first hits. where: mask over the direct hits; where_later: mask
    over the later hits of reflected light. With a ``Deposits`` d of
    kind="absorbed", these are m[:n] and m[n:] with n = len(light.first).

    The direct light has the exact spectrum of each ray (the angle to the
    orbit plane and the critical energy). The light absorbed at the first
    hits is the direct minus the reflected light; the latter is a Monte Carlo
    sample, so that this difference can fluctuate around zero in bins where
    nearly everything is reflected. Energies outside the bins are left out.
    With an e_min in ``reflect_light`` the bins begin there or above."""
    limit = 0.0 if kind == "direct" else getattr(light, "e_min", 0.0)
    edges = energy_edges(max(1.0, limit)) if edges is None else np.asarray(edges, dtype=float)
    if edges[0] < limit * (1 - 1e-12):
        _refuse(limit)
    if isinstance(light, Hits):
        if kind in ("reflected", "leaving", "first"):
            raise ValueError("this is direct light only; use the result of reflect_light")
        return _ray_spectrum(light, edges, where)
    if kind == "direct":
        return _ray_spectrum(light.incident, edges, where)
    if kind in ("reflected", "arriving"):
        m = slice(None) if where_later is None else where_later
        if kind == "arriving":
            return (_ray_spectrum(light.incident, edges, where)
                    + _binned(light.energy[m], light.arriving[m], edges))
        return _binned(light.energy[m], light.photons[m], edges)
    if kind in ("leaving", "first"):
        m = slice(None) if where is None else np.asarray(where)[light.ray]
        away = _binned(light.start_energy[m], light.start_photons[m], edges)
        return away if kind == "leaving" else \
            _ray_spectrum(light.incident, edges, where) - away
    if kind == "absorbed":
        return (energy_spectrum(light, "first", edges, where)
                + energy_spectrum(light, "reflected", edges, where_later=where_later))
    raise ValueError(f"kind must be leaving or one of {', '.join(KINDS)}, not {kind!r}")


def _binned(energy, photons, edges):
    def h(w):
        return np.histogram(energy, edges, weights=w)[0]

    return Spectrum(edges, h(photons * energy) * E_CHARGE, h(photons),
                    np.sqrt(h((photons * energy)**2)) * E_CHARGE, np.sqrt(h(photons**2)))


def _ray_spectrum(hits: Hits, edges, where) -> Spectrum:
    m = np.ones(len(hits), dtype=bool) if where is None else np.asarray(where)
    if hits.energy is not None:
        return _binned(hits.energy[m], hits.photons[m], edges)
    p, n, x, scale = hits.power[m], hits.photons[m], hits.x[m], hits.scale[m]
    ok = (n > 0) & (p > 0)
    p, n, x, scale = p[ok], n[ok], x[ok], scale[ok]
    # rays with the same scale have the same spectrum per polarization: bin them finely
    step = 0.01
    k = np.round(np.log(scale) / step).astype(int)
    lo = k.min() if len(k) else 0
    cells = (k.max() - lo + 1) if len(k) else 0
    xe, w = spectrum.xi_grid()
    out = {"power": np.zeros(len(edges) - 1), "number": np.zeros(len(edges) - 1)}
    for kind, q in (("power", p), ("number", n)):
        fpi = spectrum.pi_fraction(x, kind)
        for pol, a in (("sigma", q * (1 - fpi)), ("pi", q * fpi)):
            cum = np.r_[0.0, np.cumsum(w[kind, pol])]
            amount = np.bincount(k - lo, weights=a, minlength=cells)
            for j in np.nonzero(amount)[0]:
                at = np.interp(np.cbrt(edges / np.exp((lo + j) * step)), np.cbrt(xe), cum)
                out[kind] += amount[j] * np.diff(at)
    return Spectrum(edges, out["power"], out["number"])


# ---- the chamber around the orbit ---------------------------------------------------

def aperture(scene: Scene, table: ElementTable, s, angles_deg, center=(0.0, 0.0)) -> np.ndarray:
    """Distance [m] from the reference orbit (or a point ``center`` = (x, y)
    beside it) to the wall, shape (n_s, n_angle), by tracing rays in the
    plane across the orbit; inf where there is no wall. s < 0: the end of a
    ring, s + circumference."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    a = np.radians(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    t0 = np.asarray(table.s)
    org, dirn = np.empty((len(s), len(a), 3)), np.empty((len(s), len(a), 3))
    for j, v in enumerate(s):
        v = v + t0[-1] if v < 0 else v
        i = int(np.clip(np.searchsorted(t0, v, side="right") - 1, 0, len(table) - 1))
        r, ex, ey, _ = element_frame(table, i, v)
        org[j] = r + center[0] * ex + center[1] * ey
        dirn[j] = np.cos(a)[:, None] * ex + np.sin(a)[:, None] * ey
    h = scene.trace(org.reshape(-1, 3), dirn.reshape(-1, 3))
    return np.where(h.object >= 0, h.t, np.inf).reshape(len(s), len(a))


def cell_areas(scene, table, s_edges, angle_edges_deg) -> np.ndarray:
    """Area [m^2] of the wall in the cells of ``Deposits.unrolled``, from the
    corners of the cells (faces of steps are part of the cell around them)."""
    r = aperture(scene, table, np.asarray(s_edges, dtype=float) + 1e-9, angle_edges_deg)
    r = np.where(np.isfinite(r), r, np.nan)  # a missing corner gives an undefined area
    a = np.radians(angle_edges_deg)
    p = np.stack([np.broadcast_to(np.asarray(s_edges)[:, None], r.shape),
                  r * np.cos(a), r * np.sin(a)], axis=2)
    d1, d2 = p[1:, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, 1:]
    with np.errstate(invalid="ignore"):
        out = 0.5 * np.linalg.norm(np.cross(d1, d2), axis=2)
    return np.where(np.isfinite(out), out, np.nan)
