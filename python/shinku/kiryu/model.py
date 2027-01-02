"""A chamber with its pumps and gas in one object: from the parts to pressures, tables
and files.

    ch = Chamber().pipe("main", 0.10, 1.0, ends=("pump", "main"))
    m = Model(ch, size=0.02)
    m.pump("turbo", "pump", speed={"N2": 0.3, "H2": 0.25})
    m.outgassing({"main": {"H2": 1e-8, "H2O": 1e-7}})        # Pa m^3/(s m^2) = Pa m/s
    r = m.solve()
    r.along((0, 0, 0.01), (0, 0, 0.99))

Light from Kosen is not needed; for beam pipes along a lattice see docs/kiryu.md.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..constants import K_BOLTZMANN
from .chamber import Chamber, SurfacePatches
from .patches import exchange
from .profile import Profile, _places
from .solve import Kiryu, Solution, view


class Model:
    """chamber: a ``Chamber``, or a ``Scene`` with small triangles whose normals point
    to the gas. size: of the cells [m]; results come close to the limit of small cells
    when it is a quarter of the radius of the pipes or less. n_rays: rays per cell."""

    def __init__(self, chamber, size, n_rays=1024, temperature=293.15, seed=1):
        self.chamber = chamber
        scene = chamber.scene(size) if isinstance(chamber, Chamber) else chamber
        self.patches = SurfacePatches(scene, size)
        self.exchange = exchange(self.patches, n_rays, seed)
        self.kiryu = Kiryu(self.exchange, temperature)
        self.temperature = float(temperature)
        self.sources: dict = {}             # name -> {gas: molecules/s per cell}
        self.adsorbed: list = []            # (gas, mask of cells, Adsorption, coverage)
        self.laws: dict = {}                # name -> factor against time, for ``pump_down``

    def area(self, tag) -> float:
        """Area that the gas sees [m^2], as counted by the rays (about 1%)."""
        k = self.patches.select(tag)
        return float(self.kiryu.strip_area[k].sum())

    def _where(self, tag, center, radius):
        if tag is None and center is None:
            raise ValueError("give a tag or a place")
        k = self.patches.select(tag, center, radius)
        if not self.kiryu.strip_area[k].sum() > 0:
            raise ValueError(f"no surface there ({tag!r})")
        return k

    def pump(self, name, tag=None, speed=None, sticking=None, center=None, radius=None):
        """A pump on the surface with a tag, or within a radius of a point. speed:
        {gas: m^3/s} relative to the pressure of the gas arriving there; sticking: part
        of the arriving molecules that stays, a number or by gas."""
        self.kiryu.add_pump(name, self._where(tag, center, radius), speed, sticking)
        return self

    def wall_temperature(self, temperatures):
        """Surfaces that are colder or warmer than the rest: {tag: K}. Molecules leave them with
        their temperature. Speeds of pumps and gas loads [Pa m^3/s] still refer to the
        ``temperature`` of the model, whatever the surface."""
        for tag, t in temperatures.items():
            self.kiryu.set_temperature(self.patches.select(tag), t)
        return self

    def _spread(self, name, k, per_area, total, law=None):
        a = self.kiryu.strip_area[k]
        cell = np.bincount(self.patches.strip_patch[k], weights=a, minlength=len(self.patches))
        if name in self.sources:
            raise ValueError(f"there is already gas named {name!r}")
        scale = 1 / (K_BOLTZMANN * self.temperature)
        self.sources[name] = {g: cell * scale * (q / a.sum() if total else q)
                              for g, q in per_area.items()}
        if law is not None:
            self.laws[name] = law

    def outgassing(self, rates, name=None, law=None):
        """Gas from surfaces: {tag: {gas: Pa m^3/(s m^2)}}. 1 mbar l/(s cm^2) = 1000. law: factor on
        the rates against the time [s] for ``pumpdown.pump_down``, a function such as
        ``gas.PowerLaw`` or {gas: function}; ``solve`` takes the rates as they are."""
        for tag, q in rates.items():
            self._spread(name or f"outgassing {tag}", self._where(tag, None, None), q, False,
                         law)
        return self

    def leak(self, name, rates, tag=None, center=None, radius=None, law=None):
        """A total amount {gas: Pa m^3/s}, spread over a tag or around a point: a leak,
        an inlet, a part whose gas load was measured. 1 mbar l/s = 0.1 Pa m^3/s. law: as in
        ``outgassing``."""
        self._spread(name, self._where(tag, center, radius), rates, True, law)
        return self

    def adsorption(self, tag, gases, coverage=1.0):
        """Surfaces to which molecules stick and from which they are freed again, for
        ``pumpdown.pump_down``: {gas: ``gas.Adsorption``}. coverage: part of the
        places taken at the start; 1 after a stay in air. In a steady state it changes nothing, so
        ``solve`` leaves it out."""
        if not 0 <= coverage <= 1:
            raise ValueError("coverage: from 0 to 1")
        cells = self.kiryu.whole(self._where(tag, None, None))
        for g, a in gases.items():
            if any(g == h and np.any(cells & m) for h, m, _, _ in self.adsorbed):
                raise ValueError(f"there is already {g} on part of {tag!r}")
            self.adsorbed.append((g, cells, a, float(coverage)))
        return self

    def desorption(self, name, rates):
        """Molecules/s per cell, {gas: array}, from another calculation."""
        self.sources[name] = rates
        return self

    def solve(self) -> "Result":
        """Pressures with all sources given so far."""
        gases = list(dict.fromkeys(g for q in self.sources.values() for g in q))
        if not gases:
            raise ValueError("no gas: use outgassing or leak")
        zero = np.zeros(len(self.patches))
        return Result(self, {g: self.kiryu.solve(sum((q[g] for q in self.sources.values()
                                                      if g in q), zero), g) for g in gases})


@dataclass
class Result:
    """Steady state for all gases, or the state at one time (``pumpdown.History.state``)."""

    model: Model
    gases: dict         # gas -> Solution
    sources: dict = None        # at that time, as ``Model.sources``; None: steady state

    def __getitem__(self, gas) -> Solution:
        return self.gases[gas]

    def wall(self, gas=None):
        """Pressure on every cell of the wall [Pa]; default: the sum of all gases."""
        q = self.gases.values() if gas is None else [self.gases[gas]]
        return sum(s.pressure for s in q)

    def at(self, points, n_rays=4096) -> dict:
        """Pressure at points inside [Pa], {gas: values, "total": values}."""
        r = {g: q[0] for g, q in self._at(points, n_rays).items()}
        r["total"] = sum(r.values())
        return r

    def density_at(self, points, n_rays=4096) -> dict:
        """Molecules per volume at points inside [1/m^3], {gas: values}."""
        return {g: q[1] for g, q in self._at(points, n_rays).items()}

    def _at(self, points, n_rays):
        """Pressure and density at points, {gas: (2, n)}."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        ch = self.model.chamber
        if isinstance(ch, Chamber) and ch.bodies and len(ch.bodies) == len(ch._mesh):
            out = ch.depth(points) <= 0
            if out.any():
                warnings.warn(f"{out.sum()} points are not inside the chamber: nan", stacklevel=3)
        else:
            out = np.zeros(len(points), dtype=bool)
        r = {g: np.full((2, len(points)), np.nan) for g in self.gases}
        if not out.all():
            v = view(self.model.patches, points[~out], n_rays)
            for g, s in self.gases.items():
                r[g][:, ~out] = s.pressure_at(v), s.density_at(v)
        return r

    def along(self, start, end, n=101, n_rays=4096) -> dict:
        """The same on a straight line; "s": distance from the start [m]."""
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        f = np.linspace(0, 1, n)
        return {"s": f * np.linalg.norm(b - a), **self.at(a + f[:, None] * (b - a), n_rays)}

    def on_curve(self, points, n_rays=4096) -> Profile:
        """Pressure along a ``profile.curve``, or at points (n, 3) in order. Points that
        are not inside the chamber: nan."""
        points, s = _places(points)
        both = self._at(points, n_rays)
        r = Profile(s, {g: q[0] for g, q in both.items()}, self.model.temperature, points)
        if self.model.kiryu.wall is not None:
            r.counted = {g: q[1] for g, q in both.items()}
        return r

    def balance(self) -> list:
        """Rows (gas, "pump", "source" or "volume", name, Pa m^3/s, share of the
        sources). "volume": what the pumps take beyond the sources, while the pressure changes."""
        kt, rows = K_BOLTZMANN * self.model.temperature, []
        for g, s in self.gases.items():
            total = s.source.sum()
            each = [("source", n, q[g].sum()) for n, q in (
                self.model.sources if self.sources is None else self.sources).items() if g in q]
            each += [("pump", n, q) for n, q in s.pumped.items()]
            if self.sources is not None:
                each.insert(-len(s.pumped) or len(each),
                            ("volume", "gas in the chamber", sum(s.pumped.values()) - total))
            rows += [(g, k, n, float(q * kt), float(q / total) if total > 0 else 0.0)
                     for k, n, q in each]
        return rows

    def report(self) -> str:
        """The balance and the range of the pressure on the wall, as text."""
        seen = self.model.exchange.area > 0
        out = [f"{len(self.model.patches)} cells, {self.model.exchange.area.sum():.4g} m^2, "
               f"{self.model.temperature:g} K", "",
               f"{'gas':6}{'wall pressure [Pa]: lowest':>28}{'mean':>12}{'highest':>12}"]
        a = self.model.exchange.area
        for g in [*self.gases, None]:
            p = self.wall(g)
            out.append(f"{g or 'total':6}{p[seen].min():28.3e}{(a @ p) / a.sum():12.3e}"
                       f"{p[seen].max():12.3e}")
        out += ["", f"{'gas':6}{'':8}{'name':28}{'Pa m^3/s':>12}{'share':>9}"]
        out += [f"{g:6}{k:8}{n:28}{q:12.3e}{100 * f:8.1f}%" for g, k, n, q, f in self.balance()]
        wall = self.model.kiryu.wall
        if wall is not None:
            p = self.model.patches
            out += ["", "walls at another temperature: " + ", ".join(
                f"{n} {wall[p.patch_tag == i][0]:g} K" for n, i in p.scene.tags.items()
                if np.any(wall[p.patch_tag == i] != self.model.temperature))]
        return "\n".join(out)

    # ---- files

    def triangles(self):
        """What the gas sees: corners (n, 3, 3) and the cell of each triangle. What is
        hidden inside another part is left out."""
        p = self.model.patches
        t = np.arange(len(p.corners))
        if not p.scene.unions:
            return p.corners, p.tri_patch
        corner = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3]])
        seen = np.array([p.valid(t, np.tile(b, (len(t), 1))) for b in corner])
        whole, cut = seen.all(axis=0), seen.any(axis=0) & ~seen.all(axis=0)
        c, cell = [p.corners[whole]], [p.tri_patch[whole]]
        # triangles across the edge of an opening: in 64 pieces
        t = np.repeat(np.nonzero(cut)[0], 64)
        b = np.tile(_pieces(3), (cut.sum(), 1, 1))
        ok = p.valid(t, b.mean(axis=1))
        c.append(np.einsum("nij,njk->nik", b[ok], p.corners[t[ok]]))
        cell.append(p.tri_patch[t[ok]])
        return np.concatenate(c), np.concatenate(cell)

    def write_vtk(self, path):
        """Legacy VTK file for ParaView and similar: the wall with the pressure of every
        gas, the total and the surface numbers."""
        c, cell = self.triangles()
        v, inv = np.unique(np.round(c.reshape(-1, 3), 9), axis=0, return_inverse=True)
        f = inv.reshape(-1, 3)
        data = {f"p_{g}_Pa": s.pressure[cell] for g, s in self.gases.items()}
        data["p_total_Pa"] = self.wall()[cell]
        with open(path, "w") as fh:
            fh.write("# vtk DataFile Version 3.0\nShinku/Kiryu\nASCII\nDATASET POLYDATA\n")
            fh.write(f"POINTS {len(v)} float\n")
            np.savetxt(fh, v, "%.7g")
            fh.write(f"POLYGONS {len(f)} {4 * len(f)}\n")
            np.savetxt(fh, np.column_stack([np.full(len(f), 3), f]), "%d")
            fh.write(f"CELL_DATA {len(f)}\nSCALARS surface int 1\nLOOKUP_TABLE default\n")
            np.savetxt(fh, self.model.patches.patch_tag[cell], "%d")
            for name, q in data.items():
                fh.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
                np.savetxt(fh, q, "%.6g")

    def write_html(self, path, title="Kiryu"):
        """A page with the chamber in 3D, coloured by the pressure on the wall. It needs
        no other file and no network."""
        c, cell = self.triangles()
        p = self.model.patches
        gases = {g: self.wall(g)[cell] for g in self.gases}
        if len(gases) > 1:
            gases = {"total": self.wall()[cell], **gases}
        write_page(path, title, c, gases, p.patch_tag[cell], p.scene.tags)


def write_page(path, title, corners, values, tag, tags, units=None):
    """A page with triangles (n, 3, 3) in 3D, coloured by values {name: one per triangle}.
    tag: number of the surface of each triangle, tags: {name: number}. units: {name: factor},
    the first one is shown at the start (default: pressures in Pa)."""
    names = {i: t for t, i in tags.items()}
    if len(names) > 256:
        raise ValueError("too many surface tags for the page")

    def text(a, kind):
        return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode()

    data = {"pos": text(corners, "<f4"), "cell": text(np.arange(len(corners)), "<u4"),
            "tag": text(tag, "u1"), "p": {g: text(v, "<f4") for g, v in values.items()},
            "tags": [names[i] for i in range(len(names))], "units": units,
            "lo": corners.min(axis=(0, 1)).tolist(), "hi": corners.max(axis=(0, 1)).tolist()}
    page = Path(__file__).with_name("view.html").read_text(encoding="utf-8")
    page = page.replace("__TITLE__", html.escape(title))
    page = page.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    Path(path).write_text(page, encoding="utf-8")


def _pieces(levels):
    """Barycentric corners (4^levels, 3, 3) of the pieces of a triangle."""
    t = np.eye(3)[None]
    for _ in range(levels):
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        t = np.concatenate([np.stack(q, axis=1) for q in
                            ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return t


def write_profile(path, profile: dict):
    """A result of ``Result.along`` or ``at`` as CSV."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"{k}_m" if k == "s" else f"p_{k}_Pa" for k in profile])
        w.writerows([f"{x:.6g}" for x in row] for row in zip(*profile.values()))
