"""The light on a piece of the wall in one object: ``Lattice.light`` (docs/python.md).

    light = ring.light("ring.wall3d", (18, 27), current=0.5)        # direct light
    light = light.reflected(Surface(copper, sigma=0.4e-6, corr=20e-6), n_photons=200_000)
    light.deposits.between(21, 22).total()                          # W and its error
    light.joints()                                                  # gaskets that stand out

It calls ``build_sources``, ``beam_sigma``, ``direct_light``, ``reflect_light``, ``deposits`` and
``scan_joints`` with matching arguments; the attributes ``sources``, ``table``, ``scene``, ``beam``
and ``hits`` are there for calling them, or others, directly.
"""

from __future__ import annotations

import copy
import csv
from functools import cached_property
from pathlib import Path

import numpy as np

from ..inputfile import InputError
from ..result import Result, save
from .direct import direct_light
from .joints import scan_joints
from .parts import direct_light_in_parts
from .post import deposits, write_table
from .reflect import reflect_light
from .wall3d import Wall3D


def lit_range(wall, s_range, upstream, direction, notes, circumference=None):
    """The range of the wall with the part upstream, as far as there is a wall. A wall that
    does not cover the circumference is not taken as a ring. notes: a list for remarks."""
    lo, hi = s_range
    main = [q.s for q in wall.sections if not q.sub]
    length = main[-1] - main[0]
    ring = abs(main[0]) < 1e-6 and (circumference is None or abs(length - circumference) < 0.01)
    if direction == "+s":
        first = lo - upstream
        limit = max(main[0] - length if ring else main[0], hi - length if ring else -np.inf)
        if first < limit - 1e-9:
            notes.append(f"light from upstream starts at s = {limit:g} m, where the wall ends or "
                         "the ring is closed")
        return max(first, limit), hi
    last = hi + upstream
    if last > main[-1] + 1e-9:
        if ring and hi > 0 and circumference is None:
            notes.append(f"light comes from s = {last:g} m, beyond the end of the wall: if the wall "
                         "is a whole ring, give the range minus the circumference")
        elif ring and hi > 0:
            raise InputError("[wall] range: with the beam against s, the light comes from "
                             f"s = {last:g} m, beyond the end of the wall. Give the range minus "
                             f"the circumference ({lo - length:g} to {hi - length:g})")
        else:
            notes.append(f"light from upstream starts at s = {main[-1]:g} m, where the wall ends")
    return lo, min(last, main[-1])


def sources_in(s, lit, circumference) -> np.ndarray:
    """Which of the sources at s lie in the range ``lit``, which may start below 0 in a ring."""
    out = (s >= lit[0]) & (s <= lit[1])
    if lit[0] < 0:
        out |= s >= lit[0] + circumference
        if lit[1] < 0:
            out &= s <= lit[1] + circumference
    return out


class Light(Result):
    """Light on the wall between two places; made by ``Lattice.light``.

    ``deposits``: what the wall absorbs there, ``direct``: the direct light before any reflection
    (both ``shinku.kosen.post.Deposits``). ``sources``, ``table``, ``scene``, ``wall``, ``beam``:
    what it was computed from. ``hits``: result of ``direct_light`` on the scene, which includes
    the part upstream, computed when it is first needed; ``result``: that, or the
    result of ``reflect_light``."""

    def __init__(self, ring, wall, s_range, current=1.0, upstream=50.0, size="equilibrium",
                 direction="+s", precision=None, **options):
        if not s_range[0] < s_range[1]:
            raise ValueError("s_range: from a smaller to a larger s")
        if direction not in ("+s", "-s"):
            raise ValueError('direction is "+s" or "-s"')
        self.title, self.range, self.current = ring.title, tuple(s_range), current
        self.table, self.sources, self.notes = ring.table, ring.sources, []
        self.wall = wall if isinstance(wall, Wall3D) else Wall3D.read(wall)
        self.reverse = direction == "-s"
        lit = lit_range(self.wall, s_range, upstream, direction, self.notes, ring.circumference)
        self.scene = self.wall.to_scene(self.table, s_range=lit, **(precision or {}))
        self.select = sources_in(self.sources.s, lit, ring.circumference)
        self.beam = ring.beam(size)
        self.options, self._reflected = options, None

    @cached_property
    def hits(self):
        """The direct light on the whole scene, result of ``direct_light``."""
        return direct_light(self.sources, self.table, self.scene, self.current, self.select,
                            beam=self.beam, reverse=self.reverse, **self.options)

    def in_parts(self, reduce, folder=None, progress=None):
        """``direct_light_in_parts`` (``shinku.kosen.parts``) for this light: the direct light on the
        whole scene without keeping the rays, when ``hits`` would need too much memory."""
        return direct_light_in_parts(reduce, self.sources, self.table, self.scene, self.current,
                                     folder=folder, progress=progress, select=self.select,
                                     beam=self.beam, reverse=self.reverse, **self.options)

    @property
    def result(self):
        """``hits``, or the result of ``reflect_light`` after ``reflected``."""
        return self.hits if self._reflected is None else self._reflected

    def reflected(self, surfaces, n_photons=1_000_000, seed=1, **options) -> "Light":
        """The same light with reflections. surfaces, options: as for ``reflect_light``. The
        direct light is used again, so several surfaces can be compared quickly."""
        light = reflect_light(self.hits, self.scene, surfaces, n_photons, seed, **options)
        out = copy.copy(self)
        for k in ("deposits", "direct"):
            out.__dict__.pop(k, None)
        out._reflected = light
        return out

    def on_wall(self, kind="absorbed", e_min=0.0):
        """``Deposits`` in the range; kind, e_min: as for ``shinku.kosen.post.deposits``."""
        d = deposits(self.result, self.scene, self.sources, self.table, kind, e_min)
        return d[(d.s >= self.range[0]) & (d.s <= self.range[1])]

    @cached_property
    def deposits(self):
        """What the wall absorbs in the range (``Deposits``)."""
        return self.on_wall()

    @cached_property
    def direct(self):
        """The direct light in the range before any reflection (``Deposits``)."""
        return self.on_wall("direct") if self.has_reflections else self.deposits

    @property
    def has_reflections(self) -> bool:
        """Whether this light comes from ``reflected``."""
        return self._reflected is not None

    def joints(self, joints=None, **options) -> list:
        """``scan_joints`` for the joints of the wall file in the range, or those given."""
        if joints is None:
            joints = [j for j in self.wall.joints if self.range[0] < j[0] < self.range[1]]
        return scan_joints(self.sources, self.table, self.scene, joints, current=self.current,
                           reverse=self.reverse, beam=self.beam, select=self.select, **options)

    @property
    def edges(self) -> np.ndarray:
        """Steps along s for the tables and figures [m]: about 0.05 m, at most 1000."""
        lo, hi = self.range
        return np.linspace(lo, hi, int(np.clip(np.ceil((hi - lo) / 0.05 - 1e-9), 20, 1000)) + 1)

    def report(self) -> str:
        """Power and photons in the range, the largest power per length and the sources, as text."""
        d, (lo, hi) = self.deposits, self.range
        (p, e), (n, f) = d.total(), d.total("photons")
        out = [self.title, "", f"light on the wall from s = {lo:g} to {hi:g} m at {self.current:g} A"]

        def row(name, v, err, unit):
            return f"  {name:26}{v:.4g}" + (f" +- {err:.1g}" if err else "") + f" {unit}"
        name = f"photons above {d.e_min:g} eV" if d.e_min else "photons"
        out += [row("power", p, e, "W"), row(name, n, f, "1/s")]
        limit = getattr(self.result, "e_min", 0.0)
        if limit:
            out.append(f"  reflected photons below {limit:g} eV are left out "
                       f"({self.result.cut_power:.2g} W with the part upstream)")
        if self.has_reflections and p > 0:
            m = d.order > 0
            out.append(f"  {'after a reflection':26}{100 * d.power[m].sum() / p:.3g} % of the power, "
                       f"{100 * d.photons[m].sum() / n:.3g} % of the photons")
        length = float(self.table.s[-1])
        if p > 0 and hi - lo > length - 0.01:
            # a gap in the wall lets light out
            loss = self.sources.energy_loss() * self.current
            out.append(f"  {'energy loss of the beam':26}{loss:.4g} W, {100 * p / loss:.4g} % of it "
                       "lands on the wall")
        if p > 0:
            s, y, _ = d.profile(self.edges)
            out.append(f"  {'largest power per length':26}{y.max():.4g} W/m at s = "
                       f"{s[np.argmax(y)]:.2f} m")
            rows = [q for q in d.by_element("element") if q.fraction >= 1e-3]
            out += ["  from " + ", ".join(f"{q.name} {100 * q.fraction:.3g} %" for q in rows[:5])]
        return "\n".join(out + [f"note: {x}" for x in self.notes])

    def write(self, out):
        """report.txt, profile.csv, origins.csv and the figures into the folder ``out``."""
        out, d = Path(out), self.deposits
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.txt").write_text(self.report() + "\n", encoding="utf-8")
        with open(out / "profile.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["s_m", "power_W_per_m", "error", "photons_per_s_m", "error"])
            s, p, e = d.profile(self.edges)
            _, n, g = d.profile(self.edges, "photons")
            w.writerows([f"{x:.8g}" for x in row] for row in zip(s, p, e, n, g))
        write_table(out / "origins.csv", d.by_element("element"))
        save(self._drawings(), out)

    def _drawings(self) -> dict:
        from . import plots
        if not self.deposits.power.sum() > 0:
            return {}
        both = {"direct": self.direct, "absorbed": self.deposits} if self.has_reflections \
            else {"": self.deposits}
        up = self.wall.up
        return {"power": lambda ax=None: plots.plot_profile(both, self.edges, ax),
                "photons": lambda ax=None: plots.plot_profile(both, self.edges, ax,
                                                              weight="photons"),
                "plan": lambda ax=None: plots.plot_plan(self.sources, self.table, self.scene,
                                                        self.range, ax, rays=self.direct),
                "map": lambda ax=None: plots.plot_unrolled(
                    self.deposits, self.edges, np.arange(-180, 181, 4), scene=self.scene, ax=ax,
                    up=up),
                "chamber": lambda ax=None: plots.plot_outline(
                    self.scene, self.table, self.range, ax, beam="-s" if self.reverse else "+s"),
                "3d": lambda ax=None: plots.plot_3d(
                    self.scene, self.table, self.range, self.deposits, ax, up=up, rings=self.wall
                    if len(self.wall.sections) > 40 else 40),
                "magnets": lambda ax=None: plots.plot_origins(
                    self.deposits.by_element("element"), ax)}
