"""``Lattice``: a ring of SAD with its elements, closed orbit and optics (docs/python.md)."""

from __future__ import annotations

import csv
from functools import cached_property
from pathlib import Path

import numpy as np

from ..result import Result, save
from .export import ElementTable, export_lattice, with_errors
from .runner import select_line


class Lattice(Result):
    """A ring. source: the SAD file, or its text. line: the LINE to use; without it the text must
    select one (FFS USE=...). radiation: closed orbit with the energy loss along the ring. setup:
    FFS commands after the line is selected, e.g. magnet errors. step: largest distance of the
    places of ``optics`` [m]. bend_ramps: linear fringe for the light of bends with F1 and
    FRINGE = 0 (``shinku.kosen.sources.with_bend_ramps``).

    SAD runs when something is asked for, once for each of ``table``, ``optics`` and ``linear``."""

    def __init__(self, source, line=None, radiation=True, setup="", step=0.25, sad=None,
                 bend_ramps=False):
        text = isinstance(source, str) and "\n" in source
        self.text = source if text else Path(source).read_text(encoding="utf-8", errors="replace")
        self.title = line or ("" if text else Path(source).stem)
        self.line, self.radiation, self.setup = line, radiation, setup
        self.step, self.sad, self._beams = step, sad, {}
        self.bend_ramps = bend_ramps

    @cached_property
    def table(self) -> ElementTable:
        """Elements with their parameters, closed orbit and geometry at every entrance."""
        table = export_lattice(self.text, self.line, self.radiation, self.sad, setup=self.setup)
        if self.bend_ramps:
            from ..kosen.sources import with_bend_ramps
            table = with_bend_ramps(table)
        return table

    @cached_property
    def sources(self):
        """``shinku.kosen.sources.Sources``: the light along the closed orbit."""
        from ..kosen.sources import build_sources
        return build_sources(self.table)[0]

    def beam(self, size="equilibrium"):
        """Beam sizes and angles at the ``sources`` (``shinku.kosen.beam.Beam``). size: as in the
        input of ``shinku run``: "equilibrium", emittances [m] {"emit_x": ..., "emit_y": ...} of
        which one may be left out, or "none" (returns None)."""
        if size == "none":
            return None
        if size != "equilibrium" and not (isinstance(size, dict) and size
                                          and set(size) <= {"emit_x", "emit_y"}):
            raise ValueError('size is "none", "equilibrium" or {"emit_x": ..., "emit_y": ...}')
        q = (None, None) if size == "equilibrium" else (size.get("emit_x"), size.get("emit_y"))
        if q not in self._beams:
            from ..kosen.beam import beam_sigma
            text, line = self.text, self.line
            if self.setup.strip():
                text, line = select_line(text, line) + with_errors(self.setup), None
            self._beams[q] = beam_sigma(text, self.sources, self.table, line, (*q, None), self.sad,
                                        radiation=self.radiation)
        return self._beams[q]

    def light(self, wall, s_range, current=1.0, upstream=50.0, size="equilibrium",
              direction="+s", **options):
        """Direct light on a wall between two places: ``shinku.kosen.light.Light``.

        wall: ``Wall3D`` or its file. s_range: (from, to) [m]; may start below 0. current [A].
        upstream: how far before the range magnets give light [m]. size: of the beam, as in
        ``beam``. direction: "-s" for a beam against the direction of the lattice. options: of
        ``shinku.kosen.direct.direct_light``, such as h_res and n_power; precision = {...}: of
        ``Wall3D.to_scene``."""
        from ..kosen.light import Light
        return Light(self, wall, s_range, current, upstream, size, direction, **options)

    @cached_property
    def optics(self):
        """``shinku.kagero.optics.Optics``: orbit, beta, dispersion and normal modes, also inside
        elements; ``optics.ring``: numbers of the ring. Needs a stable ring with RF."""
        from ..kagero.optics import ring_optics
        return ring_optics(self.text, self.line, self.radiation, self.step, table=self.table,
                           sad=self.sad, errors=self.setup)

    @cached_property
    def linear(self):
        """``shinku.sad.errors.Linear``: emittances [m], tunes, and optics at every element."""
        from .errors import linear_optics
        return linear_optics(self.text, self.line, self.setup, self.sad)

    @property
    def circumference(self) -> float:
        """[m]"""
        return float(self.table.s[-1])

    @property
    def energy(self) -> float:
        """[eV]"""
        return self.table.energy

    @property
    def tunes(self) -> np.ndarray:
        """Tunes of the normal modes, with their integers."""
        return self.linear.tunes

    @property
    def emittances(self) -> np.ndarray:
        """Of the modes 1, 2 (x and y without coupling) and 3 [m], with radiation."""
        return self.linear.emittance

    def sizes(self, emit_x=None, emit_y=None) -> np.ndarray:
        """(n, 2): rms width and height of the beam at ``optics.s`` [m], for the equilibrium
        emittances or those given [m]."""
        e = [q if g is None else g for q, g in zip(self.emittances, (emit_x, emit_y, None))]
        return self.optics.sizes(e)

    def report(self) -> str:
        """Main numbers of the ring, as text."""
        t, q, e = self.table, self.optics.ring, self.emittances
        rows = [("energy", t.energy / 1e9, "GeV"), ("circumference", self.circumference, "m"),
                ("tunes", self.tunes, ""), ("emittances, modes 1 and 2", e[:2] * 1e9, "nm"),
                ("energy spread", 100 * q["energy_spread"], "%") if "energy_spread" in q else None,
                ("energy loss per turn", q["energy_loss"] / 1e6, "MeV")
                if "energy_loss" in q else None,
                ("momentum compaction", q["momentum_compaction"], "")
                if "momentum_compaction" in q else None,
                ("bucket height", 100 * q["bucket_height"], "%") if "bucket_height" in q else None]
        return "\n".join([self.title, "", *(
            f"{name:28}{', '.join(f'{x:.6g}' for x in np.atleast_1d(v))} {unit}".rstrip()
            for name, v, unit in filter(None, rows))])

    def write(self, out):
        """report.txt, optics.csv and the figures into the folder ``out``."""
        out, o = Path(out), self.optics
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.txt").write_text(self.report() + "\n", encoding="utf-8")
        with open(out / "optics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["s_m", "beta_x_m", "beta_y_m", "eta_x_m", "eta_y_m", "x_m", "y_m"])
            w.writerows([[f"{v:.8g}" for v in row] for row in np.column_stack(
                [o.s, o.beta, o.dispersion, o.orbit[:, 0], o.orbit[:, 2]])])
        save(self._drawings(), out)

    def _drawings(self) -> dict:
        return {"optics": self._draw_optics, "orbit": self._draw_orbit, "plan": self._draw_plan}

    def plot(self, name="optics", ax=None, s_range=None):
        """"optics": beta functions and dispersion (two axes), "orbit": closed orbit, "plan": the
        ring from above. ax: where to draw. s_range: the part to show [m], not for "plan"."""
        out = super().plot(name, ax)
        if s_range is not None and name != "plan":
            self._zoom(np.ravel(out), *s_range)
        return out

    def _zoom(self, axes, lo, hi):
        for a in axes:
            a.set_xlim(lo, hi)
            v = [y[(x >= lo) & (x <= hi)] for x, y in (q.get_data() for q in a.get_lines())
                 if len(x) > 2]
            v = np.concatenate(v) if v else np.zeros(0)
            if len(v) and np.ptp(v) > 0:
                a.set_ylim(v.min() - 0.08 * np.ptp(v), v.max() + 0.08 * np.ptp(v))

    def _magnets(self, ax):
        """A strip above the axes: bends across the line, focusing quadrupoles and sextupoles
        above it, defocusing ones below."""
        from ..kosen.plots import MUTED
        t = self.table
        strip = ax.inset_axes([0, 1.03, 1, 0.13], sharex=ax)
        strip.axis("off")
        strip.set_ylim(-1.1, 1.1)
        strip.axhline(0, color=MUTED, lw=0.8)
        k = {"QUAD": "K1", "MULT": "K1", "SEXT": "K2"}
        color = {"BEND": "#9db8d9", "SEXT": "#8fcfae", "QUAD": "#e0925f", "MULT": "#e0925f"}
        for kind, c in color.items():
            i = [i for i, q in enumerate(t.type) if q == kind and t.param["L"][i] > 0]
            up = np.sign(t.param[k[kind]][i]) if kind in k else np.zeros(len(i))
            strip.bar(t.s[i], np.where(up == 0, 1.0, up), t.param["L"][i],
                      np.where(up == 0, -0.5, 0.0), align="edge", color=c)

    def _draw_optics(self, ax=None):
        import matplotlib.pyplot as plt

        from ..kosen.plots import SERIES, style
        if ax is None:
            _, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
        o, name = self.optics, "xy"
        for a, q, label in zip(ax, (o.beta, o.dispersion), (r"\beta", r"\eta")):
            for k in (0, 1):
                a.plot(o.s, q[:, k], color=SERIES[k], lw=1.6, label=f"${label}_{name[k]}$")
            a.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
            a.set_xlim(0, self.circumference)
        self._magnets(ax[0])
        style(ax[0], None, "beta function [m]")
        style(ax[1], "s [m]", "dispersion [m]")
        return ax

    def _draw_orbit(self, ax=None):
        from ..kosen.plots import SERIES, new_axes, style
        ax, t = new_axes(ax), self.table
        for k, name in ((0, "x"), (2, "y")):
            ax.plot(t.s, 1e3 * t.orbit[:, k], color=SERIES[k // 2], lw=1.6, label=name)
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        ax.set_xlim(0, self.circumference)
        return style(ax, "s [m]", "closed orbit [mm]")

    def _draw_plan(self, ax=None):
        from ..kosen.plots import INK, SERIES, new_axes, style
        ax, t = new_axes(ax, (5.5, 5.5)), self.table
        x, y = t.geometry[:, 0], t.geometry[:, 1]
        ax.plot(x, y, color=INK, lw=0.8)
        for i, kind in enumerate(t.type[:-1]):
            if kind == "BEND" and t.param["ANGLE"][i]:
                ax.plot(x[i:i + 2], y[i:i + 2], color=SERIES[0], lw=4, solid_capstyle="butt")
        ax.set_aspect("equal", "datalim")
        return style(ax, "X [m]", "Y [m]")
