"""``shinku-kagero ring.toml``: lifetime from the residual gas and the Touschek
effect (docs/kagero.md). With --setup, once for each file of magnet errors or knobs."""

from __future__ import annotations

import argparse
import copy
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

from ..result import no_window
from ..sad.runner import SadError
from .inputfile import read_input
from .lifetime import Lifetime, run
from .plots import NEAR
from .scatter import PROCESSES


def duration(t) -> str:
    """A time [s] as text, in s, min or h."""
    return f"{t:.3g} s" if t < 100 else f"{t / 60:.3g} min" if t < 100 * 60 else f"{t / 3600:.3g} h"


def report(r: Lifetime) -> str:
    """The text of report.txt."""
    o, a = r.ring.optics, r.ring.aperture
    out = [r.title, "", f"lifetime from the residual gas   {duration(r.lifetime)}"]
    if r._inputs():
        q = np.percentile(r.sample(), [2.5, 50, 97.5])
        out.append(f"  with the ranges of the input   {duration(q[1])}"
                   f"  (95 %: {duration(q[0])} to {duration(q[2])})")
    t = r.ring.touschek
    if t:
        out.append(f"Touschek lifetime                {duration(t.lifetime)}")
    if r.other:
        out.append(f"other lifetime, as given         {duration(r.other)}")
    if t or r.other:
        out.append(f"all together                     {duration(r.total)}")
    if r.measured:
        out += _measured(r)
    for what, head in (("process", "process"), ("section", "place"), ("gas", "gas")):
        out += ["", f"{head:32s} share   lifetime from it alone"]
        out += [f"  {k[:30]:30s} {100 * v / r.rate:5.1f} %  {duration(1 / v) if v > 0 else '-'}"
                for k, v in r.by(what).items()]
    if r._inputs():
        out += ["", "input varied alone               lifetime at the low / high end of its range"]
        out += [f"  {k[:30]:30s} {duration(x)} / {duration(y)}" for k, x, y in r.influence()]
    for e in r.entries:
        if e.scan:
            out += ["", f"{e.name}: assumed {e.value:.3g} Pa, tried with other values",
                    "  pressure [Pa]   lifetime   share of the losses here"]
            out += [f"  {p:10.3g}      {duration(t):10s} {100 * f:5.1f} %" for p, t, f in r.scan(e)]
    for e in r.entries:
        if e.logged:
            out += ["", f"{e.name}: {e.logged.file}, " + e.logged.text()[0], *e.logged.text()[1:]]
        if e.fit:
            out += _gauges(e)
    out += _places(r)
    d = r.ring.acceptance
    out += ["", f"aperture: 2 Jx {a.two_j[0]:.3g} m, 2 Jy {a.two_j[1]:.3g} m (modes 1 and 2 alone)",
            f"momentum acceptance: {100 * d.min():.2g} to {100 * d.max():.2g} %, mean "
            f"{100 * (d @ r.weight):.2g} %"]
    for m, name in ((1, "y (mode 2)"), (0, "x (mode 1)")):
        out.append(f"tightest places for {name}: s [m], twice the action [m], gap to the orbit [mm]")
        out += [f"  {q.s:10.3f}  {q.two_j[m]:9.3g}  {1e3 * q.half_gap[m]:7.2f}  {q.name}"
                for k, q in a.limits if k == m][:6]
    if a.jaws:
        out += ["collimators, each alone: s [m], twice the actions of modes 1 and 2 [m], "
                "gaps to the orbit in x and y [mm]"]
        out += [f"  {q.s:10.3f}  {q.two_j[0]:9.3g} {q.two_j[1]:9.3g}  " + " ".join(
            f"{1e3 * g:7.2f}" if np.isfinite(g) else "      -" for g in q.half_gap)
            + f"  {q.name}" for q in a.jaws]
    if t:
        out += _touschek(t, r.ring.dynamic, o)
    if r.thicker:
        out += ["other vertical emittances with the same momentum acceptance: [m], Touschek "
                "lifetime, all together"]
        out += [f"  {e:9.3g}  {duration(q.lifetime):9s} "
                f"{duration(1 / (1 / r.total - t.rate + q.rate))}" for e, q in r.thicker]
    out += ["", "Gas: linear motion around the closed orbit"
            + ("." if r.ring.dynamic else "; no dynamic aperture.")
            + ("" if t else " No Touschek effect."),
            "Ranges are 95 % ranges of the gas lifetime, varied independently."]
    return "\n".join(out) + "\n"


def _measured(r):
    out = ["", f"measured lifetime                {duration(r.measured)}: the losses are "
           f"{r.total / r.measured:.2f} times the calculated ones"]
    if r.measured < r.total:
        q = r.needed(r.measured)
        out.append("  pressure raised alone to explain it: " + ", ".join(
            f"{k} x {v:.3g}" for k, v in q.items() if v is not None))
    return out


def _gauges(e):
    f = e.fit
    q = np.quantile(f.ratio, [0.16, 0.5, 0.84])
    out = ["", f"{e.name}: calculated pressure brought to {len(f.s)} gauges",
           f"  measured / calculated reading: median {q[1]:.3g}, 68 % between {q[0]:.3g} and "
           f"{q[2]:.3g}"]
    out += [f"  left out, {k}: {len(v)}" for k, v in f.left.items()]
    c = f.check()
    if c:
        out.append(f"  a gauge expected from the others is right within x {c[0]:.2f} (68 %); "
                   f"without the calculation x {c[1]:.2f}")
    k = np.argsort(-np.abs(np.log(f.ratio / q[1])))[:5]
    out.append("  farthest from the median: " + ", ".join(
        f"{f.names[i]} ({f.s[i]:.0f} m) {f.ratio[i]:.3g}" for i in k))
    return out


def _places(r):
    o = r.ring.optics
    q = r.regions()
    ranges = q[0]["range"] is not None
    out = ["", "losses from the gas by place; density: share of the losses / share of the length",
           f"  {'':30s} {'length':>8s} {'share':>7s}{'   95 % range' if ranges else ''}"
           f" {'density':>8s} {'P mean':>9s} {'beta_x':>7s} {'beta_y':>7s}",
           f"  {'':30s} {'[m]':>8s} {'[%]':>7s}{'          [%]' if ranges else ''}"
           f" {'':8s} {'[Pa]':>9s} {'[m]':>7s} {'[m]':>7s}"]

    def row(name, length, share, spread, density, p, bx, by):
        z = "" if not ranges else f" {spread:>12s}"
        return (f"  {name[:30]:30s} {length:8.1f} {100 * share:7.1f}{z} {density:8.2f} {p:9.3g}"
                f" {bx:7.1f} {by:7.1f}")

    for d in q:
        z = "" if not ranges else "{:.1f} - {:.1f}".format(*(100 * v for v in d["range"]))
        out.append(row(d["name"], d["length"], d["share"], z, d["density"], d["pressure"],
                       *d["beta"]))
    out.append(row("ring", o.circumference, 1.0, "", 1.0,
                   sum(e.total() for e in r.entries) @ r.weight, *(r.weight @ o.beta)))
    m = r.map(o.circumference / NEAR)
    out += ["", f"places with the largest losses, in pieces of {m[0, 1]:.3g} m: s [m], share"]
    out += [f"  {a:9.1f} to {b:9.1f}  {100 * y:5.1f} %  {_inside(r, a, b)}"
            for a, b, y in m[np.argsort(-m[:, 2])[:8]]]
    return out


def _inside(r, a, b):
    """The element with the largest losses between a and b."""
    o = r.ring.optics
    if o.table is None:
        return ""
    y = r.local.sum((0, 1, 2)) * r.weight * ((o.s >= a) & (o.s < b))
    i = np.clip(np.searchsorted(o.table.s, o.s, side="right") - 1, 0, len(o.table.name) - 1)
    k = np.argmax(np.bincount(i, y, len(o.table.name)))
    return f"most in {o.table.name[k]}"


def _touschek(t, dyn, o):
    x, y, z = (t.beam.sigma[:, k] for k in (0, 2, 4))
    out = ["", f"Touschek: {t.particles:.3g} particles in a bunch, mean rms sizes {1e6 * x.mean():.3g}"
           f" x {1e6 * y.mean():.3g} um, bunch length {1e3 * z.mean():.3g} mm"]
    if t.s is None:
        return out + ["  momentum acceptance from the linear motion (no [tracking])"]
    q = [f"{100 * v.min():.2g} to {100 * v.max():.2g} %, median {100 * np.median(v):.2g} %"
         for v in (t.low, t.high)]
    out += [f"  acceptance from {t.turns} turns at {len(t.s)} places: loss {q[0]}; gain {q[1]}",
            f"  spread between the places: {100 * t.error / t.rate:.1f} % of the rate"]
    if t.linear is not None:
        out.append(f"  linear motion there gives {100 * np.median(t.linear):.2g} % (median)")
    top = np.mean(np.r_[t.low, t.high] >= 0.999 * t.highest)
    if top > 0:
        out.append(f"  {100 * top:.0f} % of them survive the largest change tried, "
                   f"{100 * t.highest:.2g} %: raise [tracking] highest")
    if dyn:
        out += ["dynamic aperture at s = 0: twice the actions of modes 1 and 2 [m], amplitude / linear"]
        out += [f"  {a[0]**2:9.3g} {a[1]**2:9.3g}  {f:5.2f}" for a, f in zip(dyn.a, dyn.ratio)]
        if dyn.ratio.min() < 0.9:
            out.append("  smaller than the linear one: the gas lifetime is too long (two_jx, two_jy)")
    return out


def _table(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([[f"{v:.8g}" if isinstance(v, float) else v for v in q] for q in rows])


def write(r: Lifetime, out, figures=True):
    """Report, tables and figures into the folder out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(report(r), encoding="utf-8")
    o = r.ring.optics
    p = {g: sum(e.gases.get(g, 0) for e in r.entries) for g in r.gases}
    y = r.local.sum((0, 1)) / o.circumference
    _table(out / "places.csv",
           ["s_m", "beta_x_m", "beta_y_m", "x_m", "y_m", "momentum_acceptance",
            *[f"p_{g}_Pa" for g in r.gases], *[f"loss_{k}_per_s_m" for k in PROCESSES]],
           np.column_stack([o.s, o.beta, o.orbit[:, 0], o.orbit[:, 2], r.ring.acceptance,
                            *p.values(), *y]).tolist())
    _table(out / "breakdown.csv", ["kind", "name", "loss_per_s", "share"],
           [[k, n, v, v / r.rate] for k in ("process", "section", "gas", "entry")
            for n, v in r.by(k).items()])
    _table(out / "aperture.csv", ["mode", "s_m", "name", "two_J1_m", "two_J2_m", "gap_x_m", "gap_y_m"],
           [[m + 1, q.s, q.name, *q.two_j, *q.half_gap] for m, q in r.ring.aperture.limits])
    _table(out / "regions.csv", ["name", "length_m", "share", "share_low", "share_high", "density",
                                 "p_mean_Pa", "beta_x_m", "beta_y_m"],
           [[d["name"], d["length"], float(d["share"]), *map(float, d["range"] or ("nan", "nan")),
             float(d["density"]), d["pressure"], *d["beta"]] for d in r.regions()])
    _table(out / "map.csv", ["from_m", "to_m", "share"], r.map(o.circumference / NEAR).tolist())
    if r.ring.aperture.jaws:
        _table(out / "collimators.csv", ["name", "s_m", "two_J1_m", "two_J2_m", "gap_x_m", "gap_y_m"],
               [[q.name, q.s, *q.two_j, *q.half_gap] for q in r.ring.aperture.jaws])
    if r.thicker:
        _table(out / "emittance.csv", ["emittance_y_m", "touschek_lifetime_s"],
               [[float(e), q.lifetime] for e, q in r.thicker])
    scans = [[e.name, *q] for e in r.entries for q in r.scan(e)]
    if scans:
        _table(out / "scan.csv", ["pressure", "value_Pa", "lifetime_s", "share"], scans)
    fits = [[e.name, *q] for e in r.entries if e.fit for q in zip(
        e.fit.names, e.fit.s.tolist(), e.fit.measured.tolist(), e.fit.calculated.tolist(),
        e.fit.ratio.tolist())]
    if fits:
        _table(out / "gauges.csv", ["pressure", "gauge", "s_m", "measured_Pa", "calculated_Pa",
                                    "ratio"], fits)
    for i, e in enumerate(e for e in r.entries if e.logged):
        e.logged.write(out / f"measured{'_' + str(i + 1) if i else ''}.csv")
    t, dyn = r.ring.touschek, r.ring.dynamic
    if t and t.s is not None:
        _table(out / "momentum.csv", ["s_m", "largest_loss", "largest_gain", "linear"],
               np.column_stack([t.s, t.low, t.high, t.linear]).tolist())
    if dyn:
        _table(out / "dynamic.csv", ["two_J1_m", "two_J2_m", "amplitude_over_linear"],
               np.column_stack([dyn.a**2, dyn.ratio]).tolist())
    if figures:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("shinku-kagero: no figures: they need matplotlib", file=sys.stderr)
            return
        from .plots import figures as draw
        draw(r, out)


def several(d, files, folder, out, say) -> list:
    """The same input with each file of FFS commands in place of [lattice] setup: one folder with
    results for each, and setups.csv. Returns rows (name, ``Lifetime`` or the error text)."""
    names = [Path(f).stem for f in files]
    if len(set(names)) < len(names):
        raise ValueError("--setup: two files have the same name")
    rows = []
    for name, f in zip(names, files):
        q = copy.deepcopy(d)
        q["lattice"]["setup"] = str(Path(f).resolve())
        say(f"{name}:")
        try:
            r = run(q, folder, say)
            write(r, Path(out) / name, d["output"]["figures"])
        except SadError as e:
            r = str(e).splitlines()[0]
            say(f"  failed: {r}")
        rows.append((name, r))
    good = [(n, r) for n, r in rows if isinstance(r, Lifetime)]
    Path(out).mkdir(parents=True, exist_ok=True)
    _table(Path(out) / "setups.csv", ["setup", "gas_lifetime_s", "touschek_lifetime_s", "total_s",
                                      "two_J1_m", "two_J2_m", "emittance_1_m", "emittance_2_m"],
           [[n, r.lifetime, r.ring.touschek.lifetime if r.ring.touschek else "", r.total,
             *r.ring.aperture.two_j, *(r.ring.optics.ring.get(k, "") for k in ("e1", "e2"))]
            for n, r in good])
    return rows


def compared(rows) -> str:
    """A table of the lifetimes with several setups. rows: [(name, ``Lifetime`` or
    the message why there is none)]."""
    out = [f"{'setup':30s} {'gas':>10s} {'Touschek':>10s} {'together':>10s}"]
    good = [(n, r) for n, r in rows if isinstance(r, Lifetime)]
    for n, r in rows:
        if not isinstance(r, Lifetime):
            out.append(f"{n[:30]:30s} {r}")
            continue
        t = r.ring.touschek
        out.append(f"{n[:30]:30s} {duration(r.lifetime):>10s} "
                   f"{duration(t.lifetime) if t else '-':>10s} {duration(r.total):>10s}")
    if len(good) > 1:
        v = np.array([[r.lifetime, r.ring.touschek.lifetime if r.ring.touschek else np.nan, r.total]
                      for _, r in good])
        for name, f in (("shortest", np.min), ("median", np.median), ("longest", np.max)):
            out.append(f"{name:30s} " + " ".join(
                f"{duration(f(c)) if np.all(np.isfinite(c)) else '-':>10s}" for c in v.T))
    return "\n".join(out)


def main(argv=None) -> int:
    """The command ``shinku-kagero``."""
    p = argparse.ArgumentParser(prog="shinku-kagero", description=__doc__)
    p.add_argument("input", help="input file (TOML), see docs/kagero.md")
    p.add_argument("-o", "--out", help="folder for the results")
    p.add_argument("--setup", nargs="+", metavar="FILE", help="files of FFS commands, e.g. from "
                   "shinku-errors; each takes the place of [lattice] setup")
    a = p.parse_args(argv)
    path = Path(a.input)
    no_window()
    try:
        d = read_input(path)
        out = Path(a.out) if a.out else path.parent / d["output"].get("folder", path.stem + "_out")

        def say(t):
            print(t, file=sys.stderr)

        if a.setup:
            rows = several(d, a.setup, path.parent, out, say)
            shutil.copy(path, out / "input.toml")
            print(compared(rows))
            print(f"results in {out}")
            return 0 if all(isinstance(r, Lifetime) for _, r in rows) else 1
        r = run(d, path.parent, say)
        write(r, out, d["output"]["figures"])
        shutil.copy(path, out / "input.toml")
    except (OSError, SadError, ValueError) as e:
        print(f"shinku-kagero: {e}", file=sys.stderr)
        return 1
    print(report(r))
    print(f"results in {out}")
    return 0
