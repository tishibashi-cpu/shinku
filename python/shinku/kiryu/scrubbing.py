"""Cleaning of the wall by the beam over several periods of operation: pressure rise per ampere
against beam dose, which gauges keep the mean from falling, and rises after stops."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gauges import Readings, Scrubbing, fit_scrubbing, read_readings


def _mean(p, current, base):
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (p - base) / current[:, None]
        n = np.isfinite(v).sum(axis=0)
        return np.where(n > 0, np.nansum(v, axis=0) / np.maximum(n, 1), np.nan)


def _middle(p, current, base):
    """Median of the rise per ampere of each gauge."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian((p - base) / current[:, None], axis=0)


@dataclass
class Restart:
    """What followed a stop of the beam. A getter that was activated in the stop, or a gauge that
    was switched on again, gives gas for a short while; a section that was opened needs a
    much larger dose to come back."""

    time: np.datetime64
    hours: float               # length of the stop
    names: list                # gauges that rose
    before: np.ndarray         # [Pa/A] of these gauges in the last dose before the stop
    after: np.ndarray          # just after it
    later: np.ndarray          # and some dose later

    @property
    def back(self) -> float:
        """Share of the gauges that lost most of the rise by then."""
        return float(np.mean(self.later - self.before < 0.35 * (self.after - self.before)))


@dataclass
class Period:
    """Rise per ampere in one period of operation."""

    name: str
    names: list
    total: float               # beam dose of the period [A h]
    dose: float                # where its mean point lies in it [A h]
    current: float             # mean of the times used [A]
    rise: np.ndarray           # [Pa/A] per gauge, mean over time; nan: never above the base
    restarts: list = field(default_factory=list)
    near_stops: float = 0.0    # share of the mean of all gauges that came from the times left out


def since_stop(r: Readings, hours=6.0, beam=0.05):
    """Beam dose since the last stop of at least this many hours [A h] (nan without beam), and
    the indices at which the beam came back. The start of the readings counts as one."""
    cur = np.nan_to_num(r.current)
    on = np.nonzero(cur > beam)[0]
    if len(on) == 0:
        raise ValueError("no beam in these readings")
    off = np.diff(on) - 1  # number of intervening samples without beam
    first = np.r_[0, 1 + np.flatnonzero((off > 0) & (off * r.step >= hours * 60))]
    dose = r.dose()
    out = np.full(len(cur), np.nan)
    out[on] = dose[on] - dose[on[first[np.searchsorted(first, np.arange(len(on)), "right") - 1]]]
    return out, on[first]


def restarts(r: Readings, base=0.0, hours=6.0, factor=2.0, fraction=0.4, after=(1.0, 6.0),
             later=(25.0, 60.0), least=0.1) -> list[Restart]:
    """Stops after which gauges stood ``factor`` times higher than before. after, later: ranges
    of beam dose [A h] since the stop; before: the same length as the end of ``after`` ahead of
    it. least: gauges below this part of the median of all gauges before the stop are left
    out: one that showed its lower limit may only have started to discharge. A stop that
    follows another one within ``after`` is taken as the same."""
    since, back = since_stop(r, hours)
    dose = r.dose()
    cur = np.nan_to_num(r.current)
    good = np.nonzero(cur > fraction * np.maximum.accumulate(cur))[0]
    out, last = [], -np.inf
    for i in back[1:]:
        if dose[i] - last < after[1]:
            continue
        x = dose[good] - dose[i]
        sets = [good[(x >= -after[1]) & (good < i)], good[(x >= after[0]) & (x < after[1])],
                good[(x >= later[0]) & (x < later[1])]]
        if min(len(q) for q in sets) * r.step < 20:
            continue
        v = [_middle(r.pressure[q], cur[q], base) for q in sets]
        floor = least * np.nanmedian(v[1])
        with np.errstate(invalid="ignore"):
            up = np.nonzero((v[0] > floor) & (v[1] > factor * v[0]))[0]
        if len(up):
            last = dose[i]
            j = np.nonzero(cur[:i] > 0.05)[0]
            out.append(Restart(r.time[i], float((i - j[-1] - 1) * r.step / 60),
                               [r.names[g] for g in up], *(q[up] for q in v)))
    return out


def period(r: Readings, name="", base=0.0, factor=1.0, fraction=0.4, skip=0.0, hours=6.0,
           current=None) -> Period:
    """Mean over time of factor (P - base) / I for each gauge, while the current is above this
    fraction of the highest one so far. base [Pa]: what the gauges show without beam, often their
    lower limit; factor: from the gauge to the beam. skip: leave out this beam dose [A h] after
    every stop of at least ``hours``. current: (from, to) [A], to compare periods at one current."""
    since, _ = since_stop(r, hours)
    cur = np.nan_to_num(r.current)
    top = np.maximum.accumulate(cur)
    m = np.isfinite(since) & (cur > fraction * top)
    if current is not None:
        m &= (cur >= current[0]) & (cur < current[1])
    k = m & (since >= skip)
    if not k.any():
        raise ValueError(f"{name or 'period'}: no times left; a smaller skip or a wider current")
    alive = np.nanmax(np.where(np.isfinite(r.pressure), r.pressure, -np.inf), axis=0) > base
    rise = factor * np.where(alive, _mean(r.pressure[k], cur[k], base), np.nan)
    dose = r.dose()
    whole = factor * np.where(alive, _mean(r.pressure[m], cur[m], base), np.nan)
    near = 1 - np.nanmean(rise) / np.nanmean(whole) if skip > 0 else 0.0
    return Period(name, list(r.names), float(dose[-1]), float(dose[k].mean()),
                  float(cur[k].mean()), rise, restarts(r, base, hours, fraction=fraction),
                  float(near))


@dataclass
class History:
    """Periods one after the other. rise: periods x gauges [Pa/A]."""

    periods: list
    names: list
    dose: np.ndarray           # total dose at the mean point of each period [A h]
    rise: np.ndarray

    def mean(self, without=()) -> np.ndarray:
        """Mean over the gauges, as in the usual dP/dI of a ring."""
        k = ~np.isin(self.names, list(without))
        return np.array([np.nanmean(q[k]) for q in self.rise])

    def median(self, without=()) -> np.ndarray:
        """Median over the gauges for each period [Pa/A]. without: names of gauges left out."""
        k = ~np.isin(self.names, list(without))
        return np.array([np.nanmedian(q[k]) for q in self.rise])

    def _index(self, periods):
        every = [p.name for p in self.periods]
        if periods is None:
            return np.arange(len(every))
        bad = [p for p in periods if p not in every]
        if bad:
            raise ValueError(f"there is no period {', '.join(bad)}")
        return np.array([every.index(p) for p in periods])

    def slope(self, periods=None, without=()) -> Scrubbing:
        """mean = c dose^(-alpha) through these periods (default: all)."""
        i = self._index(periods)
        return fit_scrubbing(self.dose[i], self.mean(without)[i])

    def excess(self, reference, alpha=None) -> np.ndarray:
        """Rise of each gauge above its own power law, periods x gauges [Pa/A]. The law has the
        exponent alpha (default: of the mean in the reference periods) and goes through the
        gauge's own reference periods. nan: a gauge that they do not have."""
        i = self._index(reference)
        if alpha is None:
            alpha = self.slope(reference).alpha
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.log(np.where(self.rise[i] > 0, self.rise[i], np.nan)) \
                + alpha * np.log(self.dose[i])[:, None]
            n = np.isfinite(q).sum(axis=0)
            level = np.where(n > 0, np.nansum(q, axis=0) / np.maximum(n, 1), np.nan)
        return self.rise - np.exp(level) * self.dose[:, None] ** -alpha

    def holding_up(self, reference, periods=None, share=0.03) -> list:
        """Gauges that keep the mean high in the periods after the reference ones: those whose
        excess (or, for a gauge that was not there before, whose rise) is this share of the sum
        of all gauges in at least one of them. [(name, largest share, its period)], largest first."""
        i = self._index(periods) if periods is not None else \
            np.arange(self._index(reference).max() + 1, len(self.periods))
        e = self.excess(reference)
        e = np.where(np.isfinite(e), e, self.rise)[i]
        part = np.nan_to_num(e / np.nansum(self.rise[i], axis=1)[:, None])
        top = part.argmax(axis=0)
        found = [(n, float(part[t, g]), self.periods[i[t]].name)
                 for g, (n, t) in enumerate(zip(self.names, top)) if part[t, g] > share]
        return sorted(found, key=lambda q: -q[1])


def history(periods, start=0.0) -> History:
    """periods: ``period`` of each table, in the order of time. start: dose before them [A h]."""
    names = list(dict.fromkeys(n for p in periods for n in p.names))
    at = {n: i for i, n in enumerate(names)}
    rise = np.full((len(periods), len(names)), np.nan)
    dose, sofar = [], start
    for q, p in zip(rise, periods):
        q[[at[n] for n in p.names]] = p.rise
        dose.append(sofar + p.dose)
        sofar += p.total
    return History(list(periods), names, np.array(dose), rise)


# ---- command ----

def main(argv) -> int:
    """The command ``shinku-kiryu scrubbing``."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="shinku-kiryu scrubbing", description="Pressure rise per "
                                 "ampere against beam dose over several periods, see "
                                 "docs/gauges.md.")
    ap.add_argument("tables", nargs="+", help="[name=]table, one for each period, in order of time")
    ap.add_argument("-o", "--output", default="scrubbing", help="folder for the results")
    ap.add_argument("--base", type=float, default=0.0, help="reading without beam [Pa]")
    ap.add_argument("--factor", type=float, default=1.0, help="from the gauge to the beam")
    ap.add_argument("--fraction", type=float, default=0.4, help="use currents above this fraction "
                    "of the highest one so far")
    ap.add_argument("--skip", type=float, default=0.0, help="leave out this dose after stops [A h]")
    ap.add_argument("--stop", type=float, default=6.0, help="length of what counts as a stop [h]")
    ap.add_argument("--at", help="only currents FROM,TO [A]")
    ap.add_argument("--start", type=float, default=0.0, help="dose before the first table [A h]")
    ap.add_argument("--reference", type=int, help="number of first periods that show how the wall "
                    "used to clean up (default: half of them, at least 3)")
    ap.add_argument("--share", type=float, default=0.03, help="gauges that make this share of the "
                    "sum by their excess are named")
    ap.add_argument("--current", default="current", help="column of the beam current")
    ap.add_argument("--current-unit", default="A", choices=("A", "mA"))
    ap.add_argument("--columns", help="regular expression for the columns of the gauges")
    a = ap.parse_args(argv)
    try:
        at = tuple(float(x) for x in a.at.split(",")) if a.at else None
        if at is not None and len(at) != 2:
            raise ValueError("--at: two currents, FROM,TO")
        found = []
        for t in a.tables:
            name, _, path = t.rpartition("=")
            r = read_readings(path, a.base, current=a.current, current_unit=a.current_unit,
                              columns=a.columns)
            found.append(period(r, name or Path(path).stem, a.base, a.factor, a.fraction, a.skip,
                                a.stop, at))
        h = history(found, a.start)
        text, held = _report(h, a)
    except (OSError, ValueError, ImportError) as e:
        print(f"shinku-kiryu: {e}", file=sys.stderr)
        return 1
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    with open(out / "rise.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["gauge", *(p.name for p in h.periods)])
        w.writerow(["dose_Ah", *(f"{x:.6g}" for x in h.dose)])
        w.writerows([n, *("" if np.isnan(v) else f"{v:.4g}" for v in q)]
                    for n, q in zip(h.names, h.rise.T))
    print(text)
    try:
        import matplotlib
        matplotlib.use("Agg")
        from . import plots
    except ImportError:
        print("no figure: it needs matplotlib", file=sys.stderr)
    else:
        plots.plot_scrubbing(h, held).figure.savefig(out / "scrubbing.png", dpi=160)
    print(f"\nwrote {out}/")
    return 0


def _report(h, a):
    n = len(h.periods)
    first = a.reference or max(3, n // 2)
    every = [p.name for p in h.periods]
    held = h.holding_up(every[:first], share=a.share) if 3 <= first < n else []
    out = "without" if held else ""
    mean, rest = h.mean(), h.mean([q[0] for q in held])
    lines = [f"{'period':14} {'dose A h':>9} {'mean A':>7} {'dP/dI mean':>11} {'median':>9}"
             + (f" {'without':>9}" if held else "")]
    for p, d, x, y, z in zip(h.periods, h.dose, mean, h.median(), rest):
        lines.append(f"{p.name:14} {d:9.0f} {p.current:7.2f} {x:11.3g} {y:9.3g}"
                     + (f" {z:9.3g}" if held else "")
                     + (f"   {100 * p.near_stops:.0f}% came from the {a.skip:g} A h after stops"
                        if a.skip else ""))
    if n >= 3:
        lines += ["", "mean = c dose^(-alpha)"]
        for k, s in ([(every[:first], "first"), (every[first - 1:], "later")]
                     if first < n else [(every, "all")]):
            if len(k) >= 3:
                f, g = h.slope(k), h.slope(k, [q[0] for q in held])
                lines.append(f"  {k[0]} to {k[-1]}: alpha {f.alpha:.2f}"
                             + (f", {out} the gauges below {g.alpha:.2f}" if held else ""))
    if held:
        lines += ["", f"gauges above their own earlier slope by more than {100 * a.share:g}% of the sum",
                  "  gauge              share of the sum  in"]
        lines += [f"  {q:18} {100 * x:15.0f}%  {p}" for q, x, p in held]
    rows = [(p.name, q) for p in h.periods for q in p.restarts if len(q.names) >= 3]
    if rows:
        lines += ["", "rises after stops (3 gauges or more)",
                  "  period         beam back         stop h  gauges  back again  times  largest"]
        for name, q in rows:
            j = np.argsort(-q.after)[:3]
            ratio = np.median(q.after / q.before)
            lines.append(f"  {name:14} {str(q.time)[:16]} {q.hours:7.0f} {len(q.names):7d} "
                         f"{100 * q.back:10.0f}% {ratio:6.1f}  "
                         + ", ".join(q.names[i] for i in j))
    return "\n".join(lines), [q[0] for q in held]
