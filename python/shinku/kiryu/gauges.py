"""Readings of vacuum gauges along a ring against beam current and time (docs/gauges.md):
gauges at their lower limit, the pressure that falls when the beam goes, the parts from
photons and from heating, places that behave differently from the rest, and the comparison
with a calculation."""

from __future__ import annotations

import csv
import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .thermal import CurrentFit, fit_current


@dataclass
class Readings:
    """Gauges at equal time steps. Missing values are nan."""

    time: np.ndarray           # datetime64[s]
    current: np.ndarray        # [A]
    names: list
    pressure: np.ndarray       # (times, gauges) [Pa]
    limit: float = 0.0         # lower limit of the gauges [Pa]; a gauge that does not
    #                            discharge also shows it, whatever the pressure is

    @property
    def step(self) -> float:
        """[min]"""
        return float((self.time[1] - self.time[0]) / np.timedelta64(1, "s")) / 60

    def select(self, names) -> "Readings":
        """Only these gauges: a list, or a regular expression for the whole name."""
        if isinstance(names, str):
            k = [i for i, n in enumerate(self.names) if re.fullmatch(names, n)]
        else:
            k = [self.names.index(n) for n in names]
        if not k:
            raise ValueError("no gauge has such a name")
        return replace(self, names=[self.names[i] for i in k], pressure=self.pressure[:, k])

    def between(self, start=None, end=None) -> "Readings":
        """The readings from ``start`` until before ``end`` (dates as text or numpy; None: open)."""
        m = np.ones(len(self.time), dtype=bool)
        if start is not None:
            m &= self.time >= np.datetime64(start, "s")
        if end is not None:
            m &= self.time < np.datetime64(end, "s")
        if m.sum() < 2:
            raise ValueError("no readings in this time")
        return replace(self, time=self.time[m], current=self.current[m], pressure=self.pressure[m])

    def at_limit(self) -> np.ndarray:
        """Where a gauge shows its lower limit (within 2 %)."""
        return self.pressure <= 1.02 * self.limit

    def dose(self) -> np.ndarray:
        """Integrated current since the first time [A h]."""
        return np.cumsum(np.nan_to_num(self.current)) * self.step / 60

    def steady(self, minutes=10, change=0.02, minimum=0.08) -> np.ndarray:
        """Times with a beam whose current changed by less than this fraction."""
        n = max(2, int(round(minutes / self.step)))
        w = np.lib.stride_tricks.sliding_window_view(self.current, n)
        d = np.full(len(self.current), np.nan)
        d[n - 1:] = w.max(axis=1) - w.min(axis=1)
        with np.errstate(invalid="ignore"):
            return (d < change * np.maximum(self.current, 0.2)) & (self.current > minimum)


def readings(time, current, pressure: dict, limit=0.0, step=None) -> Readings:
    """From series as they come: sorted, on equal steps [min] (default: the usual distance),
    each reading at the step nearest to it. current [A], pressure {gauge: [Pa]}."""
    t = np.asarray(time, dtype="datetime64[s]").astype(np.int64)
    if step is None:
        d = np.diff(np.unique(t))
        step = float(np.median(d)) / 60 if len(d) else 0.0
    h = int(round(60 * step))
    if h < 1 or len(t) < 2:
        raise ValueError("at least two times are needed")
    start = t.min()
    k = np.rint((t - start) / h).astype(np.int64)
    if k.max() > 50_000_000:
        raise ValueError("too many time steps; give a longer step")
    _, last = np.unique(k[::-1], return_index=True)        # the last one of a step counts
    last = len(k) - 1 - last
    n = k.max() + 1
    if n < 2:
        raise ValueError("at least two distinct time steps are needed after rounding")
    cur = np.full(n, np.nan)
    cur[k[last]] = np.asarray(current, dtype=float)[last]
    p = np.full((n, len(pressure)), np.nan, dtype=np.float32)
    for i, v in enumerate(pressure.values()):
        p[k[last], i] = np.asarray(v, dtype=float)[last]
    return Readings((start + h * np.arange(n)).astype("datetime64[s]"), cur, list(pressure), p, limit)


def _table(path, time):
    """Names of the columns, and a function that reads one of them."""
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ValueError(f"{path}: Parquet needs pyarrow (pip install pyarrow)") from None
        tab = pq.ParquetFile(path)
        head = tab.schema_arrow.names

        def col(n):
            return tab.read(columns=[n]).column(n).to_numpy()
    else:
        with open(path, newline="", encoding="utf-8") as fh:
            rows = csv.reader(q for q in fh if not q.startswith("#"))
            head = [q.strip() for q in next(rows)]
            body = list(zip(*(r for r in rows if len(r) == len(head))))
        if not body:
            raise ValueError(f"{path}: no rows of data")

        def number(x):
            try:
                return float(x)
            except ValueError:
                return np.nan

        def col(n):
            c = body[head.index(n)]
            return np.array(c) if n == time else np.array([number(x) for x in c])
    return head, col


def read_readings(path, limit=0.0, time="time", current="current", current_unit="A",
                  columns=None, step=None, start=None, end=None) -> Readings:
    """A table with a column of times (as 2024-05-01 12:30), one of currents and one for each
    gauge [Pa]; CSV, or Parquet if pyarrow is installed. columns: a regular expression for the
    gauges; its first group, if it has one, becomes the name. Other columns are left out.
    start, end: read only this time."""
    factor = {"A": 1.0, "mA": 1e-3}
    if current_unit not in factor:
        raise ValueError("current_unit is A or mA")
    head, col = _table(path, time)
    for n in (time, current):
        if n not in head:
            raise ValueError(f"{path}: there is no column {n!r}; it has {', '.join(head[:8])}...")
    t = np.asarray(col(time), dtype="datetime64[s]")
    keep = np.ones(len(t), dtype=bool)
    if start is not None:
        keep &= t >= np.datetime64(start, "s")
    if end is not None:
        keep &= t < np.datetime64(end, "s")
    if not keep.any():
        raise ValueError(f"{path}: no readings in this time; it has {t.min()} to {t.max()}")
    use = {}
    for n in head:
        if n in (time, current):
            continue
        m = re.fullmatch(columns, n) if columns else True
        if m:
            name = m[1] if columns and m.re.groups else n
            if name in use:
                raise ValueError(f"{path}: two columns for the gauge {name}")
            use[name] = np.asarray(col(n), dtype=float)[keep]
    if not use:
        raise ValueError(f"{path}: no column of a gauge")
    return readings(t[keep], factor[current_unit] * np.asarray(col(current), dtype=float)[keep], use,
                    limit, step)


# ---- one reading for each gauge ----

@dataclass
class AtCurrent:
    """The readings while the current was in a range: one value for each gauge."""

    file: str
    names: list
    pressure: np.ndarray       # median [Pa]
    low: np.ndarray            # 16 % of the time [Pa]
    high: np.ndarray           # 84 %
    count: np.ndarray          # readings of each gauge
    span: tuple                # wanted current [A]
    current: float             # median [A]
    minutes: float
    days: int                  # with such readings
    first: np.datetime64
    last: np.datetime64
    steady: float              # part of the time with a steady current
    other: tuple = None        # current of the other beam: 16, 50, 84 % of the time [A]

    def rows(self) -> list:
        """As a table with one line for each gauge holds them."""
        return [{"gauge": n, "p_Pa": p} for n, p in zip(self.names, self.pressure.tolist())]

    def text(self) -> list:
        """The lines of the report."""
        ok = (self.low > 0) & np.isfinite(self.high)
        f = np.sqrt(self.high[ok] / self.low[ok])
        name = [n for n, k in zip(self.names, ok) if k]
        out = [f"readings at {self.span[0]:g} to {self.span[1]:g} A (median {self.current:.4g} A), "
               f"{str(self.first).replace('T', ' ')[:16]} to {str(self.last).replace('T', ' ')[:16]}:",
               f"  {self.minutes:.0f} min on {self.days} days, {100 * self.steady:.0f} % of it with a "
               "steady current (2 % in 10 min)"]
        if self.other:
            lo, mid, hi = (q if abs(q) >= 5e-4 else 0.0 for q in self.other)
            out.append(f"  the other beam: median {mid:.3g} A, {lo:.3g} to {hi:.3g} A in 68 % of the "
                       "time")
        if len(f):
            k = [i for i in np.argsort(-f)[:4] if f[i] > 1.02]
            out.append(f"  one gauge varies by x {np.median(f):.2f} (68 % of the time, median of the "
                       "gauges)" + (", most: " if k else "")
                       + ", ".join(f"{name[i]} x {f[i]:.2f}" for i in k))
        if self.minutes < 30:
            out.append("  less than half an hour: a wider range of the current would be safer")
        return out

    def write(self, path):
        """A table that can be used in place of the logged readings."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["gauge", "p_Pa", "p_low_Pa", "p_high_Pa", "readings"])
            w.writerows([n, *(f"{v:.6g}" for v in q), int(c)] for n, *q, c in zip(
                self.names, self.pressure, self.low, self.high, self.count))


def at_current(r: Readings, low, high, steady=False, file="", other=None, other_span=None,
               wait=0.0) -> AtCurrent:
    """Median of each gauge over the times with a current from low to high [A]. steady: only
    where the current changed by less than 2 % in the ten minutes before. other: current of the
    other beam [A] at the same times; with other_span only where it was in this range, and had
    been for ``wait`` minutes. A range from 0 also takes the small negative values of a monitor."""
    with np.errstate(invalid="ignore"):
        m = (r.current >= low) & (r.current <= high)
        if other_span is not None:
            a, b = other_span
            ok = (other <= b) & ((other >= a) | (a == 0))
            w = int(np.ceil(wait / r.step - 1e-9))
            bad = np.concatenate([[0], np.cumsum(~ok)])
            ok &= bad[1:] == bad[np.maximum(np.arange(len(ok)) - w, 0)]
            ok[:w] = False
            if m.any() and not (m & ok).any():
                q = other[m][np.isfinite(other[m])]
                has = f"it has {q.min():.4g} to {q.max():.4g} A" if len(q) else "it is not logged then"
                raise ValueError(
                    f"{file or 'readings'}: at {low:g} to {high:g} A the other beam is never at {a:g} "
                    f"to {b:g} A{f' for {wait:g} minutes' if wait else ''}; {has}")
            m &= ok
    calm = r.steady(minimum=0.0)
    part = float(calm[m].mean()) if m.any() else 0.0
    if steady:
        m &= calm
    if not m.any():
        top = np.nanmax(r.current) if np.isfinite(r.current).any() else np.nan
        raise ValueError(f"{file or 'readings'}: no time with {low:g} to {high:g} A"
                         f"{' and a steady current' if steady else ''}; the highest current is "
                         f"{top:.4g} A")
    p = np.where(r.pressure[m] > 0, r.pressure[m], np.nan).astype(float)
    k = np.isfinite(p).any(axis=0)
    t = r.time[m]
    lo, mid, hi = _quantile(p[:, k], [16, 50, 84])
    beside = None
    if other is not None and np.isfinite(other[m]).any():
        beside = tuple(np.nanpercentile(other[m], [16, 50, 84]).tolist())
    return AtCurrent(str(file), [n for n, u in zip(r.names, k) if u], mid, lo, hi,
                     np.isfinite(p[:, k]).sum(axis=0), (low, high), float(np.median(r.current[m])),
                     float(m.sum() * r.step), len(np.unique(t.astype("datetime64[D]"))),
                     t[0], t[-1], 1.0 if steady else part, beside)


# in an input file: which part of a logged table is meant
SERIES = ("columns", "current", "period", "current_unit", "current_column", "time_column", "steady",
          "leave_out", "other")
OTHER = ("file", "current", "current_unit", "current_column", "time_column", "wait")


def check_series(row, where):
    """Checks such entries of an input file, beside ``file``; raises ``InputError``."""
    from datetime import date

    from ..inputfile import InputError, _number, _pair, only
    if not isinstance(row.get("file"), str):
        raise InputError(f"{where}: file is missing")
    if "current" not in row:
        raise InputError(f"{where}: a table of readings against time needs current = [from, to] [A]")
    _pair(row["current"], f"{where} current")
    if row.get("current_unit", "A") not in ("A", "mA"):
        raise InputError(f'{where}: current_unit is "A" or "mA"')
    if not isinstance(row.get("steady", False), bool):
        raise InputError(f"{where}: steady is true or false")
    if not isinstance(row.get("leave_out", []), list) or \
            not all(isinstance(v, str) for v in row.get("leave_out", [])):
        raise InputError(f"{where}: leave_out is a list of names of gauges")
    for k in ("columns", "current_column", "time_column"):
        if not isinstance(row.get(k, ""), str):
            raise InputError(f"{where}: {k} is a text")
    try:
        re.compile(row.get("columns", ""))
    except re.error as e:
        raise InputError(f"{where}: columns: {e}") from None
    if "other" in row:
        q, w = row["other"], f"{where} other"
        if not isinstance(q, dict):
            raise InputError(f"{w}: a table {{ file = ..., current = [from, to] }}")
        only(q, OTHER, w)
        if "file" not in q and "current_column" not in q:
            raise InputError(f"{w}: file, or current_column for a column of the same table")
        if "current" in q:
            _pair(q["current"], f"{w} current")
        if q.get("current_unit", "A") not in ("A", "mA"):
            raise InputError(f'{w}: current_unit is "A" or "mA"')
        if not (_number(q.get("wait", 0)) and q.get("wait", 0) >= 0):
            raise InputError(f"{w}: wait is a number of minutes")
        if "wait" in q and "current" not in q:
            raise InputError(f"{w}: wait goes with current")
        for k in ("file", "current_column", "time_column"):
            if not isinstance(q.get(k, ""), str):
                raise InputError(f"{w}: {k} is a text")
    if "period" in row:
        q = row["period"]
        if not (isinstance(q, list) and len(q) == 2 and all(isinstance(v, (str, date)) for v in q)):
            raise InputError(f"{where}: period is two dates [from, to]")
        try:
            a, b = _period(q)
        except ValueError:
            raise InputError(f"{where}: period is two dates such as 2030-03-01") from None
        if not a < b:
            raise InputError(f"{where}: the earlier date of period comes first")


def _period(q):
    """Start and end; a day without a time counts to its end."""
    a, b = (np.datetime64(str(v).strip().replace(" ", "T")) for v in q)
    day = np.datetime_data(b.dtype)[0] in ("Y", "M", "D")
    if day:
        b = b + np.timedelta64(1, np.datetime_data(b.dtype)[0])
    return a.astype("datetime64[s]"), b.astype("datetime64[s]")


def _other(q, row, r, folder):
    """Current of the other beam [A] at the times of the readings; nan where it is not logged."""
    path = Path(folder) / q.get("file", row["file"])
    time = q.get("time_column", "time" if "file" in q else row.get("time_column", "time"))
    name = q.get("current_column", "current")
    head, col = _table(path, time)
    for n in (time, name):
        if n not in head:
            raise ValueError(f"{path}: there is no column {n!r}; it has {', '.join(head[:8])}...")
    t = np.asarray(col(time), dtype="datetime64[s]").astype(np.int64)
    v = (1e-3 if q.get("current_unit", "A") == "mA" else 1.0) * np.asarray(col(name), dtype=float)
    k = np.argsort(t, kind="stable")
    t, v = t[k], v[k]
    at = r.time.astype(np.int64)
    i = np.clip(np.searchsorted(t, at), 1, max(len(t) - 1, 1)) if len(t) > 1 else np.zeros(len(at), int)
    if len(t) > 1:
        i = np.where(at - t[i - 1] <= t[i] - at, i - 1, i)
    near = np.abs(t[i] - at) <= 60 * r.step
    if not near.any():
        raise ValueError(f"{path}: no current of the other beam in this time")
    return np.where(near, v[i], np.nan)


def read_series(row, folder=".") -> AtCurrent:
    """One reading for each gauge from a logged table, as an input file describes it."""
    from ..inputfile import InputError
    path = Path(folder) / row["file"]
    a, b = _period(row["period"]) if "period" in row else (None, None)
    try:
        r = read_readings(path, 0.0, row.get("time_column", "time"),
                          row.get("current_column", "current"), row.get("current_unit", "A"),
                          row.get("columns"), start=a, end=b)
        bad = sorted(set(row.get("leave_out", [])) - set(r.names))
        if bad:
            raise ValueError(f"{path}: leave_out: there is no gauge {', '.join(bad)}")
        if "leave_out" in row:
            r = r.select([n for n in r.names if n not in row["leave_out"]])
        q = row.get("other", {})
        return at_current(r, *row["current"], row.get("steady", False), path.name,
                          _other(q, row, r, folder) if q else None, q.get("current"), q.get("wait", 0.0))
    except OSError as e:
        raise InputError(f"cannot read {e.filename or path}: {e.strerror or e}") from None
    except ValueError as e:
        raise InputError(str(e)) from None


# ---- when the beam goes ----

@dataclass
class Falls:
    """Pressure before the beam was lost less that some minutes later, per ampere lost."""

    names: list
    time: np.ndarray           # of the losses
    current: np.ndarray        # before [A]
    before: np.ndarray         # (losses, gauges) [Pa], nan at the lower limit
    fall: np.ndarray           # (losses, gauges) [Pa/A]

    def median(self) -> np.ndarray:
        """Median over the beam losses, for each gauge."""
        return _quantile(self.fall, 50)

    def spread(self) -> np.ndarray:
        """(2, gauges): 16 and 84 % of the losses."""
        return _quantile(self.fall, [16, 84])

    def count(self) -> np.ndarray:
        """Number of beam losses with a value, for each gauge."""
        return np.isfinite(self.fall).sum(axis=0)


def _quantile(x, q):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(x, q, axis=0) if len(x) else \
            np.full((*np.shape(q), x.shape[1]), np.nan)


def beam_losses(r: Readings, after=15.0, threshold=None, off=0.02) -> Falls:
    """The falls at beam losses: a steady current above the threshold [A] (default: half of
    what is usual, at least 0.3 A) gone within 3 minutes and not back before ``after`` minutes.
    This is the part of the pressure that the beam makes and that goes at once; the wall
    keeps giving gas for hours, which the fall does not contain."""
    m = lambda x: max(1, int(round(x / r.step)))        # noqa: E731
    cur, n = r.current, len(r.current)
    if threshold is None:
        some = cur[cur > 0.1]
        if len(some) == 0:
            raise ValueError("no beam in these readings")
        threshold = max(0.3, 0.5 * np.percentile(some, 90))
    a, wait, quick = m(after), m(30), m(3)
    ev, last = [], -10**9
    with np.errstate(invalid="ignore"):
        cand = np.nonzero((cur[:-quick] > threshold) & (cur[quick:] < off))[0]
    for k in cand:
        near = k - last < wait
        last = k
        if near or k < m(12) or k + quick + a + 1 > n:
            continue
        pre = cur[k - m(12):k]
        if not np.isfinite(pre).all() or pre.std() > 0.04 * pre.mean():
            continue
        z = k + int(np.argmax(cur[k:k + quick + 1] < off))
        if z + a >= n or np.nanmax(np.append(cur[z + 1:z + a + 1], 0.0)) > 1.5 * off:
            continue
        ev.append((k, z))
    g = len(r.names)
    before, fall = np.full((len(ev), g), np.nan), np.full((len(ev), g), np.nan)
    i0 = np.zeros(len(ev))
    for j, (k, z) in enumerate(ev):
        w = slice(k - m(1) - m(3), k - m(1))
        i0[j] = np.median(cur[w])
        p = _quantile(r.pressure[w], 50)
        before[j] = np.where(p > 1.05 * r.limit, p, np.nan)
        fall[j] = (before[j] - r.pressure[z + a]) / i0[j]
    return Falls(r.names, r.time[[k for k, _ in ev]], i0, before, fall)


# ---- against the current ----

def split_current(r: Readings, bunches=1.0, days=4.0, minimum=0.3, points=6000, power=2.0) \
        -> CurrentFit:
    """``fit_current`` for the mean (of the logarithms) of the gauges: base, part from photons,
    part from heating. The photon part is free in every block of days, because the wall cleans
    up. bunches: a number, or one for each time. Use it for gauges that stay off their lower
    limit (``clear_of_limit``) and work all the time: the set of gauges must not change."""
    on = r.steady() & (r.current > minimum)
    n = np.broadcast_to(np.asarray(bunches, dtype=float), r.current.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.exp(np.log(r.pressure.astype(float)).mean(axis=1))
    k = np.nonzero(on & np.isfinite(p) & (p > 0) & np.isfinite(n) & (n > 0))[0]
    if len(k) < 10:
        raise ValueError("too few times with a steady beam and all gauges working")
    k = k[::max(1, len(k) // points)]
    day = (r.time[k] - r.time[k[0]]) / np.timedelta64(1, "D")
    return fit_current(r.current[k], p[k], n[k], (day // days).astype(int), power)


def clear_of_limit(r: Readings, minimum=0.3, factor=1.5, working=0.98) -> list:
    """Gauges that read above factor x their lower limit in 98 % of the time with beam, and are
    there in this share of it."""
    p = r.pressure[r.steady() & (r.current > minimum)]
    if len(p) == 0:
        raise ValueError("no steady beam in these readings")
    ok = (_quantile(p, 2) > factor * r.limit) & (np.isfinite(p).mean(axis=0) > working)
    return [n for n, q in zip(r.names, ok) if q]


# ---- places that behave differently ----

@dataclass
class Unusual:
    """A gauge that rose, for some time, against the others."""

    name: str
    start: np.datetime64
    end: np.datetime64
    factor: float              # largest ratio to what is usual for this gauge
    jumps: float               # largest 99.9 % point / median in one block


def unusual(r: Readings, days=3.0, factor=2.0, minimum=None, reference=None) -> list[Unusual]:
    """Gauges that rose by this factor or more against the middle of all gauges, in at least two
    blocks of days one after the other: a leak, a hot spot, a gauge that fails. Only times with a
    steady beam above ``minimum`` [A] (default: 80 % of the usual top current) count, so that the
    current hardly enters. What is usual is the lower quarter of the gauge's own blocks: a
    gauge that was unusual from the first day is not found. reference: names of the gauges to
    compare with."""
    if minimum is None:
        minimum = 0.8 * np.nanpercentile(np.where(r.current > 0.1, r.current, np.nan), 90)
    m = np.nonzero(r.steady() & (r.current > minimum))[0]
    if len(m) == 0:
        raise ValueError("no steady beam above this current")
    block = ((r.time[m] - r.time[0]) / np.timedelta64(1, "D") // days).astype(int)
    used = [b for b in np.unique(block) if (block == b).sum() * r.step >= 60]
    if len(used) < 3:
        raise ValueError("at least three blocks of days with beam are needed")
    ref = np.isin(r.names, reference) if reference is not None else np.ones(len(r.names), bool)
    p = np.where(r.pressure[m] > 0, r.pressure[m], np.nan)
    mid, jump = [], []
    for b in used:
        q50, q999 = _quantile(p[block == b], [50, 99.9])
        mid.append(q50)
        jump.append(q999 / q50)
    mid, jump = np.log(np.array(mid)), np.array(jump)
    shift = mid - _quantile(mid, 25)                    # each gauge against itself
    shift -= _quantile(shift[:, ref].T, 50)[:, None]    # and against the others
    shift -= _quantile(shift, 25)
    out = []
    t0, day = r.time[0], np.timedelta64(int(days * 86400), "s")
    for g, name in enumerate(r.names):
        high = np.r_[False, shift[:, g] > np.log(factor), False]
        d = np.diff(high.astype(int))
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if b - a >= 2:
                out.append(Unusual(name, t0 + used[a] * day, t0 + (used[b - 1] + 1) * day,
                                   float(np.exp(shift[a:b, g].max())), float(jump[a:b, g].max())))
    return sorted(out, key=lambda q: -q.factor)


# ---- cleaning by the beam ----

@dataclass
class Scrubbing:
    """rise = c dose^(-alpha)."""

    c: float
    alpha: float
    scatter: float             # rms of the logarithm

    def __call__(self, dose):
        return self.c * np.asarray(dose, dtype=float) ** -self.alpha

    def dose_of(self, rise):
        """Dose at which the wall gave this rise: after an opening, how far it was set back."""
        return (np.asarray(rise, dtype=float) / self.c) ** (-1 / self.alpha)


def fit_scrubbing(dose, rise) -> Scrubbing:
    """dose: since the chamber was new, same unit everywhere; rise [Pa/A]."""
    x, y = np.log(np.asarray(dose, dtype=float)), np.log(np.asarray(rise, dtype=float))
    if len(x) < 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("at least three points, all above 0")
    k, b = np.polyfit(x, y, 1)
    return Scrubbing(float(np.exp(b)), float(-k), float(np.sqrt(np.sum((y - k * x - b) ** 2)
                                                               / (len(x) - 2))))


# ---- against a calculation ----

@dataclass
class Comparison:
    """Measured against calculated pressures of the same gauges."""

    names: list
    measured: np.ndarray
    calculated: np.ndarray     # as given
    scale: float               # one factor for all gauges, the median of measured / calculated

    @property
    def ratio(self) -> np.ndarray:
        """measured / (scale x calculated)"""
        return self.measured / (self.scale * self.calculated)

    @property
    def scatter(self) -> float:
        """Usual factor between the two after scaling."""
        return float(np.exp(1.4826 * np.median(np.abs(np.log(self.ratio)))))

    @property
    def correlation(self) -> float:
        """Of the logarithms."""
        return float(np.corrcoef(np.log(self.measured), np.log(self.calculated))[0, 1])

    def within(self, factor=2.0) -> float:
        """Share of the gauges within this factor after scaling."""
        return float(np.mean(np.abs(np.log(self.ratio)) < np.log(factor)))

    def by_group(self, group) -> dict:
        """Median ratio of the gauges for which group(name) is the same."""
        g = np.array([group(n) for n in self.names])
        return {k: float(np.median(self.ratio[g == k])) for k in dict.fromkeys(g.tolist())}


def compare(measured: dict, calculated: dict, leave_out=()) -> Comparison:
    """The gauges that have a value above 0 in both; the calculation is scaled by one factor,
    since the yield of the wall sets the level. leave_out: names, such as ``unusual`` finds."""
    k = [n for n, v in measured.items() if n in calculated and n not in leave_out
         and v > 0 and calculated[n] > 0]
    if len(k) < 2:
        raise ValueError("fewer than two gauges have both values")
    a, b = np.array([measured[n] for n in k], float), np.array([calculated[n] for n in k], float)
    return Comparison(k, a, b, float(np.exp(np.median(np.log(a / b)))))


def beam_factor(profile, gauges: dict, factors: dict | None = None, s_range=None) -> float:
    """Mean pressure on the beam / mean of the gauges, the number by which the mean of the
    readings is multiplied. profile: ``Profile``; gauges {name: calculated reading}; factors:
    the sensitivities {gas: relative to N2} for a pressure as N2, None for the true total."""
    q = profile
    if s_range is not None:
        m = (q.s >= s_range[0]) & (q.s <= s_range[1])
        q = replace(q, s=q.s[m], pressure={g: p[m] for g, p in q.pressure.items()})
    y = q.total if factors is None else q.equivalent(factors)
    mean = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(q.s)) / (q.s[-1] - q.s[0]))
    return mean / float(np.mean(list(gauges.values())))


def vary(function, ranges: dict, n=200, seed=1) -> dict:
    """What is not known, as a range of the result: calls ``function(**values)`` n times with
    values drawn from the ranges and collects the numbers it returns, {name: array}. A range is
    (low, high), even in the logarithm if both are above 0, ("even", low, high), or a list of
    choices. Take np.percentile(..., [2.5, 50, 97.5]) of the result."""
    rng = np.random.default_rng(seed)

    def draw(q):
        if isinstance(q, list):
            return q[rng.integers(len(q))]
        if q[0] == "even":
            return float(rng.uniform(*q[1:]))
        if q[0] > 0:
            return float(np.exp(rng.uniform(np.log(q[0]), np.log(q[1]))))
        return float(rng.uniform(*q))

    out = {}
    for _ in range(n):
        x = {k: draw(q) for k, q in ranges.items()}
        y = function(**x)
        for k, v in {**x, **(y if isinstance(y, dict) else {"result": y})}.items():
            out.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in out.items()}


# ---- shinku-kiryu gauges ----

def main(argv) -> int:
    """The command ``shinku-kiryu gauges``."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="shinku-kiryu gauges", description="Gauge readings against "
                                 "beam current and time, see docs/gauges.md.")
    ap.add_argument("table", help="CSV or Parquet: time, current, one column [Pa] for each gauge")
    ap.add_argument("-o", "--output", help="folder for the results")
    ap.add_argument("--limit", type=float, default=0.0, help="lower limit of the gauges [Pa]")
    ap.add_argument("--current", default="current", help="column of the beam current")
    ap.add_argument("--current-unit", default="A", choices=("A", "mA"))
    ap.add_argument("--columns", help="regular expression for the columns of the gauges; its first "
                    "group is the name")
    ap.add_argument("--from", dest="start", help="first time, as 2024-05-01")
    ap.add_argument("--to", help="last time")
    ap.add_argument("--bunches", type=float, help="number of bunches, if it was always the same")
    ap.add_argument("--leave-out", default="", help="gauges to leave out, separated by commas")
    ap.add_argument("--compare", help="gauges.csv of a shinku run, to compare with")
    a = ap.parse_args(argv)
    try:
        text, rows, r, odd, cmp = _analyse(a)
    except (OSError, ValueError, ImportError) as e:
        print(f"shinku-kiryu: {e}", file=sys.stderr)
        return 1
    out = Path(a.output or Path(a.table).stem)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    with open(out / "gauges.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    print(text)
    try:
        import matplotlib
        matplotlib.use("Agg")
        from . import plots
    except ImportError:
        print("no figures: they need matplotlib", file=sys.stderr)
    else:
        if odd:
            odd = sorted(odd, key=lambda q: q.start < r.time[0] + np.timedelta64(3 * 86400, "s"))
            plots.plot_unusual(r, odd).figure.savefig(out / "unusual.png", dpi=160)
        if cmp is not None:
            plots.plot_comparison(cmp).figure.savefig(out / "comparison.png", dpi=160)
    print(f"\nwrote {out}/")
    return 0


def _analyse(a):
    r = read_readings(a.table, a.limit, current=a.current, current_unit=a.current_unit,
                      columns=a.columns).between(a.start, a.to)
    skip = [x for x in a.leave_out.split(",") if x]
    unknown = set(skip) - set(r.names)
    if unknown:
        raise ValueError(f"--leave-out: there is no gauge {', '.join(sorted(unknown))}")
    f = beam_losses(r)
    beam = r.current > 0.3
    p = r.pressure[beam]
    seen = np.isfinite(p)
    with np.errstate(invalid="ignore", divide="ignore"):
        low = (r.at_limit()[beam] & seen).sum(axis=0) / seen.sum(axis=0)
    mid, (lo, hi), n = f.median(), f.spread(), f.count()
    out = [f"{len(r.names)} gauges, {str(r.time[0])[:16]} to {str(r.time[-1])[:16]}, "
           f"{r.dose()[-1]:.4g} A h",
           f"{(low > 0.5).sum()} gauges show their lower limit more than half of the time with beam",
           f"{len(f.time)} beam losses" + (f" at {np.median(f.current):.2f} A; median fall in 15 min "
                                           f"{np.nanmedian(mid):.3g} Pa/A" if len(f.time) else "")]
    try:
        odd = unusual(r)
    except ValueError as e:
        odd = []
        out.append(f"unusual gauges: {e}")
    first = min((q.start for q in odd), default=None)
    if first is not None and first >= r.time[0] + np.timedelta64(3 * 86400, "s"):
        first = None
    for head, part in (("gauges that rose against the others", [q for q in odd if q.start != first]),
                       ("high at the start and falling, as after an opening",
                        [q for q in odd if q.start == first])):
        if part:
            out += ["", head, "  gauge             from        to          factor   99.9 %/median"]
            out += [f"  {q.name:17} {str(q.start)[:10]}  {str(q.end)[:10]}  {q.factor:6.1f}"
                    f" {q.jumps:12.1f}" for q in part]
    use = [x for x in clear_of_limit(r) if x not in skip] if beam.any() else []
    if use:
        q = split_current(r.select(use), a.bunches or 1.0)
        top = float(np.percentile(r.current[r.steady() & beam], 95))
        base, light = q.base, float(np.mean(q.photon)) * top
        heat = float(q.heat(top, a.bunches or 1.0))
        out += ["", f"mean of {len(use)} gauges clear of their limit, at {top:.2f} A",
                f"  base {base:.3g} Pa, in proportion to the current {light:.3g} Pa, as (I^2/bunches)^2 "
                f"{heat:.3g} Pa: {100 * heat / (light + heat):.0f}% of what the beam makes"]
        if not a.bunches:
            out.append("  the same number of bunches at all times is assumed")
    cmp = None
    if a.compare:
        with open(a.compare, newline="", encoding="utf-8") as fh:
            calc = {q["gauge"]: float(q["reading_Pa"]) for q in csv.DictReader(fh)}
        cmp = compare({k: v for k, v, m in zip(r.names, mid, n) if m >= 3}, calc, skip)
        out += ["", f"against {a.compare}: {len(cmp.names)} gauges, {100 * cmp.within():.0f}% within a "
                f"factor 2 of {cmp.scale:.3g} /A x the calculated reading, usual factor "
                f"{cmp.scatter:.2f}"]
        far = sorted(zip(cmp.names, cmp.ratio), key=lambda q: -abs(np.log(q[1])))
        out += [f"  {k:17} measured / calculated {v:.2f}" for k, v in far[:10]
                if abs(np.log(v)) > np.log(2)]
    num = lambda x: f"{x:.5g}" if np.isfinite(x) else ""        # noqa: E731
    on = _quantile(p, 50)
    rows = [["gauge", "median_with_beam_Pa", "share_at_limit", "losses", "fall_Pa_per_A",
             "fall_16_Pa_per_A", "fall_84_Pa_per_A"]]
    rows += [[k, num(on[i]), num(low[i]), int(n[i]), num(mid[i]), num(lo[i]), num(hi[i])]
             for i, k in enumerate(r.names)]
    return "\n".join(out), rows, r, odd, cmp
