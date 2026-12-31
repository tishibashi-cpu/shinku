"""Partial pressures around the ring, put together from entries: values, files, gauges."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..inputfile import InputError
from ..kiryu.profile import Profile
from .scatter import atoms


@dataclass
class GaugeFit:
    """Measured and calculated readings of the gauges that bring a calculated pressure to the
    measured level. ``ratio`` = measured / calculated, for each gauge."""

    names: list
    s: np.ndarray
    measured: np.ndarray
    calculated: np.ndarray
    smooth: float               # [m]
    circumference: float
    left: dict                  # why a gauge was left out: [names]

    @property
    def ratio(self):
        """Measured over calculated, for each gauge."""
        return self.measured / self.calculated

    def along(self, s, leave=False, values=None):
        """The factor on the calculated pressure at the places s. leave: at the gauges themselves,
        each from the others only. Without ``smooth``, gauges at the same place count as one, with the
        geometric mean of their factors."""
        y = np.log(self.ratio if values is None else values)
        if leave:
            s = self.s
        if self.smooth <= 0:
            if not leave:
                return np.exp(_between(s, self.s, y, self.circumference))
            k = np.arange(len(y))
            return np.exp([_between(s[i:i + 1], self.s[k != i], y[k != i], self.circumference)[0]
                           for i in k])
        d = np.atleast_1d(s)[:, None] - self.s
        if np.isfinite(self.circumference):
            d = (d + self.circumference / 2) % self.circumference - self.circumference / 2
        if leave:
            np.fill_diagonal(d, np.inf)
        d = 0.5 * (d / self.smooth) ** 2
        w = np.exp(d.min(axis=1, keepdims=True) - d)    # far from all gauges: the nearest one
        return np.exp(w @ y / w.sum(axis=1))

    def check(self):
        """Each gauge from the others: the typical factor (68 %) between measured and expected,
        with the calculated distribution and by interpolating the readings alone."""
        if len(self.s) < 3:
            return None
        return tuple(float(np.exp(np.quantile(np.abs(np.log(v / self.along(None, True, v))), 0.683)))
                     for v in (self.ratio, self.measured))


def fit_gauges(rows, calculated, lowest=0.0, smooth=0.0, circumference=np.inf, column="p_Pa",
               path="gauges", other="readings") -> GaugeFit:
    """rows: measured gauges (gauge or name, ``column``); calculated: the same gauges in the model
    (gauge, s_m, reading_Pa), as in the gauges.csv of ``shinku run``. Readings at or below
    ``lowest``, where a gauge no longer follows the pressure, are left out."""
    def names(q, where):
        for k in ("gauge", "name"):
            if k in q[0]:
                out = [r[k].strip() for r in q]
                if len(set(out)) < len(out):
                    raise InputError(f"{where}: a gauge is there twice")
                return out
        raise InputError(f"{where}: no column gauge")
    m = dict(zip(names(rows, path), _column(rows, column, path)))
    k = names(calculated, other)
    at = dict(zip(k, _column(calculated, "s_m", other)))
    c = dict(zip(k, _column(calculated, "reading_Pa", other)))
    left = {"not in the calculation": [g for g in m if g not in c],
            "no reading": [g for g in m if g in c and not m[g] > 0],
            "at the lower limit": [g for g in m if g in c and 0 < m[g] <= lowest],
            "calculated as 0": [g for g in m if g in c and m[g] > lowest and not c[g] > 0]}
    out = {g for v in left.values() for g in v}
    if not circumference > 0:
        raise InputError("circumference must be positive")
    if np.isfinite(circumference):
        at = {g: s % circumference for g, s in at.items()}
    use = sorted((g for g in m if g not in out), key=at.get)
    if not use:
        raise InputError(f"{path}: no gauge can be compared with {other}")
    return GaugeFit(use, np.array([at[g] for g in use]),
                    np.array([m[g] for g in use]), np.array([c[g] for g in use]), smooth,
                    circumference, {a: v for a, v in left.items() if v})


@dataclass
class Entry:
    """Partial pressures {gas: [Pa]} at the places where ``mask`` is true, 0 elsewhere."""

    name: str
    mask: np.ndarray
    gases: dict
    range: tuple = None         # 95 % range of a factor on the pressures
    scan: list = field(default_factory=list)    # other values [Pa] to try
    value: float = None
    fit: GaugeFit = None       # a calculated pressure brought to measured gauges
    logged: object = None      # ``kiryu.gauges.AtCurrent``: readings taken from a logged table

    def total(self):
        """Sum of the partial pressures [Pa]."""
        return sum(self.gases.values())


def inside(s, ranges, circumference):
    """Which places lie in one of the ranges [from, to]; a range may pass s = 0."""
    if ranges is None:
        return np.ones(len(s), bool)
    out = np.zeros(len(s), bool)
    for a, b in ranges:
        if b - a >= circumference:
            return np.ones(len(s), bool)
        out |= (s - a) % circumference <= (b - a) % circumference
    return out


def _read(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(ln for ln in f if ln.strip() and not ln.startswith("#")))
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror}") from None
    if not rows:
        raise InputError(f"{path}: no lines")
    return rows


def _column(rows, name, path, *, pressure=False):
    try:
        data = np.array([float(r[name]) for r in rows])
        if pressure or name == "s_m":
            bad = ~np.isfinite(data)
            if pressure:
                bad |= data < 0
        else:                   # nan: no reading
            bad = np.isinf(data)
        if bad.any():
            i = np.flatnonzero(bad)[0]
            raise InputError(f"{path}: invalid {name} at data row {i+1}: {data[i]}")
        return data
    except InputError:
        raise
    except KeyError:
        raise InputError(f"{path}: no column {name}") from None
    except (TypeError, ValueError):
        raise InputError(f"{path}: column {name} has something that is not a number") from None


def _around(s, at, y, circumference):
    """Linear interpolation on a closed ring. Two values at one place are a step, in their order."""
    k = np.argsort(at, kind="stable")
    at, y = at[k], y[k]
    if np.isinf(circumference):
        return np.interp(s, at, y)
    if at[-1] - at[0] > circumference * (1 + 1e-12):
        at = at % circumference
        k = np.argsort(at, kind="stable")
        at, y = at[k], y[k]
    # the last value is also in front of the first one, and the first one behind the last
    return np.interp(at[0] + (s - at[0]) % circumference,
                     np.r_[at[-1] - circumference, at, at[0] + circumference], np.r_[y[-1], y, y[0]])


def _between(s, at, y, circumference):
    """``_around`` for gauges: those at the same place (1 µm) count as one with the mean of y, so
    that their order in the table does not matter."""
    n = np.round(at / 1e-6).astype(np.int64)
    if np.isfinite(circumference):
        n %= round(circumference / 1e-6)
    n, k = np.unique(n, return_inverse=True)
    count = np.bincount(k)
    if count.max() == 1:
        return _around(s, at, y, circumference)
    return _around(s, n * 1e-6, np.array([np.sort(y[k == i]).mean() for i in range(len(n))]),
                   circumference)


def _repeated(s, at, y, period):
    """Linear interpolation of something that repeats itself along the ring."""
    k = at < at.min() + period * (1 - 1e-9)         # the end of a period is the start of the next
    return _around(s % period, at[k], y[k], period)


def _located(logged, path):
    """Places and readings of the logged gauges that the table of places knows."""
    rows = _read(path)
    k = next((k for k in ("gauge", "name") if k in rows[0]), None)
    if k is None:
        raise InputError(f"{path}: no column gauge")
    at = dict(zip((r[k].strip() for r in rows), _column(rows, "s_m", path)))
    q = [(at[n], p) for n, p in zip(logged.names, logged.pressure) if n in at]
    if not q:
        raise InputError(f"{path}: none of the gauges of {logged.file} is in it, such as "
                         f"{', '.join(logged.names[:3])}")
    bad = [n for n, p in zip(logged.names, logged.pressure) if n in at and np.isinf(p)]
    if bad:
        raise InputError(f"{logged.file}: the reading of {bad[0]} is infinite")
    return np.array(q).T


def _table_of(p: Profile) -> list:
    return [{"s_m": x, **{f"p_{g}_Pa": q for g, q in zip(p.pressure, y)}}
            for x, *y in zip(p.s, *p.pressure.values())]


def entry(r, s, circumference, folder=".", current=None) -> Entry:
    """One [[pressure]] of the input (``inputfile``) at the places s."""
    mask = inside(s, r.get("s"), circumference)
    where = f"[[pressure]] {r['name']}"
    fit = logged = None
    if isinstance(r.get("gauges"), dict):
        from ..kiryu.gauges import read_series
        logged = read_series(r["gauges"], folder)
    if "file" in r:
        given = isinstance(r["file"], Profile)
        path = where if given else Path(folder) / r["file"]
        rows = _table_of(r["file"]) if given else _read(path)
        at = _column(rows, "s_m", path)
        gases = {}
        for k in rows[0]:
            if k.startswith("p_") and k.endswith("_Pa"):
                try:
                    atoms(k[2:-3])
                except ValueError:      # p_total_Pa and the like
                    continue
                y = _column(rows, k, path, pressure=True)
                gases[k[2:-3]] = _around(s, at, y, circumference) if "period" not in r else \
                    _repeated(s, at, y, r["period"])
        if not gases:
            raise InputError(f"{path}: no columns like p_CO_Pa")
        lo, hi = at.min(), at.max()
        # places up to one step past the ends of the file belong to it
        edge = (hi - lo) / max(len(at) - 1, 1)
        there = inside(s, [(lo - edge, hi + edge)], circumference)
        if "period" in r:
            n = r["period"]
            if not hi - lo - 1e-6 <= n <= hi - lo + 2 * edge:
                raise InputError(f"{where}: the file covers {hi - lo:g} m, not one period of {n:g} m")
            if "s" not in r and abs(circumference / n - round(circumference / n)) * n > 1e-3:
                raise InputError(f"{where}: {circumference:g} m around the ring are not a whole "
                                 f"number of periods of {n:g} m; say where they are with s")
            there = np.ones(len(s), bool)
        if "s" not in r:
            mask = there
        elif np.any(mask & ~there):
            raise InputError(f"{where}: the file covers only s = {lo:g} to {hi:g} m")
        if "gauges" in r:
            if given and "readings" not in r:
                raise InputError(f"{where}: a profile with gauges needs readings")
            g = logged.file if logged else Path(folder) / r["gauges"]
            c = Path(folder) / r["readings"] if "readings" in r else path.with_name("gauges.csv")
            fit = fit_gauges(logged.rows() if logged else _read(g), _read(c), r["lowest"],
                             r["smooth"], circumference,
                             "p_Pa" if logged else r.get("column", "p_Pa"), g, c)
            f = fit.along(s)
            gases = {k: p * f for k, p in gases.items()}
    else:
        if "gauges" in r:
            if logged:
                at, p = _located(logged, Path(folder) / r["gauges"]["places"])
                path = logged.file
            else:
                path = Path(folder) / r["gauges"]
                rows = _read(path)
                at, p = _column(rows, "s_m", path), _column(rows, r.get("column", "p_Pa"), path)
            ok = p > 0
            if not ok.any():
                raise InputError(f"{path}: no gauge has a pressure above 0")
            p = _between(s, at[ok], p[ok], circumference)
        else:
            p = np.full(len(s), float(r["value"]))
        share = sum(r["gases"].values())
        gases = {g: p * v / share for g, v in r["gases"].items() if v > 0}
    f = r["factor"]
    scale = current / r["current"] if "current" in r else 1.0
    total = sum(gases.values())
    # the base pressure stays when the current changes
    base = np.minimum(r["base"], total) / np.where(total > 0, total, 1)
    gases = {g: np.where(mask, f * p * (base + (1 - base) * scale), 0.0) for g, p in gases.items()}
    # Scan values are absolute pressures at the operating current.
    value = None
    if "value" in r:
        fixed = min(r["base"], r["value"])
        value = f * (fixed + (r["value"] - fixed) * scale)
    return Entry(r["name"], mask, gases, r.get("range"), r.get("scan", []), value, fit, logged)


def combine(entries) -> list:
    """The entries with each place in only the last one that has it."""
    free = np.ones(len(entries[0].mask), bool)
    out = []
    for e in reversed(entries):
        m = e.mask & free
        free &= ~m
        out.append(Entry(e.name, m, {g: np.where(m, p, 0.0) for g, p in e.gases.items()},
                         e.range, e.scan, e.value, e.fit, e.logged))
    if free.any():
        raise InputError("no [[pressure]] covers the whole ring; put one without s first")
    if not any(np.any(e.total() > 0) for e in out):
        raise InputError("total gas pressure is zero everywhere")
    return out[::-1]
