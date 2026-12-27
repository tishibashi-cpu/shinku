"""Measured beam loss: rates from a current record, and their split into gas and Touschek parts.

``decay_points``  the same from a coarse record (one value a minute): every point where the beam
                  was left alone, with only one ring filled if wanted
``fit``           rate = a x gas + b x Touschek, for calculated rates, or for pressure and
                  bunch density
``loss_rates``  1/lifetime from every stretch of a current record in which the current only falls
                (between the shots of top-up injection as well as in a long decay)
``separate``    rate = Touschek x h + (one constant per setting), h = bunch current / sqrt(ey)
``gas_factor``  the factor on the calculated gas loss that the change between two collimator
                settings asks for, and the loss that neither setting explains
``matched_ratio`` the ratio of the losses in two periods at the same beam conditions, without
                any calculation
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def loss_rates(time, current, minimum=0.0, points=6, noise=0.0, longest=300.0):
    """Loss rate [1/s] of every falling stretch of a record.

    time [s], current [any unit].  A stretch ends where the current rises by more than ``noise``,
    falls to ``minimum`` or below, or lasts longer than ``longest`` seconds.  Its first interval
    is left out, because the injection may fall inside it.  Stretches with fewer than ``points``
    points left are dropped.  Returns a dict of arrays: time (start), current (mean), rate,
    error (of the fit) and points.
    """
    t, c = np.asarray(time, float), np.asarray(current, float)
    if t.shape != c.shape or t.ndim != 1:
        raise ValueError("time and current must be lists of the same length")
    if points < 3:
        raise ValueError("points must be 3 or more")
    if np.any(np.diff(t) <= 0):
        raise ValueError("time must increase")
    good = np.isfinite(c) & (c > max(minimum, 0.0))
    out = []
    i, n = 0, len(t)
    while i < n:
        if not good[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and good[j + 1] and c[j + 1] < c[j] + noise and t[j + 1] - t[i] <= longest:
            j += 1
        x, y = t[i + 1:j + 1], np.log(c[i + 1:j + 1])
        if len(x) >= points:
            d = x - x.mean()
            slope = (d @ y) / (d @ d)
            rest = y - y.mean() - slope * d
            out.append((t[i], c[i + 1:j + 1].mean(), -slope,
                        np.sqrt(rest @ rest / (len(x) - 2) / (d @ d)), len(x)))
        i = j + 1
    a = np.array(out, float).reshape(-1, 5)
    return dict(time=a[:, 0], current=a[:, 1], rate=a[:, 2], error=a[:, 3],
                points=a[:, 4].astype(int))


def decay_points(time, current, minimum=0.0, other=None, other_maximum=0.0, similar=0.5,
                 shortest=0.0, longest_gap=None):
    """Points of a coarse record at which the beam only decayed.

    time [s], current [any unit], e.g. mean values of one minute.  A point is kept when the current
    falls before and after it, and when the two slopes differ by less than ``similar`` of their
    mean: an injection or a partial loss changes one of them.  other: current of a second beam at
    the same times, which must be below ``other_maximum`` in size at all three points
    (single-beam operation).  minimum: smallest current; shortest: smallest lifetime [s] that is
    believed.  longest_gap [s]: longest distance to the neighbours (default: 1.5 times the usual
    one).  Returns a dict of arrays: index, time, current and rate [1/s], the last one from the
    logarithm over both intervals.  Neighbouring points share data and are not independent.
    """
    t, c = np.asarray(time, float), np.asarray(current, float)
    if t.shape != c.shape or t.ndim != 1:
        raise ValueError("time and current must be lists of the same length")
    d = np.diff(t)
    if len(t) < 3 or np.any(d <= 0):
        raise ValueError("three or more points are needed, and time must increase")
    gap = 1.5 * np.median(d) if longest_gap is None else longest_gap
    ok = np.isfinite(c) & (c > max(minimum, 0.0))
    if other is not None:
        q = np.asarray(other, float)
        if q.shape != t.shape:
            raise ValueError("other needs one value for each time")
        ok &= np.abs(q) < other_maximum             # a missing value is not a small one
    y = np.log(np.where(ok, c, 1.0))
    a, b = -np.diff(y)[:-1] / d[:-1], -np.diff(y)[1:] / d[1:]
    r = (y[:-2] - y[2:]) / (t[2:] - t[:-2])
    keep = ok[:-2] & ok[1:-1] & ok[2:] & (a > 0) & (b > 0) & (np.abs(a - b) < similar * 0.5 * (a + b))
    keep &= (d[:-1] <= gap) & (d[1:] <= gap)
    if shortest > 0:
        keep &= r < 1 / shortest
    i = np.where(keep)[0]
    return dict(index=i + 1, time=t[i + 1], current=c[i + 1], rate=r[i])


@dataclass
class Fit:
    """Result of ``fit``: rate = gas x (first term) + touschek x (second term)."""

    gas: float
    touschek: float
    covariance: np.ndarray
    r2: float                   # share of the variance of the rates that is explained
    correlation: float          # of the two terms; near 1 they cannot be told apart
    ratio: np.ndarray           # measured / fitted, point by point

    @property
    def errors(self) -> tuple:
        """Standard errors, if the points are independent."""
        return tuple(np.sqrt(np.diag(self.covariance)).tolist())


def fit(rate, gas, touschek) -> Fit:
    """Least squares for rate = a gas + b touschek, without a constant.

    With calculated loss rates as the two terms, a and b are the factors that the calculation
    lacks.  With the mean pressure and I / (Nb sigma_z) they are the constants of the usual
    regression 1/tau = Cp P + Ct I / (Nb sigma_z); then a and b carry the units.
    """
    r, g, t = (np.asarray(v, float) for v in (rate, gas, touschek))
    if not r.shape == g.shape == t.shape or r.ndim != 1:
        raise ValueError("rate, gas and touschek must be lists of the same length")
    if len(r) < 3 or not np.all(np.isfinite([r, g, t])):
        raise ValueError("three or more points are needed, all of them numbers")
    f = np.array([np.abs(g).max(), np.abs(t).max()])
    if not f.all():
        raise ValueError("one of the terms is zero everywhere")
    m = np.stack([g, t], 1) / f
    if np.linalg.cond(m) > 1e6:
        raise ValueError("the two terms are proportional to each other")
    x = np.linalg.lstsq(m, r, rcond=None)[0]
    rest = r - m @ x
    cov = rest @ rest / (len(r) - 2) * np.linalg.inv(m.T @ m) / np.outer(f, f)
    var = ((r - r.mean())**2).sum()
    cor = np.corrcoef(g, t)[0, 1] if np.ptp(g) > 0 and np.ptp(t) > 0 else 0.0
    return Fit(float(x[0] / f[0]), float(x[1] / f[1]), cov,
               float(1 - rest @ rest / var) if var > 0 else float("nan"), float(cor), r / (m @ x))


@dataclass
class Separation:
    """Result of ``separate``: rate = touschek x h + rest[setting]."""

    touschek: float
    rest: dict
    covariance: np.ndarray
    scatter: float              # rms of the measured rates about the fit

    def error(self, setting=None):
        """Standard error of the Touschek factor, or of the rest in one setting."""
        k = 0 if setting is None else 1 + list(self.rest).index(setting)
        return float(np.sqrt(self.covariance[k, k]))

    def difference(self, a, b):
        """rest[a] - rest[b] and its standard error."""
        names = list(self.rest)
        i, j = 1 + names.index(a), 1 + names.index(b)
        c = self.covariance
        return self.rest[a] - self.rest[b], float(np.sqrt(c[i, i] + c[j, j] - 2 * c[i, j]))


def separate(rate, emittance_y, setting=None, bunch_current=1.0):
    """Fit rate = T x bunch_current / sqrt(ey) + rest, with one ``rest`` for each setting.

    All in units of your choice; the results carry them.  ``rest`` is what does not fall when the
    beam is made thicker: the gas, and any other loss that does not follow 1/sqrt(ey).
    """
    r, e = np.asarray(rate, float), np.asarray(emittance_y, float)
    h = np.broadcast_to(np.asarray(bunch_current, float), r.shape) / np.sqrt(e)
    s = np.array(["all"] * len(r) if setting is None else [str(x) for x in setting])
    names = list(dict.fromkeys(s))
    A = np.column_stack([h] + [(s == n).astype(float) for n in names])
    if len(r) <= A.shape[1]:
        raise ValueError(f"{len(r)} points cannot fix {A.shape[1]} numbers and their errors")
    if np.linalg.matrix_rank(A) < A.shape[1]:
        raise ValueError("the emittance must vary within at least one setting")
    b = np.linalg.lstsq(A, r, rcond=None)[0]
    rest = r - A @ b
    var = rest @ rest / (len(r) - A.shape[1])
    return Separation(float(b[0]), dict(zip(names, map(float, b[1:]))),
                      var * np.linalg.inv(A.T @ A), float(np.sqrt(np.mean(rest ** 2))))


def gas_factor(measured, calculated):
    """Compare two collimator settings at the same current and pressure.

    measured, calculated: (loss with the narrow setting, loss with the wide one), without the
    Touschek part.  The opening changes the gas loss only, so the change fixes the factor on the
    calculated gas loss; what remains is a loss the opening does not change.  Returns
    (factor, remaining loss).
    """
    m, c = np.asarray(measured, float), np.asarray(calculated, float)
    if c[0] <= c[1]:
        raise ValueError("the narrow setting must have the larger calculated loss")
    f = (m[0] - m[1]) / (c[0] - c[1])
    return float(f), float(m[0] - f * c[0])


@dataclass
class Matched:
    """ratio: median over the groups; low, high: 95 % range of that median from drawing the groups
    again; groups: name -> ratio; used: points that found partners."""

    ratio: float
    low: float
    high: float
    groups: dict
    used: int


def matched_ratio(rate, conditions, reference_rate, reference_conditions, within, group=None,
                  least=3, seed=0) -> Matched:
    """Ratio of the loss rates in a period to those in a reference period at similar conditions.

    conditions, reference_conditions: name -> positive values, one for each point, e.g. the
    current, the bunch current and the emittance.  within: name -> largest difference as a
    fraction (0.1 = 10 %); names that are not in it are ignored.  Each point is divided by the
    median of the reference points that fit in all of ``within``; points with fewer than ``least``
    are left out.  Points of one decay are not independent: give the decay as ``group``.
    """
    r, ref = np.asarray(rate, float), np.asarray(reference_rate, float)
    g = np.arange(len(r)).astype(str) if group is None else np.array([str(x) for x in group])
    if len(g) != len(r):
        raise ValueError("one group for each point")
    if not within:
        raise ValueError("say in within what must be similar")
    ok = np.ones((len(r), len(ref)), bool)
    for name, d in within.items():
        a = np.asarray(conditions[name], float)
        b = np.asarray(reference_conditions[name], float)
        if a.shape != r.shape or b.shape != ref.shape or not (np.all(a > 0) and np.all(b > 0)):
            raise ValueError(f"{name} needs one positive value for each point")
        ok &= np.abs(np.log(a[:, None] / b)) <= np.log1p(d)
    use = ok.sum(axis=1) >= least
    if not use.any():
        raise ValueError("no point has enough partners in the reference period")
    q = np.array([x / np.median(ref[k]) for x, k in zip(r[use], ok[use])])
    names = list(dict.fromkeys(g[use]))
    v = np.array([np.median(q[g[use] == n]) for n in names])
    draw = np.random.default_rng(seed).choice(v, (4000, len(v)))
    low, high = np.percentile(np.median(draw, axis=1), [2.5, 97.5])
    return Matched(float(np.median(v)), float(low), float(high), dict(zip(names, map(float, v))),
                   int(use.sum()))
