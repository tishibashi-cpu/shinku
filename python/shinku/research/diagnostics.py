"""Spread of a result over random magnet errors, and patterns in measured minus calculated
temperatures (docs/research.md)."""

import numpy as np
from scipy.stats import norm

from ..sad.errors import commands, draw
from ..sad.lattice import Lattice
from ..sad.runner import SadError


def risk(samples, limit, confidence=0.95):
    """How often each column of samples (trials x quantities) lies above its limit.

    Returns a dictionary: samples; quantiles (5, 50 and 95 % x quantities); probability of a value
    above the limit; lower, upper: its confidence interval (Wilson), for independent trials."""
    y = np.asarray(samples, float)
    threshold = np.asarray(limit, float)
    if (
        y.ndim != 2
        or not y.size
        or not np.isfinite(y).all()
        or not np.isfinite(threshold).all()
        or not 0 < confidence < 1
    ):
        raise ValueError("invalid samples, limits or confidence")
    n = len(y)
    p = (y > np.broadcast_to(threshold, (y.shape[1],))).mean(axis=0)
    k = norm.ppf((1 + confidence) / 2) ** 2 / n
    center = (p + k / 2) / (1 + k)
    radius = np.sqrt(k * (p * (1 - p) + k / 4)) / (1 + k)
    return dict(
        samples=y,
        quantiles=np.quantile(y, [0.05, 0.5, 0.95], axis=0),
        probability=p,
        lower=np.maximum(0, center - radius),
        upper=np.minimum(1, center + radius),
    )


def ensemble(lattice, errors, seeds, measure, limit, *, cut=3.0, correct=None, skip_unstable=False):
    """The same quantity for many random sets of magnet errors, one run of SAD or more for each.

    lattice: ``shinku.Lattice``. errors: groups of errors as for ``shinku.sad.errors.draw``,
    ``dict(elements=["Q*"], dx=1e-4, dy=1e-4, roll=0.0, k1=0.0)``, or a function that takes the seed
    and returns FFS commands, such as those of ``shinku-errors``. seeds: different whole
    numbers. measure: a function (lattice with errors, random generator) that returns one number or
    several; the generator is for errors of its own, e.g. of the chamber. limit: for ``risk``.

    cut: of the normal distributions [rms]. correct: a function that takes the drawn errors and
    returns more FFS commands, for groups only. A set without a stable ring raises RuntimeError; with
    skip_unstable it is left out and listed in "unstable", which makes the rest look better than
    it is. Returns the dictionary of ``risk`` with "seeds" and "unstable" {seed: message}."""
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not np.isfinite(cut) or cut < 0.1:
        raise ValueError("use distinct seeds and cut >= 0.1")
    if callable(errors) and correct is not None:
        raise ValueError("correct is for groups of errors: put it into the function errors")
    rows, used, unstable = [], [], {}
    table = lattice.table
    for seed in seeds:
        try:
            if callable(errors):
                text = errors(seed)
            else:
                e = draw(table, errors, seed, cut)
                if not e:
                    raise ValueError("no magnet error matched")
                text = commands(e) + (correct(e) if correct else "")
            setup = lattice.setup + "\n" + text
            ring = Lattice(
                lattice.text,
                lattice.line,
                radiation=lattice.radiation,
                setup=setup,
                step=lattice.step,
                sad=lattice.sad,
                bend_ramps=lattice.bend_ramps,
            )
            try:
                ring.table
            except SadError as exc:
                if not skip_unstable:
                    raise
                unstable[seed] = str(exc).splitlines()[0]
                continue
            rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
            row = np.atleast_1d(np.asarray(measure(ring, rng), float))
            if row.ndim != 1 or not np.isfinite(row).all():
                raise ValueError("invalid measurement")
            rows.append(row)
            used.append(seed)
        except Exception as exc:
            raise RuntimeError(f"SAD ensemble failed at seed {seed}: {exc}") from exc
    if not rows:
        raise RuntimeError("no set of errors gave a stable ring")
    return dict(seeds=used, unstable=unstable, **risk(rows, limit))


def diagnose(measured, predicted, error, templates, *, threshold=3.0, persistence=2):
    """Look for known patterns in measured minus calculated temperatures.

    measured, predicted: times x sensors; nan in measured: no reading. error: standard deviation of the
    difference, independent from sensor to sensor and time to time. templates: {name: response of
    every sensor to one unit of a cause}, e.g. to 1 % less water. Each is fitted alone, with an
    amplitude of 0 or more.

    Returns (differences divided by the error, {name: result}) with, per time,

    ``score``  how many standard deviations the pattern stands out: normal, with rms 1, without a cause
    ``amplitude``  in units of the template
    ``alert``  True when the score was at least threshold in the last ``persistence`` times
    ``residual_chi2``  what the pattern leaves unexplained; about the number of readings if it fits

    Patterns that look alike give the same alerts: the result is not the cause."""
    y = np.asarray(measured, float)
    if (
        y.ndim != 2
        or not y.size
        or not templates
        or not isinstance(persistence, int)
        or not 1 <= persistence <= len(y)
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError("invalid temperature series or settings")
    sigma = np.broadcast_to(np.asarray(error, float), y.shape)
    if np.any(sigma <= 0) or not np.isfinite(sigma).all():
        raise ValueError("invalid sensor uncertainty")
    there = ~np.isnan(y)
    z = (np.where(there, y, 0.0) - np.broadcast_to(predicted, y.shape)) / sigma
    if not np.isfinite(z).all():
        raise ValueError("temperatures must be finite (nan in measured: no reading)")
    z = np.where(there, z, 0.0)
    results = {}
    for name, template in templates.items():
        a = np.asarray(template, float)
        if a.shape != (y.shape[1],) or not np.isfinite(a).all() or not a.any():
            raise ValueError("invalid response vector")
        h = np.where(there, a / sigma, 0.0)
        magnitude = np.linalg.norm(h, axis=1)
        some = np.where(magnitude > 0, magnitude, 1.0)       # none of its sensors: score 0
        score = (z * h).sum(axis=1) / some
        amplitude = np.maximum(0, score) / some
        hit = score >= threshold
        alert = np.zeros(len(z), bool)
        alert[persistence - 1 :] = (
            np.convolve(hit.astype(int), np.ones(persistence), "valid") == persistence
        )
        results[name] = dict(
            score=score,
            amplitude=amplitude,
            alert=alert,
            residual_chi2=((z - h * amplitude[:, None]) ** 2).sum(axis=1),
        )
    return np.where(there, z, np.nan), results
