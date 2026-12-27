"""Reflection from a rough surface as a random collection of mirror facets.

Geometrical optics on a surface with Gaussian heights (rms sigma) and
Gaussian autocorrelation (length T). Its slopes are Gaussian with rms
a = sqrt(2) sigma / T per axis. Different from ``shinku.kosen.roughness``,

* the reflectivity is that at the local grazing angle on the facet,
* facets are shadowed for incident and outgoing light (B. G. Smith, IEEE
  Trans. Antennas Propag. 15, 668 (1967)),
* light that does not leave the surface is reflected again, each time with
  the reflectivity (random walk of E. Heitz et al., ACM Trans. Graph. 35, 58
  (2016)).

Smith's surface has no correlation between the heights and the slopes of
different points. A ray in direction w (w_z > 0) that starts at a point of
height h leaves with the probability C(h)^L(w), C the cumulative height
distribution and

    L(w) = [exp(-v^2) / (v sqrt(pi)) - erfc(v)] / 2,
    v = w_z / (sqrt(2) a |w_t|),

for a descending ray L(-w) = -1 - L(w). Only C(h) enters, so sigma and T
act only through a. The facets hit by a ray have the slope distribution
weighted with their area projected on the ray.
"""

from __future__ import annotations

import math

import numpy as np

from .optics import Reflectivity
from .roughness import _PHI, _U, _sample_slope, roughness_g

_V = np.linspace(-6.0, 6.0, 24001)
_ERFC = np.array([math.erfc(v) for v in _V])


def smith_lambda(cos_out, a):
    """L(w) for the cosine to the mean normal (negative: descending ray)."""
    z = np.asarray(cos_out, dtype=float)
    s = np.sqrt(np.clip(1 - z * z, 1e-30, None))
    v = z / (math.sqrt(2) * a * s)
    v = np.where(np.abs(v) < 1e-9, np.where(v < 0, -1e-9, 1e-9), v)
    u = np.clip(np.abs(v), None, 6.0)
    up = 0.5 * (np.exp(-u * u) / (u * math.sqrt(math.pi)) - np.interp(u, _V, _ERFC))
    up = np.where(np.abs(v) >= 6.0, 0.0, np.maximum(up, 0.0))
    return np.where(v > 0, up, -1.0 - up)


def _visible_slope(y, s, a, rng):
    """Slope along the tangential direction of a ray with cosine -y to the
    normal, from exp(-p^2 / (2 a^2)) max(y - s p, 0); y may be negative."""
    p = np.empty(len(y))
    down = y >= 0
    if np.any(down):
        p[down] = _sample_slope(y[down], s[down], a, rng)
    todo = np.nonzero(~down)[0]
    b = np.minimum(-y / np.maximum(s * a, 1e-300), 1e12)
    # -p / a = b + t with the density t exp(-t^2 / 2 - b t)
    while len(todo):
        bt = b[todo]
        n = len(todo)
        e = -np.log((1 - rng.random(n)) * (1 - rng.random(n)))
        ray = np.sqrt(-2 * np.log(1 - rng.random(n)))
        t = np.where(bt > 1, e / np.maximum(bt, 1.0), ray)
        acc = np.where(bt > 1, np.exp(-0.5 * t * t), np.exp(-bt * t))
        ok = rng.random(n) < acc
        p[todo[ok]] = -a * (bt[ok] + t[ok])
        todo = todo[~ok]
    return p


def _proposed_slope(y, s, a, q, near):
    """Slope p of the first facet for uniform numbers q, and its weight.

    X-rays are reflected best by the few facets at small local angles. Half
    of the slopes are therefore drawn (near) from the Gaussian cut at the
    local angle 0, not weighted with the projected area. The weight is the
    projected density over that of the equal mixture."""
    c = np.minimum(y / np.maximum(s * a, 1e-300), 1e6)
    cum = np.interp(c, _U, _PHI)                              # Gaussian above -c
    norm = c * cum + np.exp(-0.5 * c * c) / math.sqrt(2 * math.pi)
    # -p / a = u > -c
    u = np.interp(1 - q * cum, _PHI, _U)
    if not np.all(near):
        i = np.nonzero(~np.broadcast_to(near, u.shape))
        # projected density: sum of a cut Gaussian and of a part exp(-u^2/2) u,
        # inverted by bisection
        ci, qi, ni = c[i], q[i], norm[i]
        lo, hi = -np.minimum(ci, 9.0), np.full(len(qi), 9.0)
        for _ in range(40):
            m = 0.5 * (lo + hi)
            above = (ci * (1 - np.interp(m, _U, _PHI))
                     + np.exp(-0.5 * m * m) / math.sqrt(2 * math.pi)) > qi * ni
            lo, hi = np.where(above, m, lo), np.where(above, hi, m)
        u[i] = 0.5 * (lo + hi)
    t = np.maximum(c + u, 0.0)
    return -a * u, 2 * t * cum / (t * cum + norm)


def facet_walk(cos_in, a, rng, reflect, slopes=None, uniform=None, max_bounces: int = 200):
    """Follow rays on the surface until they leave it.

    cos_in: incident cosines. reflect(index, cos_local): called at every
    facet hit with the ray numbers and the cosines to the facet normals.
    slopes: the two slopes of the first facets, if not random; uniform: numbers
    (2, n) for their heights and the escape after them. Returns the
    outgoing directions in the frame (t, n x t, n), t the tangential
    direction of the incident ray, and a mask of the rays that left.
    """
    y0 = np.clip(np.asarray(cos_in, dtype=float), 1e-9, 1.0)
    n = len(y0)
    d = np.stack([np.sqrt(1 - y0 * y0), np.zeros(n), -y0], axis=1)
    out = d.copy()
    left = np.zeros(n, dtype=bool)
    live = np.arange(n)
    # logarithm of C(h); the ray comes from above
    u = rng.random(n) if uniform is None else uniform[0]
    log_c = np.log(np.maximum(1 - u, 1e-300)) / -smith_lambda(d[:, 2], a)
    for bounce in range(max_bounces):
        s = np.hypot(d[:, 0], d[:, 1])
        t = np.where(s[:, None] > 1e-12, d[:, :2] / np.maximum(s, 1e-12)[:, None], [[1.0, 0.0]])
        y = -d[:, 2]
        if bounce == 0 and slopes is not None:
            p1, p2 = slopes
        else:
            p1, p2 = _visible_slope(y, s, a, rng), a * rng.standard_normal(len(y))
        q = 1 + p1 * p1 + p2 * p2
        c = np.maximum(y - s * p1, 0.0)
        reflect(live, np.minimum(c / np.sqrt(q), 1.0))
        f = 2 * c / q
        h1, h2 = s + f * p1, f * p2
        d = np.stack([h1 * t[:, 0] - h2 * t[:, 1], h1 * t[:, 1] + h2 * t[:, 0], f - y], axis=1)
        d /= np.linalg.norm(d, axis=1)[:, None]
        lam = smith_lambda(d[:, 2], a)
        u = np.maximum(1 - (rng.random(len(y)) if bounce or uniform is None else uniform[1]), 1e-300)
        # the next facet on the ray: C(h') = C(h) / u^(1/L); C(h') > 1: none
        with np.errstate(divide="ignore", over="ignore"):
            log_c = log_c - np.log(u) / np.where(lam == 0, 1e-300, lam)
        go = log_c >= 0
        out[live[go]] = d[go]
        left[live[go]] = True
        live, d, log_c = live[~go], d[~go], log_c[~go]
        if len(live) == 0:
            break
    return out, left


class FacetReflectivity:
    """Reflectivity of the rough surface as a whole at the nominal grazing
    angle, called like ``Reflectivity``: exp(-g) R(E, theta) for the specular
    part and (1 - exp(-g)) times the mean of the facet walk for the rest.

    The mean is tabulated at the energies of the smooth surface's table and
    n_angle grazing angles, from n_rays quasi-random rays each."""

    def __init__(self, reflectivity: Reflectivity, sigma: float, corr: float,
                 n_angle: int = 72, n_rays: int = 4096, angle_min: float = 1e-4, seed: int = 1):
        self.smooth, self.sigma = reflectivity, float(sigma)
        self.slope = math.sqrt(2) * sigma / corr
        energy = np.exp(reflectivity.log_e)
        self._le = reflectivity.log_e
        self._la = np.linspace(math.log(angle_min), math.log(math.pi / 2), n_angle)
        self.table = np.empty((len(energy), n_angle))
        rng = np.random.default_rng(seed)
        # Kronecker sequence with the 4-d generalized golden ratio
        g = 1.1673039782614187
        base = np.arange(1, n_rays + 1)[None, :] * g ** -np.arange(1.0, 5.0)[:, None]
        values = np.ascontiguousarray(reflectivity.values.T, dtype=np.float32)
        first = reflectivity.angle[0]
        for j, ang in enumerate(np.exp(self._la)):
            w = np.ones((n_rays, len(energy)), dtype=np.float32)

            def reflect(i, c, w=w):      # Reflectivity.__call__ at its own energies
                local = np.arcsin(c)
                k, f = _cell(reflectivity.log_a, np.log(np.maximum(local, first)))
                f = f[:, None].astype(np.float32)
                refl = (1 - f) * values[k] + f * values[k + 1]
                small = local < first
                refl[small] = 1 - (1 - refl[small]) * (local[small] / first)[:, None]
                w[i] = w[i] * refl if len(i) < len(w) else refl
            q = (base + rng.random((4, 1))) % 1.0
            y = np.full(n_rays, math.sin(ang))
            p1, weight = _proposed_slope(y, np.sqrt(1 - y * y), self.slope, q[0],
                                         np.arange(n_rays) % 2 == 0)
            _, left = facet_walk(y, self.slope, rng, reflect,
                                 (p1, self.slope * np.interp(q[1], _PHI, _U)), q[2:])
            self.table[:, j] = (weight * left) @ w.astype(float) / n_rays

    def diffuse(self, energy, angle):
        """Mean of the facet walk, bilinear in (log E, log angle)."""
        e, a = np.broadcast_arrays(np.asarray(energy, float), np.asarray(angle, float))
        i, fe = _cell(self._le, np.log(np.maximum(e, 1e-30)))
        j, fa = _cell(self._la, np.log(np.maximum(a, 1e-30)))
        t = self.table
        return ((1 - fe) * ((1 - fa) * t[i, j] + fa * t[i, j + 1])
                + fe * ((1 - fa) * t[i + 1, j] + fa * t[i + 1, j + 1]))

    def parts(self, energy, angle):
        """Specular and diffuse reflectivity."""
        spec = np.exp(-roughness_g(energy, np.sin(angle), self.sigma))
        return spec * self.smooth(energy, angle), (1 - spec) * self.diffuse(energy, angle)

    def __call__(self, energy, angle):
        a, b = self.parts(energy, angle)
        return a + b


def _cell(grid, x):
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    return i, np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)


def facet_scatter(energy, cos_in, effective: FacetReflectivity, rng, n_try: int = 16):
    """One reflection of photons on the rough surface: outgoing directions in
    the frame (t, n x t, n), and factors on the weight with the mean 1 (the
    weight already includes the mean reflectivity). The first facet is chosen
    among n_try proposals in proportion to their weights times reflectivities,
    which keeps the factors near 1 also where few facets reflect."""
    y = np.clip(np.asarray(cos_in, dtype=float), 1e-9, 1.0)
    e = np.broadcast_to(np.asarray(energy, dtype=float), y.shape)
    out = np.stack([np.sqrt(1 - y * y), np.zeros(len(y)), y], axis=1)
    factor = np.ones(len(y))
    angle = np.arcsin(y)
    spec, diff = effective.parts(e, angle)
    k = np.nonzero(rng.random(len(y)) * (spec + diff) >= spec)[0]
    if len(k):
        ek, yk, a = e[k], y[k], effective.slope
        yy = np.repeat(yk[:, None], n_try, axis=1)
        ss = np.sqrt(1 - yy * yy)
        p1, t = _proposed_slope(yy, ss, a, rng.random(yy.shape),
                                np.broadcast_to(np.arange(n_try) % 2 == 0, yy.shape))
        p2 = a * rng.standard_normal(yy.shape)
        c = np.clip((yy - ss * p1) / np.sqrt(1 + p1 * p1 + p2 * p2), 0.0, 1.0)
        t = np.cumsum(t * effective.smooth(ek[:, None], np.arcsin(c)), axis=1)
        w = t[:, -1] / n_try
        pick = np.sum(t <= (rng.random(len(k)) * t[:, -1])[:, None], axis=1)
        pick = np.minimum(pick, n_try - 1)
        row, seen = np.arange(len(k)), np.zeros(len(k), dtype=bool)

        def reflect(i, c):
            again = seen[i]              # the first facet is in w already
            w[i[again]] *= effective.smooth(ek[i[again]], np.arcsin(c[again]))
            seen[i] = True
        out[k], left = facet_walk(yk, a, rng, reflect, (p1[row, pick], p2[row, pick]))
        mean = effective.diffuse(ek, angle[k])
        factor[k] = np.where(left & (mean > 0), w / np.maximum(mean, 1e-300), 0.0)
    return out, factor
