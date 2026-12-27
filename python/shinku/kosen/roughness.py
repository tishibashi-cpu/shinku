"""Scattering of X-rays from a randomly rough surface.

Scalar Kirchhoff theory for a surface with Gaussian heights (rms sigma) and
Gaussian autocorrelation (length T), as in G. Dugan and D. Sagan, Phys. Rev.
Accel. Beams 20, 020708 (2017), appendix, after Beckmann and Spizzichino and
Ogilvy. With the cosines y (incident) and x (outgoing) to the normal,
k = 2 pi / lambda, s = k T, tau = T / sigma and

    g(x, y) = (k sigma)^2 (x + y)^2,

a reflected photon is specular with the probability exp(-g(y, y)), and
otherwise diffuse with the angular distribution (their eq. A97), written
here per area of the change Delta of the tangential direction:

    dP / d^2 Delta ~ F(Delta) sum_{m>=1} Pois(m; g) N2(Delta; 2 m / s^2),
    F = [q + (x + y)^2]^2 / [4 (x + y)^2 x y],    q = |Delta|^2,

N2 the 2-d Gaussian with the given variance per axis and Pois the Poisson
probability. The probability of a reflection of either kind is the smooth
surface's reflectivity at the nominal grazing angle; the diffuse
distribution is normalized over the outgoing hemisphere. Shadowing and
multiple scattering on the surface are not included, as in that paper.

For g >> 1 the sum becomes N2(Delta; 2 g / s^2): mirror reflection from
facets with Gaussian slopes p = Delta / (x + y) of variance 2 / tau^2 per
axis, seen by the photon with a weight (y - p.t) (t: the tangential part of
its direction). This limit is sampled directly, without tables. For
g(y, y) < g_facet the full expression is sampled with a Metropolis chain of
independent proposals from the facet limit (also with broader slopes) and
from a Gaussian in Delta.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .optics import HC

_U = np.linspace(-9.0, 9.0, 36001)
_PHI = 0.5 * np.array([math.erfc(-u / math.sqrt(2)) for u in _U])


def _phi(u):
    return np.interp(u, _U, _PHI)


def _pdf(u):
    return np.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)


def roughness_g(energy, cos_in, sigma, cos_out=None):
    """g(x, y) for photon energies [eV]; cos_out defaults to cos_in."""
    x = cos_in if cos_out is None else cos_out
    return (2 * np.pi * energy / HC * sigma * (cos_in + x)) ** 2


def _sample_slope(y, sin_in, a, rng):
    """Slope p1 along the tangential direction of the incident photon, from
    exp(-p1^2 / (2 a^2)) max(y - sin_in p1, 0)."""
    # u = -p1 / a > -c with density (c + u) exp(-u^2 / 2), by rejection
    c = np.minimum(y / np.maximum(sin_in * a, 1e-300), 1e6)
    u = np.empty(len(c))
    todo = np.arange(len(c))
    while len(todo):
        ct = c[todo]
        wide = ct > 3
        # c > 3: from the Gaussian. Otherwise t = c + u from a Rayleigh
        # distribution of variance b2 (exact for c = 0).
        z = rng.standard_normal(len(todo))
        b2 = 1 + 1.5 * ct
        r = np.maximum(1 - 1 / b2, 1e-12)
        t = np.sqrt(-2 * b2 * np.log(1 - rng.random(len(todo))))
        new = np.where(wide, z, t - ct)
        acc = np.where(wide, (ct + z) / (ct + 6), np.exp(-0.5 * r * (t - ct / r) ** 2))
        ok = rng.random(len(todo)) < acc
        u[todo[ok]] = new[ok]
        todo = todo[~ok]
    return -a * u


def _facet_delta(y, sin_in, a, rng):
    """Delta after a mirror reflection from a random facet, and the outgoing
    cosine x (negative: into the surface)."""
    p1 = _sample_slope(y, sin_in, a, rng)
    p2 = a * rng.standard_normal(len(y))
    # d = (sin_in, 0, -y); facet normal ~ (p1, p2, 1)
    f = 2 * (y - sin_in * p1) / (1 + p1 * p1 + p2 * p2)
    return np.stack([f * p1, f * p2], axis=1), f - y


@lru_cache(maxsize=1)
def _sum_table():
    """log of S(g, Q) = sum_{m>=1} Pois(m; g) exp(-Q / m) / m on a grid in
    (log g, sqrt Q)."""
    lg = np.linspace(math.log(1e-8), math.log(400.0), 400)
    sq = np.linspace(0.0, 60.0, 600)
    m = np.arange(1, 700, dtype=float)
    lf = np.cumsum(np.log(m))
    g = np.exp(lg)
    w = m[None, :] * lg[:, None] - g[:, None] - lf[None, :] - np.log(m)[None, :]
    top = w.max(axis=1, keepdims=True)
    out = np.empty((len(lg), len(sq)))
    for k, q in enumerate(sq):
        t = w - q * q / m[None, :]
        top = t.max(axis=1, keepdims=True)
        out[:, k] = top[:, 0] + np.log(np.exp(t - top).sum(axis=1))
    return lg, sq, out


def _log_sum(g, q):
    """log S(g, Q); the large-g limit log(exp(-Q / g) / g) beyond the table."""
    lg, sq, tab = _sum_table()
    big = g >= math.exp(lg[-1])
    u = np.clip((np.log(np.clip(g, 1e-300, None)) - lg[0]) / (lg[1] - lg[0]), 0, len(lg) - 1.000001)
    v = np.sqrt(q) / sq[1]
    i, j = u.astype(int), np.minimum(v, len(sq) - 1.000001).astype(int)
    fu, fv = u - i, np.minimum(v, len(sq) - 1.000001) - j
    r = ((1 - fu) * ((1 - fv) * tab[i, j] + fv * tab[i, j + 1])
         + fu * ((1 - fv) * tab[i + 1, j] + fv * tab[i + 1, j + 1]))
    r = np.where(v > len(sq) - 1, -np.inf, r)
    with np.errstate(divide="ignore", over="ignore"):
        lim = -q / np.maximum(g, 1e-300) - np.log(np.maximum(g, 1e-300))
    return np.where(big, lim, r)


def diffuse_density(delta, cos_in, energy, sigma, corr) -> np.ndarray:
    """dP / d^2 Delta of the diffuse reflection for reflectivity 1 (eq. A97
    times x, not normalized over the hemisphere). delta: (n, 2), change of
    the tangential direction, first axis along the incident photon's."""
    y = np.asarray(cos_in, dtype=float)
    tx = np.sqrt(1 - y * y) + delta[:, 0]
    x2 = 1 - tx * tx - delta[:, 1] ** 2
    ok = x2 > 0
    x = np.sqrt(np.where(ok, x2, 1.0))
    q = np.sum(delta**2, axis=1)
    s2 = (2 * np.pi * energy / HC * corr) ** 2
    g = roughness_g(energy, y, sigma, x)
    f = (q + (x + y) ** 2) ** 2 / (4 * (x + y) ** 2 * x * y)
    return np.where(ok, f * s2 / (4 * np.pi) * np.exp(_log_sum(g, q * s2 / 4)), 0.0)


def _facet_density(delta, y, tau):
    """Density per d^2 Delta of _facet_delta, for outgoing directions."""
    s_in = np.sqrt(1 - y * y)
    tx = s_in + delta[:, 0]
    x2 = 1 - tx * tx - delta[:, 1] ** 2
    ok = x2 > 0
    x = np.sqrt(np.where(ok, x2, 1.0))
    q = np.sum(delta**2, axis=1)
    v = 2 / tau**2 * (x + y) ** 2
    f = (q + (x + y) ** 2) ** 2 / (4 * (x + y) ** 2 * x * y)
    a = math.sqrt(2) / tau
    c = np.minimum(y / np.maximum(s_in * a, 1e-300), 1e6)
    z = np.maximum(s_in * a, y / 1e6) * (c * _phi(c) + _pdf(c)) / y
    return np.where(ok, f * np.exp(-q / (2 * v)) / (2 * np.pi * v) / z, 0.0)


def sample_diffuse(energy, cos_in, sigma, corr, rng, g_facet: float = 100.0,
                   n_chain: int = 20):
    """Outgoing directions (sin cos phi, sin sin phi, cos) of diffusely
    reflected photons in the frame (t, n x t, n), t the tangential direction
    of the incident photon. Arrays of energies [eV] and incident cosines;
    sigma, corr: rms height and correlation length [m]."""
    y = np.clip(np.asarray(cos_in, dtype=float), 1e-9, 1.0)
    e = np.broadcast_to(np.asarray(energy, dtype=float), y.shape)
    s_in = np.sqrt(1 - y * y)
    a = math.sqrt(2) * sigma / corr
    delta, x = _facet_delta(y, s_in, a, rng)
    for _ in range(1000):
        bad = np.nonzero(x <= 0)[0]
        if len(bad) == 0:
            break
        delta[bad], x[bad] = _facet_delta(y[bad], s_in[bad], a, rng)
    k = np.nonzero(roughness_g(e, y, sigma) < g_facet)[0]
    if len(k):
        yk, ek, sk = y[k], e[k], s_in[k]
        tau = corr / sigma
        s2 = (2 * np.pi * ek / HC * corr) ** 2
        wide = 1.7                   # broader facets for the tails at finite g
        w2 = np.sqrt(2 * np.maximum(1.0, roughness_g(ek, yk, sigma)) / s2)

        def ratio(d):
            t = diffuse_density(d, yk, ek, sigma, corr)
            h = (_facet_density(d, yk, tau) + _facet_density(d, yk, tau / wide) + np.exp(
                -0.5 * np.sum(d**2, axis=1) / w2**2) / (2 * np.pi * w2**2)) / 3
            return np.where(t > 0, t / np.where(h > 0, h, 1.0), 0.0)

        cur = delta[k]
        r_cur = ratio(cur)
        for _ in range(n_chain):
            pick = rng.integers(0, 3, len(k))
            new, x_new = _facet_delta(yk, sk, np.where(pick == 1, wide * a, a), rng)
            gauss = pick == 2
            new[gauss] = (w2[:, None] * rng.standard_normal((len(k), 2)))[gauss]
            # facet proposals into the surface are not outgoing directions
            r_new = np.where(gauss | (x_new > 0), ratio(new), 0.0)
            take = rng.random(len(k)) * r_cur < r_new
            cur[take], r_cur[take] = new[take], r_new[take]
        delta[k] = cur
    tx, ty = s_in + delta[:, 0], delta[:, 1]
    return np.stack([tx, ty, np.sqrt(np.clip(1 - tx * tx - ty * ty, 1e-24, None))], axis=1)
