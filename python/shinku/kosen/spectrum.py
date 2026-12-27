"""Angular distribution of synchrotron radiation about the orbit plane.

X = gamma * psi, with psi the angle out of the plane of the orbit (the plane
spanned by the orbit direction and its curvature vector). Integrated over
photon energy, the distributions per unit X are (Jackson, Classical
Electrodynamics, 3rd ed., sec. 14.6; the photon number follows from the same
Bessel-function form with int_0^inf t K_nu(t)^2 dt = pi nu / (2 sin pi nu)):

  power   p(X) = (21/32) (1+X^2)^(-5/2) [1 + (5/7) X^2 / (1+X^2)]
  number  n(X) = (2/(5 pi)) (2 + 3 X^2) / (1+X^2)^2

both normalized to 1 over -inf < X < inf. The first term of p is the
polarization in the orbit plane (sigma), the second the perpendicular one
(pi). The number distribution has a 1/X^2 tail of very soft photons.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


def power_pdf(x):
    """Distribution of the power over X' = gamma psi (all photon energies; integral 1)."""
    x2 = np.square(x)
    return (21.0 / 32.0) * (1 + x2) ** -2.5 * (1 + (5.0 / 7.0) * x2 / (1 + x2))


def number_pdf(x):
    """Distribution of the photons over X' = gamma psi (all photon energies; integral 1)."""
    x2 = np.square(x)
    return (2.0 / (5.0 * math.pi)) * (2 + 3 * x2) / (1 + x2) ** 2


def power_cdf(x):
    """Fraction of the power at X' < x."""
    x = np.asarray(x, dtype=float)
    q = 1 + x * x
    with np.errstate(invalid="ignore", over="ignore"):
        a = x * (2 * x * x + 3) / (3 * q**1.5)          # int_0^x (1+t^2)^(-5/2)
        b = x**3 * (2 * x * x + 5) / (15 * q**2.5)      # int_0^x t^2 (1+t^2)^(-7/2)
        out = 0.5 + (21.0 / 32.0) * (a + (5.0 / 7.0) * b)
    return np.where(np.isinf(x), np.where(x > 0, 1.0, 0.0), out)


def number_cdf(x):
    """Fraction of the photons at X' < x."""
    x = np.asarray(x, dtype=float)
    at = np.arctan(x)
    with np.errstate(invalid="ignore"):
        r = np.where(np.isinf(x), 0.0, x / (1 + x * x))
    return 0.5 + (2.0 / (5.0 * math.pi)) * (2 * at + 0.5 * (at - r))


def strata(n_power: int = 24, n_number: int = 48, x_max: float = 1e3,
           tail_factor: float = 1.5):
    """Strata in X for the deterministic quadrature of the opening angle.

    The edges are the union of n_power equal-power and n_number
    equal-number quantiles (both distributions are resolved), the last of
    each leaving 1/(n + 2) of its distribution outside. Beyond the largest
    of these edges, strata grow geometrically by tail_factor up to x_max,
    and the last one reaches infinity. Returns (nodes, power weights,
    number weights): each weight is the exact integral of the distribution
    over its stratum (they sum to 1), and the node is the stratum's median
    in photon number.
    """
    if n_power % 2 or n_number % 2:
        raise ValueError("n_power and n_number must be even (symmetric strata)")
    edges = set()
    for cdf, n in ((power_cdf, n_power), (number_cdf, n_number)):
        half = n // 2
        edges |= {_inverse(cdf, v) for v in 0.5 + 0.5 * np.arange(half + 1) / (half + 1)}
    edges = sorted(edges)
    x = edges[-1]
    while x * tail_factor < x_max:
        x *= tail_factor
        edges.append(x)
    edges.append(math.inf)
    pos = np.array(edges)
    lo, hi = pos[:-1], pos[1:]
    wp = power_cdf(hi) - power_cdf(lo)
    wn = number_cdf(hi) - number_cdf(lo)
    nodes = np.array([_inverse(number_cdf, 0.5 * (number_cdf(a) + number_cdf(b)))
                      for a, b in zip(lo, hi)])
    nodes = np.r_[-nodes[::-1], nodes]
    return nodes, np.r_[wp[::-1], wp], np.r_[wn[::-1], wn]


def _inverse(cdf, value, lo=-1e9, hi=1e9):
    for _ in range(200):
        mid = 0.5 * (lo + hi) if abs(hi - lo) > 1e-300 else lo
        if cdf(mid) < value:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


# ---- photon energy at a given angle -------------------------------------
#
# At the angle X the spectrum depends on xi = (E / 2 E_c) (1 + X^2)^(3/2):
# photon number per d xi ~ xi [K_2/3(xi)^2 + X^2 / (1 + X^2) K_1/3(xi)^2],
# power ~ xi times that (Jackson, sec. 14.6). The two terms are the sigma
# and pi polarizations; integrated over xi they are in the ratio
# 1 : (5/7) X^2 / (1 + X^2) in power and 1 : X^2 / (2 (1 + X^2)) in number.


def energy_scale(critical_energy, x):
    """Photon energy at xi = 1, 2 E_c (1 + X^2)^(-3/2)."""
    return 2.0 * np.asarray(critical_energy) * (1 + np.square(x)) ** -1.5


def mean_xi(x):
    """Mean of xi over the photons at the angle X (mean energy: times
    ``energy_scale``)."""
    return (4 / (15 * math.sqrt(3)) * power_pdf(x) / number_pdf(x)
            * (1 + np.square(x)) ** 1.5)


def pi_fraction(x, kind: str):
    """Fraction of the power or of the photon number in the pi polarization."""
    r = np.square(x) / (1 + np.square(x)) * {"power": 5.0 / 7.0, "number": 0.5}[kind]
    return r / (1 + r)


def bessel_k(nu: float, x):
    """K_nu(x) from its integral representation (x > 0)."""
    x = np.asarray(x, dtype=float)
    top = np.arccosh(1 + 700.0 / x.min())
    t = np.linspace(0.0, top, 4001)
    w = np.full(len(t), t[1])
    w[0] *= 0.5
    return np.exp(-np.multiply.outer(x, np.cosh(t))) @ (w * np.cosh(nu * t))


@lru_cache(maxsize=4)
def xi_grid(n: int = 800, xi_min: float = 1e-9, xi_max: float = 40.0):
    """Cells in xi with the normalized power and number of each
    polarization: (edges, {("power"|"number", "sigma"|"pi"): weights}). The
    cells are uniform in xi^(1/3) below 1 (the number spectrum of the sigma
    polarization is ~ xi^(-1/3)) and in xi above."""
    a = np.linspace(xi_min ** (1 / 3), 1.0, n // 2 + 1) ** 3
    edges = np.r_[a, np.linspace(1.0, xi_max, n - n // 2 + 1)[1:]]
    edges[0] = 0.0
    gx, gw = np.polynomial.legendre.leggauss(6)
    # nodes uniform in the cube root, which removes the singularity at 0
    c = np.cbrt(edges)
    u = 0.5 * (c[1:] + c[:-1])[:, None] + 0.5 * np.diff(c)[:, None] * gx
    w = 0.5 * np.diff(c)[:, None] * gw * 3 * u**2
    xi = u**3
    out = {}
    for pol, nu in (("sigma", 2 / 3), ("pi", 1 / 3)):
        k2 = bessel_k(nu, xi.ravel()).reshape(xi.shape) ** 2
        for kind, p in (("number", 1), ("power", 2)):
            v = np.sum(w * xi**p * k2, axis=1)
            out[kind, pol] = v / v.sum()
    return edges, out


@lru_cache(maxsize=None)
def _tails():
    """Fraction above every edge of ``xi_grid``, summed from the top: 1 minus the sum
    from the bottom would leave only rounding errors far above the critical energy."""
    edges, w = xi_grid()
    tails = {k: np.r_[np.cumsum(v[::-1])[::-1], 0.0] for k, v in w.items()}
    return np.cbrt(edges), {k: v / v[0] for k, v in tails.items()}


def fraction_above(xi, kind: str, pol: str):
    """Fraction of the photon "number" or "power" of one polarization
    ("sigma", "pi") at a given angle that lies above xi."""
    c, tails = _tails()
    return np.interp(np.cbrt(xi), c, tails[kind, pol])


# ---- random photons (inverse distributions of uniform numbers u in [0, 1)) --


@lru_cache(maxsize=None)
def _x_table(kind: str):
    theta = np.linspace(0.0, 0.5 * math.pi, 40001)
    c = 2 * {"power": power_cdf, "number": number_cdf}[kind](np.tan(theta)) - 1
    c[0], c[-1] = 0.0, 1.0
    return np.maximum.accumulate(c), theta


def sample_x(u, kind: str):
    """X = gamma psi from the power or the number distribution."""
    c, theta = _x_table(kind)
    v = 2 * np.asarray(u) - 1
    return np.sign(v) * np.tan(np.interp(np.abs(v), c, theta))


@lru_cache(maxsize=None)
def _xi_table(kind: str, pol: str):
    edges, w = xi_grid()
    c = np.cbrt(edges)
    k2 = np.r_[0.0, bessel_k({"sigma": 2 / 3, "pi": 1 / 3}[pol], edges[1:]) ** 2]
    # density in c = xi^(1/3) at the edges (0 at xi = 0)
    dens = 3 * c**2 * edges ** {"number": 1, "power": 2}[kind] * k2
    return c, dens, np.r_[0.0, np.cumsum(w[kind, pol])]


def sample_xi(u, kind: str, is_pi):
    """xi of photons at a given angle, from the power or the number spectrum
    of the sigma or (is_pi) the pi polarization. Exact weights of the cells of
    ``xi_grid``, linear density in xi^(1/3) inside each."""
    u = np.asarray(u)
    out = np.empty(len(u))
    for flag, pol in ((False, "sigma"), (True, "pi")):
        m = is_pi == flag
        c, dens, cum = _xi_table(kind, pol)
        k = np.clip(np.searchsorted(cum, u[m], side="right") - 1, 0, len(c) - 2)
        f = np.clip((u[m] - cum[k]) / np.maximum(cum[k + 1] - cum[k], 1e-300), 0.0, 1.0)
        a, b = dens[k], dens[k + 1]
        t = f * (a + b) / np.maximum(a + np.sqrt(a * a + (b * b - a * a) * f), 1e-300)
        out[m] = (c[k] + np.clip(t, 0.0, 1.0) * (c[k + 1] - c[k])) ** 3
    return out
