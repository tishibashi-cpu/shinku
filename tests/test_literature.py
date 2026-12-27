"""Formulas against their sources, typed again from the papers and evaluated another way."""

import math
import warnings

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.integrate import quad  # noqa: E402
from scipy.special import i0, kv  # noqa: E402

from shinku.kagero import touschek  # noqa: E402
from shinku.kagero.scatter import bremsstrahlung  # noqa: E402
from shinku.kiryu.conductance import tube_transmission  # noqa: E402
from shinku.kosen import facets  # noqa: E402
from shinku.kosen.optics import HC, Layer, fresnel, refractive_index  # noqa: E402
from shinku.kosen.roughness import diffuse_density  # noqa: E402
from shinku.kosen.spectrum import number_pdf, pi_fraction, power_pdf  # noqa: E402
from shinku.kosen.water import HEAT_CAPACITY, conductivity, viscosity, water_film  # noqa: E402


def test_angles_of_schwinger():
    """The power at the angle X = gamma psi, before the integration over the energy."""
    def total(x, power):
        q = 1 + x * x
        k = [quad(lambda u, n=n: u**power * kv(n, u)**2, 0, 40, limit=300)[0] for n in (2 / 3, 1 / 3)]
        return (2 * q**-1.5)**(power + 1) * q**2 * (k[0] + x * x / q * k[1])
    for pdf, power in ((power_pdf, 2), (number_pdf, 1)):
        r = [total(x, power) / pdf(x) for x in (0.0, 0.3, 1.0, 5.0)]
        assert r == pytest.approx([r[0]] * 4, rel=1e-6)
        assert quad(pdf, -np.inf, np.inf)[0] == pytest.approx(1)


def test_angles_of_jackson():
    """Classical Electrodynamics, 3rd ed., equation 14.80, and seven times more power in the
    plane of the orbit than across it."""
    x = np.array([0.3, 1.0, 5.0])
    q = 1 + x * x
    assert power_pdf(x) / power_pdf(0.0) == pytest.approx(q**-2.5 * (1 + 5 / 7 * x * x / q))
    pi = quad(lambda u: power_pdf(u) * pi_fraction(u, "power"), -np.inf, np.inf)[0]
    assert pi == pytest.approx(1 / 8)


def test_tubes_against_the_integral_equation_of_clausing():
    def transmission(x, n=1000):                    # x: length / radius
        z, edge = (np.arange(n) + 0.5) * x / n, np.arange(n + 1) * x / n
        end = lambda u: (u * u + 2) / (2 * np.sqrt(u * u + 4)) - u / 2      # noqa: E731
        g = np.sign(edge - z[:, None]) * (0.5 - end(np.abs(edge - z[:, None])))
        f = np.linalg.solve(np.eye(n) - np.diff(g, axis=1), end(x - z))
        ring = np.diff(edge * np.sqrt(edge**2 + 4) / 4 - edge**2 / 4)
        return 1 + x * x / 2 - x / 2 * np.sqrt(x * x + 4) + 2 * ring @ f
    for x in (0.5, 2, 10, 50):
        assert tube_transmission(x, 2) == pytest.approx(transmission(x), rel=1.5e-3)


def test_function_of_piwinski():
    """DESY 98-179, equation 42."""
    def inside(t, tm, b1, b2):
        r = t / tm / (1 + t)
        return ((2 + 1 / t)**2 * (r - 1) + 1 - 1 / np.sqrt(r) - (4 + 1 / t) * np.log(r) / (2 * t)
                ) * np.exp(-b1 * t) * i0(b2 * t) * np.sqrt(t / (1 + t))
    for tm, b1, b2 in ((5e-5, 300.0, 250.0), (1e-4, 30.0, 20.0), (1e-5, 3000.0, 1000.0)):
        f = quad(lambda u: inside(np.exp(u), tm, b1, b2) * np.exp(u), np.log(tm) + 1e-12,
                 np.log(30 / (b1 - b2) + tm), limit=500)[0]
        assert touschek._function(*(np.array([v]) for v in (tm, b1, b2)))[0] == pytest.approx(
            f, rel=1e-6)


def test_bremsstrahlung_of_tsai():
    """Rev. Mod. Phys. 46, 815, equation 3.83 with 3.3 as in the erratum; for one atom of oxygen."""
    a, z, r_e = 1 / 137.035999, 8, 2.8179403e-15
    n = np.arange(1, 100001.0)
    f = (a * z)**2 * np.sum(1 / (n * (n * n + (a * z)**2)))
    rad, rad2 = np.log(184.15 * z**(-1 / 3)), np.log(1194 * z**(-2 / 3))
    sigma = 4 * a * r_e**2 * quad(lambda y: ((4 / 3 - 4 / 3 * y + y * y) * (z * z * (rad - f) + z * rad2)
                                             + (1 - y) * (z * z + z) / 9) / y, 0.007, 1)[0]
    assert bremsstrahlung(0.007, "O") == pytest.approx(sigma, rel=1e-5)


def test_copper_mirrors_of_henke():
    """At. Data Nucl. Data Tables 54, 181, reflectivity in table III from f1, f2 in table I."""
    angle = np.array([5, 20, 50, 125, 400]) * 1e-3
    for e, f1, f2, percent in ((277.0, 17.74, 8.95, (97.3, 89.7, 75.6, 40.3, 0.226)),
                               (929.7, 0.13, 12.91, (71.4, 24.8, 2.62, 7.64e-2, 6.18e-4)),
                               (8047.8, 27.04, 0.61, (95.5, 0.106, 2.43e-3, 6.01e-5, 4.83e-7))):
        d = refractive_index(Layer("Cu", 8.96), np.array([e]), lambda a, f1=f1, f2=f2: (
            np.array([10.0, 1e4, 2e4, 3e4]), np.full(4, f1), np.full(4, f2)))
        assert 100 * fresnel([d], [], e, angle) == pytest.approx(np.array(percent), rel=0.01)


def test_recursion_of_parratt():
    """Phys. Rev. 95, 359, equations 7 and 8; for small angles."""
    delta, thickness = np.array([4e-4 + 1e-5j, 9e-4 + 2e-4j, 1.5e-3 + 4e-4j]), [2e-9, 5e-9]
    for angle in (5e-3, 2e-2, 5e-2):
        f = np.sqrt(angle**2 - 2 * np.r_[0, delta])            # 1 - n = delta - i beta there
        f = np.where(f.imag > 0, -f, f)
        a = np.exp(-1j * np.pi * 1000.0 / HC * f * np.array([0, *thickness, 0]))
        r = 0.0
        for n in (2, 1, 0):
            q = (f[n] - f[n + 1]) / (f[n] + f[n + 1])
            r = a[n]**4 * (r + q) / (r * q + 1)
        assert fresnel(np.conj(delta), thickness, 1000.0, angle) == pytest.approx(
            abs(r)**2, rel=0.01)


def test_diffuse_light_of_dugan_and_sagan():
    """Phys. Rev. Accel. Beams 20, 020708, equation A97, per solid angle."""
    s, slope, corr = 300.0, 0.05, 5e-6                         # s = k T, sigma / T
    for out, phi in ((0.08, 0.06), (0.03, 0.0), (0.2, -0.1)):
        y, x, zeta = math.sin(0.05), math.sin(out), math.cos(phi)
        h = math.sqrt((1 - x * x) * (1 - y * y))
        q, g = 2 - x * x - y * y - 2 * h * zeta, (s * slope * (x + y))**2
        series = sum(math.exp(m * math.log(g) - math.lgamma(m + 1) - g - q * s * s / 4 / m) / m
                     for m in range(1, 200))
        p = s * s / (4 * math.pi * y) * (1 + x * y - h * zeta)**2 / (x + y)**2 * series
        delta = np.array([[math.cos(out) * zeta - math.cos(0.05), math.cos(out) * math.sin(phi)]])
        ours = diffuse_density(delta, np.array([y]), np.array([HC * s / (2 * np.pi * corr)]),
                               slope * corr, corr)[0] * x
        assert ours == pytest.approx(p, rel=2e-3)


def test_shadows_of_smith():
    """IEEE Trans. Antennas Propag. 15, 668, equation 21; mu = cot(angle to the normal)."""
    for w, grazing in ((0.03, 0.02), (0.1, 0.05), (0.02, 0.05)):
        mu = math.tan(grazing)
        lam = 0.5 * (math.sqrt(2 / math.pi) * w / mu * math.exp(-mu * mu / 2 / w / w)
                     - math.erfc(mu / math.sqrt(2) / w))
        assert facets.smith_lambda(math.sin(grazing), w) == pytest.approx(lam, rel=1e-4)
        assert facets.smith_lambda(-math.sin(grazing), w) == pytest.approx(-1 - lam, rel=1e-4)


def test_water_of_the_heat_atlas():
    """VDI Heat Atlas G1, equations 26, 27, 29, 30 and 37, for a long pipe at a constant wall
    temperature."""
    pr = viscosity(30) * HEAT_CAPACITY / conductivity(30)

    def nusselt(re, xi):
        return xi / 8 * re * pr / (1 + 12.7 * math.sqrt(xi / 8) * (pr**(2 / 3) - 1))
    per_flow = water_film(20.0, 0.01).reynolds / 20
    for re in (2301.0, 4000.0, 7000.0, 9999.0):
        g = (re - 2300) / 7700
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = water_film(re / per_flow, 0.01)
        # the book rounds the friction factor at Re = 1e4 to 0.0308
        assert w.nusselt == pytest.approx((1 - g) * 3.66 + g * nusselt(1e4, 0.0308), rel=2e-3)
    for re in (10001.0, 5e4, 5e5):
        want = nusselt(re, (1.8 * math.log10(re) - 1.5)**-2)
        assert water_film(re / per_flow, 0.01).nusselt == pytest.approx(want)


def test_long_and_short_tubes_of_berman():
    """J. Appl. Phys. 36, 3356: the series join the formula."""
    for x in (1e-2, 2e3):
        a, b = (tube_transmission(x * s, 2) for s in (1 - 1e-9, 1 + 1e-9))
        assert a == pytest.approx(b, rel=1e-6)
