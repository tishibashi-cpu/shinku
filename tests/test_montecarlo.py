"""Tests of the Monte Carlo direct light against theory and the quadrature."""

import math

import numpy as np
import pytest

from shinku.kosen import spectrum
from shinku.kosen.direct import E_CHARGE, direct_light
from shinku.kosen.optics import Reflectivity
from shinku.kosen.reflect import Surface, reflect_light
from shinku.kosen.scene import Scene
from shinku.kosen.sources import build_sources, power_per_length
from shinku.kosen.wall import Wall
from test_beam import _beam, _far_wall
from test_sources import _table


def _case(edge=-5.0):
    """A bend and a flat wall 10 m behind it, from z = edge upwards."""
    L, th = 2.0, 0.05
    t = _table([("BEND", {"L": L, "ANGLE": th}), ("DRIFT", {"L": 20.0})])
    src, _ = build_sources(t)
    n = np.array([math.cos(th), math.sin(th), 0.0])
    q = np.array([math.sin(th) * L / th, (1 - math.cos(th)) * L / th, 0.0]) + 10.0 * n
    a, ez = np.cross([0, 0, 1.0], n), np.array([0, 0, 1.0])
    c = [q + 5.0 * u * a + v * ez for u, v in ((-1, edge), (1, edge), (1, 5.0), (-1, 5.0))]
    return t, src, Wall(np.array(c), np.array([[0, 1, 2], [0, 2, 3]])), q, a


def test_samples_of_angle_and_energy():
    u = (np.arange(400000) + 0.5) / 400000
    for kind, cdf in (("power", spectrum.power_cdf), ("number", spectrum.number_cdf)):
        x = spectrum.sample_x(u, kind)
        assert np.allclose(cdf(x), u, atol=1e-7)
    # mean of xi over the number spectrum: sum of both polarizations = mean_xi
    m = {p: spectrum.sample_xi(u, "number", np.full(len(u), p)).mean() for p in (False, True)}
    for x in (0.0, 0.7, 3.0):
        f = spectrum.pi_fraction(x, "number")
        assert (1 - f) * m[False] + f * m[True] == pytest.approx(spectrum.mean_xi(x), rel=2e-5)
    # <xi> over the power spectrum = <xi^2> / <xi> over the number spectrum
    for p in (False, True):
        m2 = (spectrum.sample_xi(u, "number", np.full(len(u), p)) ** 2).mean()
        assert spectrum.sample_xi(u, "power", np.full(len(u), p)).mean() == \
            pytest.approx(m2 / m[p], rel=1e-4)


@pytest.mark.parametrize("sequence", ["random", "halton"])
def test_power_number_and_profiles(sequence):
    t, src, wall, q, a = _case()
    n = 200_000
    h = direct_light(src, t, wall, method="montecarlo", n_photons=n, sequence=sequence)
    d = direct_light(src, t, wall)
    p, err = h.total(np.ones(len(h), dtype=bool))
    assert 0 < err < 0.005 * p
    assert abs(p + h.lost_power - d.power.sum() - d.lost_power) < 4 * err
    assert h.photons.sum() + h.lost_photons == \
        pytest.approx(d.photons.sum() + d.lost_photons, rel=0.01)
    assert np.allclose(h.power, h.photons * h.energy * E_CHARGE)
    assert h.power.max() < 2.5 * p / n * 1.001          # no large weights
    # shares of the power by position, along and across the orbit plane
    for ax, cuts in ((a, 4), (np.array([0, 0, 1.0]), 6)):
        zh, zd = (h.point - q) @ ax, (d.point - q) @ ax
        o = np.argsort(zd)
        lim = zd[o][np.searchsorted(np.cumsum(d.power[o]), np.arange(1, cuts) / cuts * p)]
        for z in lim:
            v, e = h.total(zh < z)
            assert abs(v - d.power[zd < z].sum()) < 4 * e + 0.02 * p
    if sequence == "halton":                               # better than its error estimate
        assert abs(p + h.lost_power - d.power.sum() - d.lost_power) < 0.3 * err


def test_error_estimate():
    t, src, wall, q, _ = _case()
    v = np.array([h.total((h.point - q)[:, 2] > 1e-3) for h in (
        direct_light(src, t, wall, method="montecarlo", n_photons=4000, seed=s)
        for s in range(60))])
    assert v[:, 0].std(ddof=1) == pytest.approx(v[:, 1].mean(), rel=0.3)
    d = direct_light(src, t, wall, n_power=200, n_number=200)
    exact, zero = d.total((d.point - q)[:, 2] > 1e-3)
    assert zero == 0.0
    assert abs(v[:, 0].mean() - exact) < 4 * v[:, 1].mean() / math.sqrt(60) + 0.005 * exact


def test_beam():
    # cut at an edge: independent of the Gauss-Hermite quadrature
    t, src, wall, _, _ = _case(edge=5e-4)
    b = _beam(len(src.s), sy=2e-4, syp=1e-4)
    b.sigma5[:, 2, 3] = b.sigma5[:, 3, 2] = -0.6 * 2e-8
    d = direct_light(src, t, wall, beam=b).power.sum()
    h = direct_light(src, t, wall, beam=b, method="montecarlo", n_photons=400_000)
    p, err = h.total(np.ones(len(h), dtype=bool))
    assert abs(p - d) < 4 * err + 0.002 * d
    # a quadrupole with the orbit on its axis: all the light is from the beam size
    k1, sx, sy = 0.5, 1e-3, 5e-4
    t = _table([("QUAD", {"L": 1.0, "K1": k1})])
    t.geometry[:, 0] = t.s
    src, _ = build_sources(t)
    h = direct_light(src, t, _far_wall(), beam=_beam(len(src.s), sx=sx, sy=sy),
                     method="montecarlo", n_photons=200_000)
    p, err = h.total(np.ones(len(h), dtype=bool))
    exact = power_per_length(t.gamma, k1**2 * (sx**2 + sy**2))
    assert err < 0.01 * exact
    assert abs(p + h.lost_power - exact) < 4 * err


def test_reflection_of_single_photons():
    t, src, wall, _, _ = _case()
    scene = Scene.from_wall(wall)
    e = np.geomspace(1.0, 1e6, 200)
    ang = np.linspace(0.0, math.pi / 2, 20)
    refl = Reflectivity.from_table(e, ang, np.repeat((0.9 / (1 + e / 3000.0))[:, None], 20, 1))
    s = Surface(refl)
    r = {}
    for m in ("auto", "montecarlo"):
        h = direct_light(src, t, scene, method=m, n_photons=300_000)
        r[m] = reflect_light(h, scene, s, n_photons=20_000)
    x, y = r["auto"], r["montecarlo"]
    assert y.reflected_power == pytest.approx(x.reflected_power, rel=0.01)
    assert y.reflected_photons == pytest.approx(x.reflected_photons, rel=0.01)
    assert y.total(np.ones(len(y.first), bool), np.ones(len(y.power), bool))[1] > 0


def test_bad_arguments():
    t, src, wall, _, _ = _case()
    with pytest.raises(ValueError):
        direct_light(src, t, wall, method="mc")
    with pytest.raises(ValueError):
        direct_light(src, t, wall, method="montecarlo", sequence="sobol")
