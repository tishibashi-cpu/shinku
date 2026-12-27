import math

import numpy as np
import pytest

from shinku.kosen.facets import (
    FacetReflectivity,
    facet_scatter,
    facet_walk,
    smith_lambda,
)
from shinku.kosen.optics import Reflectivity
from shinku.kosen.reflect import Surface, reflect_light
from shinku.kosen.scene import Scene
from test_reflect import _box, _constant, _hits

SIGMA, CORR = 0.4e-6, 5e-6
A = math.sqrt(2) * SIGMA / CORR


def _falling(a0=0.05):
    """Reflectivity that falls with the angle and the energy."""
    e, a = np.geomspace(10, 1e5, 60), np.geomspace(1e-5, np.pi / 2, 300)
    return Reflectivity(e, a, np.exp(-a[None, :] / (a0 * (1000 / e[:, None]) ** 0.5)))


def test_smith_lambda():
    z = np.array([0.01, 0.1, 0.5])
    p = np.linspace(-12 * A, 12 * A, 200_001)
    dens = np.exp(-0.5 * (p / A) ** 2) / (A * math.sqrt(2 * math.pi))
    for c, lam in zip(z, smith_lambda(z, A)):
        # definition: integral of the slopes steeper than the ray
        mu = c / math.sqrt(1 - c * c)
        num = np.sum(np.clip(p - mu, 0, None) * dens) * (p[1] - p[0]) / mu
        assert lam == pytest.approx(num, rel=1e-3, abs=1e-6)
    assert np.allclose(smith_lambda(-z, A), -1 - smith_lambda(z, A))


@pytest.mark.parametrize("y", [0.005, 0.05, 0.6])
def test_walk(y):
    """All rays leave upwards, and the part leaving after one reflection is
    the integral over the facets with the shadowing of both directions."""
    n = 200_000
    count = np.zeros(n, dtype=int)
    d, left = facet_walk(np.full(n, y), A, np.random.default_rng(1),
                         lambda i, c: np.add.at(count, i, 1))
    assert left.all() and np.all(d[:, 2] > 0)
    assert np.allclose(np.linalg.norm(d, axis=1), 1)
    s = math.sqrt(1 - y * y)
    p = np.linspace(-7 * A, 7 * A, 1201)
    p1, p2 = np.meshgrid(p, p, indexing="ij")
    w = np.clip(y - s * p1, 0, None) * np.exp(-0.5 * (p1**2 + p2**2) / A**2)
    z = 2 * (y - s * p1) / (1 + p1**2 + p2**2) - y
    lam_in, lam_out = smith_lambda(y, A), smith_lambda(np.where(z > 0, z, 1.0), A)
    once = np.sum(w * (z > 0) * (1 + lam_in) / (1 + lam_in + lam_out)) / w.sum()
    assert np.mean(count == 1) == pytest.approx(once, abs=4 * 0.5 / math.sqrt(n))


def test_table_and_scatter():
    r = _falling()
    eff = FacetReflectivity(r, SIGMA, CORR, n_angle=40)
    rng = np.random.default_rng(2)
    n = 100_000
    for e, angle in ((100.0, 0.01), (1000.0, 0.03), (5000.0, 0.005)):
        w = np.ones(n)

        def reflect(i, c):
            w[i] *= r(e, np.arcsin(c))
        d, _ = facet_walk(np.full(n, math.sin(angle)), A, rng, reflect)
        mean, err = w.mean(), w.std() / math.sqrt(n)
        assert eff.diffuse(e, angle) == pytest.approx(mean, abs=4 * err + 0.01 * mean)
        # the importance sampling leaves the mean and the directions unchanged
        d2, f = facet_scatter(np.full(n, e), np.full(n, math.sin(angle)), eff, rng)
        assert f.mean() == pytest.approx(1, abs=4 * f.std() / math.sqrt(n) + 0.01)
        z1, z2 = np.sum(w * d[:, 2]) / w.sum(), np.sum(f * d2[:, 2]) / f.sum()
        assert z2 == pytest.approx(z1, rel=0.02)


def test_smooth_limits():
    # nothing absorbed: nothing lost; small g: the smooth surface; small
    # slopes: the smooth surface's reflectivity at any g
    one = FacetReflectivity(_constant(1.0), SIGMA, CORR, n_angle=10)
    assert np.allclose(one(1000.0, np.array([0.001, 0.03, 1.0])), 1, atol=0.01)
    r = _falling()
    low = FacetReflectivity(r, 1e-10, 1e-9, n_angle=10)
    assert low(100.0, 0.01) == pytest.approx(r(100.0, 0.01), rel=1e-3)
    flat = FacetReflectivity(r, 1e-6, 1e-2, n_angle=200)
    assert flat(5000.0, 0.03) == pytest.approx(r(5000.0, 0.03), rel=0.01)


def test_traced_surface():
    """Rays on an explicit Gaussian surface."""
    res, nx, ny = 10, 700, 240                # points per correlation length
    a, sig = 0.1, 0.1 / math.sqrt(2)          # corr = 1
    rng = np.random.default_rng(3)
    kx, ky = 2 * np.pi * np.fft.fftfreq(nx, 1 / res), 2 * np.pi * np.fft.rfftfreq(ny, 1 / res)
    amp = np.exp(-(kx[:, None] ** 2 + ky[None, :] ** 2) / 8)
    z = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((nx, ny))) * amp, s=(nx, ny))
    z *= sig / z.std()
    x, y = np.meshgrid(np.arange(nx) / res, np.arange(ny) / res, indexing="ij")
    k = np.arange(nx * ny).reshape(nx, ny)
    p, q, r_, s_ = (v.ravel() for v in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    scene = Scene()
    scene.add_mesh(np.c_[x.ravel(), y.ravel(), z.ravel()],
                   np.r_[np.c_[p, q, r_], np.c_[p, r_, s_]])
    n, c = 60_000, 0.05
    top = z.max() + 1e-3
    o = np.c_[rng.uniform(2, 50, n), rng.uniform(4, 20, n), np.full(n, top)]
    d = np.tile([math.sqrt(1 - c * c), 0, -c], (n, 1))
    keep = o[:, 0] + 2 * top / c < nx / res - 5
    o, d = o[keep], d[keep]
    refl = _falling(0.1)
    w, live, up = np.ones(len(o)), np.arange(len(o)), np.zeros(len(o), dtype=bool)
    skip = None
    for _ in range(50):
        h = scene.trace(o, d, skip=skip)
        m = h.object >= 0
        up[live[~m]] = d[~m, 2] > 0
        live = live[m]
        if len(live) == 0:
            break
        nn = np.where(h.normal[m, 2:] < 0, -h.normal[m], h.normal[m])
        cosi = np.clip(-np.sum(d[m] * nn, axis=1), 0, 1)
        w[live] *= refl(1000.0, np.arcsin(cosi))
        o, d = o[m] + h.t[m, None] * d[m], d[m] + 2 * cosi[:, None] * nn
        skip = (h.object[m], h.prim[m])
    assert up.mean() > 0.995
    model = FacetReflectivity(refl, a / math.sqrt(2), 1.0, n_angle=40)
    assert model.diffuse(1000.0, math.asin(c)) == pytest.approx(w[up].mean(), rel=0.08)
    assert refl(1000.0, math.asin(c)) > 1.5 * w[up].mean()


def test_conservation_in_a_closed_box():
    wall = _box()
    h = _hits(wall, [[0.5, 0.5, 0.5]] * 3, [[1, 0.2, 0.1], [0.1, 0.9, 0.3], [0.2, 0.1, -1]])
    s = Surface(_falling(2.0), sigma=SIGMA, corr=CORR, model="facet")
    r = reflect_light(h, wall, s, n_photons=40_000)
    tot, err = r.total(np.ones(3, bool), np.ones(len(r.power), bool))
    assert r.reflected_power > 0.3
    assert abs(tot + r.lost_power - 3.0) < 5 * err + 2e-3
    with pytest.raises(ValueError):
        Surface(_constant(0.5), model="other")
