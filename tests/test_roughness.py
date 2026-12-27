import math

import numpy as np
import pytest

from shinku.kosen.optics import HC
from shinku.kosen.roughness import _facet_density, diffuse_density, roughness_g, sample_diffuse

SIGMA, CORR = 0.2e-6, 5.5e-6


def _grid(y, e, n=600):
    """Midpoint grid in the outgoing polar cosine x (stretched to grazing)
    and azimuth: Delta, d^2 Delta."""
    u = (np.arange(n) + 0.5) / n
    x = u**2
    dx = 2 * u / n
    ph = np.pi * ((np.arange(n) + 0.5) / n) ** 3
    dph = np.pi * 3 * ((np.arange(n) + 0.5) / n) ** 2 / n
    X, P = np.meshgrid(x, ph, indexing="ij")
    st = np.sqrt(1 - X**2)
    d = np.stack([(st * np.cos(P) - math.sqrt(1 - y * y)).ravel(), (st * np.sin(P)).ravel()], 1)
    area = (2 * X * dx[:, None] * dph[None, :]).ravel()     # both signs of phi
    return X.ravel(), P.ravel(), d, area


def _direct_a97(x, y, phi, e):
    """Eq. (A97) of Dugan and Sagan per solid angle, summed term by term."""
    k = 2 * math.pi * e / HC
    h = math.sqrt((1 - x * x) * (1 - y * y))
    g = (k * SIGMA * (x + y)) ** 2
    q = 2 - x * x - y * y - 2 * h * math.cos(phi)
    s2 = (k * CORR) ** 2
    tot, logt = 0.0, 0.0
    for m in range(1, 400):
        logt += math.log(g / m)
        tot += math.exp(logt - g - q * s2 / (4 * m)) / m
    return s2 / (4 * math.pi * y) * (1 + x * y - h * math.cos(phi)) ** 2 / (x + y) ** 2 * tot


def test_density_is_the_published_formula():
    y, e = 0.1, 60.0
    for x, phi in ((0.1, 0.01), (0.14, 0.05), (0.08, 0.1)):
        d = np.array([[math.sqrt(1 - x * x) * math.cos(phi) - math.sqrt(1 - y * y),
                       math.sqrt(1 - x * x) * math.sin(phi)]])
        ours = diffuse_density(d, np.array([y]), np.array([e]), SIGMA, CORR)[0]
        assert ours * x == pytest.approx(_direct_a97(x, y, phi, e), rel=5e-3)


def test_facet_limit():
    y = 0.05
    e = 3000.0      # g(y, y) about 9e4
    d = np.array([[0.0, 0.0], [-0.001, 0.003], [0.0005, -0.004]])
    a = diffuse_density(d, np.full(3, y), np.full(3, e), SIGMA, CORR)
    b = _facet_density(d, np.full(3, y), CORR / SIGMA)
    assert np.allclose(a / b, (a / b)[0], rtol=1e-6)     # normalization only


@pytest.mark.parametrize("y,e", [(0.3, 5000.0), (0.02, 5000.0), (0.02, 200.0), (0.05, 40.0),
                                 (0.005, 100.0)])
def test_sampling(y, e):
    """Moments of the sampled directions against numerical integration."""
    X, P, d, area = _grid(y, e)
    w = area * diffuse_density(d, np.full(len(d), y), np.full(len(d), e), SIGMA, CORR)
    w /= w.sum()
    n = 100_000
    v = sample_diffuse(np.full(n, e), np.full(n, y), SIGMA, CORR, np.random.default_rng(3))
    assert np.allclose(np.sum(v**2, axis=1), 1.0)
    ph = np.abs(np.arctan2(v[:, 1], v[:, 0]))
    for ours, ref in ((v[:, 2], X), (ph, P), (v[:, 2] ** 2, X**2), (ph * v[:, 2], P * X)):
        mean, var = np.sum(w * ref), np.sum(w * ref**2) - np.sum(w * ref) ** 2
        assert abs(ours.mean() - mean) < 5 * math.sqrt(var / n) + 4e-3 * mean


def test_specular_fraction_scale():
    # 200 nm rms at 30 eV and 1 degree: g = (4 pi sigma sin / lambda)^2
    y = math.sin(math.radians(1))
    assert roughness_g(30.0, y, SIGMA) == pytest.approx((4 * math.pi * SIGMA * y * 30 / HC) ** 2)
