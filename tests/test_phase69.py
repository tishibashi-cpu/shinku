import numpy as np
import pytest

from shinku import _kosen
from shinku.kagero import touschek as T
from shinku.kiryu import factor
from shinku.kiryu.patches import Patches, exchange
from shinku.kosen.reflect import _Spectrum
from test_factor import case
from test_kiryu import Z, tube
from test_reflect import _constant
from test_touschek import smooth


def test_exchange_order():
    p = Patches(tube(.5), np.linspace(0., .5, 10), 4, axis=Z)
    a, b = [exchange(p, 128, seed=55, batch=512, workers=w) for w in (3, 1)]
    np.testing.assert_array_equal(a.G.toarray(), b.G.toarray())
    np.testing.assert_array_equal(a.flight, b.flight)
    assert a.lost == b.lost


def test_draws(tmp_path):
    d = case(tmp_path, mixture={"where": "unknown"}, output={"samples": 12, "seed": 8})
    a, b = [factor.run(d, tmp_path, workers=w) for w in (1, 3)]
    assert a.values == b.values and len(a.values) == 12
    for k in a.varied:
        np.testing.assert_array_equal(a.varied[k], b.varied[k])


def test_scan():
    b = T.beam(smooth(dy=.02))
    delta = [.02, .01, .02]
    n = [1e10, 2e10, 3e10]
    ref = [T.loss_rate(b, d, q) for d, q in zip(delta, n)]
    np.testing.assert_allclose(T.loss_rate_scan(b, delta, n, workers=2), ref, rtol=1e-14)
    for wrong in ([], [0], [np.nan]):
        with pytest.raises(ValueError):
            T.loss_rate_scan(b, wrong, 1)
    for workers in (0, -1, True, 33):
        with pytest.raises(ValueError):
            T.loss_rate_scan(b, delta, n, workers=workers)


def test_cache():
    r = _constant(.5)
    a = _Spectrum(r)
    k = next(iter(a.mean))
    first = a.mean[k].copy()
    a.mean[k][:] = 0
    np.testing.assert_array_equal(_Spectrum(r).mean[k], first)
    r.values[:] = .2
    assert not np.array_equal(_Spectrum(r).mean[k], first)


def test_grid():
    r = _constant(.5)
    r.values[:] = np.random.default_rng(2).random(r.values.shape)
    e = np.geomspace(.1, 1e8, 120).reshape(10, 12)
    for angle in [1e-7, .1, 1.5]:
        np.testing.assert_array_equal(r._at_energy(e, native=True)(angle), r(e, angle))
    z = np.zeros((2, 2))
    with pytest.raises(IndexError):
        _kosen._interpolate_grid(z, z - 1, z, z, z)
    with pytest.raises(ValueError):
        _kosen._duct_paths(z, z, z, np.ones(3), np.ones(2))
