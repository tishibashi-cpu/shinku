"""Ordered resident tracing, guarded reflection and integer molecular flux."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from shinku.kiryu.patches import Patches, exchange
from shinku.kosen.gpu import Resident, _ray_order
from shinku.kosen.scene import Scene
from test_kiryu import Z, tube
from test_reflect import Surface, _box, _constant, _hits, reflect_light

metal = pytest.mark.skipif(os.environ.get("SHINKU_TEST_METAL") != "1", reason="requires Metal")


def test_order():
    o = np.array([[.1, .2, .3]]*5)
    d = np.array([[-1., 0, 0], [0., 1, 0], [0., 0, -1], [0., 1, 0], [-1., 0, 0]])
    np.testing.assert_array_equal(_ray_order(o, d), [1, 3, 2, 0, 4])


def test_bad_counts():
    with pytest.raises(ValueError):
        exchange(None, counts="invalid")


@metal
def test_views_and_concurrency():
    sc = tube(1.)
    session = Resident(sc)
    a, b = session.scene(cpu_fraction=.4, sort=True), session.scene()
    assert a._core.verify and b._core.verify
    assert a._core.device is b._core.device
    assert a._core.stats is not b._core.stats
    with pytest.raises(ValueError):
        session.scene(depth=33)
    with pytest.raises(ValueError):
        session.scene(cpu_fraction=1.)
    rng = np.random.default_rng(45)

    def compare(job):
        view, o, d = job
        baseline = sc.trace(o, d)
        for cpu, actual in zip(baseline, view.trace(o, d)):
            np.testing.assert_array_equal(cpu, actual)

    jobs = [(v, np.tile([0., 0., .5], (n, 1)), rng.normal(size=(n, 3)))
            for v, n in [(a, 70003), (b, 65537), (a, 5000), (b, 0)]]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(compare, jobs))
    assert a._core.stats["split_cpu_rays"] > 0
    assert b._core.stats["discrepancies"] == 0
    assert not a._core.failed
    sc.add_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    with pytest.raises(ValueError):
        session.scene()


@metal
def test_failed_prediction(monkeypatch):
    sc = tube(1.)
    view = Resident(sc).scene()

    def fail(*args):
        raise RuntimeError("simulated device failure")

    monkeypatch.setattr(view._core, "device", type("Failure", (), {"predict": fail})())
    o, d = [[0., 0., .5]], [[1., 0., 0.]]
    for a, b in zip(sc.trace(o, d), view.trace(o, d)):
        np.testing.assert_array_equal(a, b)
    assert view._core.failed


@metal
def test_integer_bins():
    from shinku import _metal

    keys = np.repeat(np.arange(35, dtype=np.uint32), np.arange(35))
    result = _metal.transitions(keys, 35)
    np.testing.assert_array_equal(result, np.arange(35))
    for bins in (0, 4194305):
        with pytest.raises(ValueError):
            _metal.transitions(keys, bins)


@metal
def test_exchange():
    sc = tube(1.)
    view = Resident(sc).scene(cpu_fraction=.25, sort=True)
    patches = [Patches(v, np.linspace(0, 1., 21), 4, axis=Z) for v in (sc, view)]
    a = exchange(patches[0], 256, batch=8192)
    b = exchange(patches[1], 256, batch=8192, counts="metal", workers=2)
    for x, y in [(a.G.toarray(), b.G.toarray()), (a.flight, b.flight), (a.area, b.area)]:
        np.testing.assert_array_equal(x, y)
    assert a.lost == b.lost
    assert not view._core.failed


@metal
def test_replay():
    wall = _box()
    scene = Scene.from_wall(wall)
    hits = _hits(wall, [[.5]*3]*2, [[1., .2, .1], [.1, .9, .3]])
    surface = Surface(_constant(.9))
    dev = Resident(scene).scene(depth=32, sort=True)
    a, b = [reflect_light(hits, s, surface, n_photons=2048, seed=9, max_reflections=35,
                          roulette=.1) for s in (scene, dev)]
    for key in ("point", "triangle", "order", "energy", "power", "photons",
                "lost_power", "unfinished_power"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    assert not dev._core.failed
