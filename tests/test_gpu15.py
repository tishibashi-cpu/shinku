"""Device checks require SHINKU_GPU_TEST=metal or cuda."""
import os

import numpy as np
import pytest

from shinku.kiryu.patches import Patches, exchange
from shinku.kosen.gpu import _pack, accelerate, specular
from shinku.kosen.scene import Scene
from test_kiryu import Z, tube
from test_reflect import Surface, _box, _constant, _hits, reflect_light

backend = os.environ.get("SHINKU_GPU_TEST")
device = pytest.mark.skipif(not backend, reason="GPU test not requested")


def test_packing():
    scene = tube(1.)
    scene._build()
    nodes, triangles, ids = _pack(scene)
    assert len(triangles) == sum(len(q[1]) for q in scene.parts)
    assert np.all(nodes[:, 8] > np.arange(len(nodes)))
    assert len(np.unique(ids, axis=0)) == len(ids)
    with pytest.raises(ValueError):
        accelerate(scene, 'unknown')


@device
def test_trace():
    sc = tube(1.)
    rng = np.random.default_rng(54)
    o = np.tile([0., 0., .5], (20000, 1))
    d = rng.normal(size=o.shape)
    gpu = accelerate(sc, backend, verify=False)
    for a, b in zip(sc.trace(o, d), gpu.trace(o, d)):
        np.testing.assert_array_equal(a, b)
    assert gpu._core.stats['missing'] < len(o)
    x = gpu.trace(o[:0], d[:0])
    assert not len(x.prim)


@device
def test_multi():
    wall = _box()
    sc = Scene.from_wall(wall)
    gpu = accelerate(sc, backend)
    o = np.tile([.5, .5, .5], (512, 1))
    d = np.random.default_rng(18).normal(size=o.shape)
    d /= np.linalg.norm(d, axis=1)[:, None]
    for b in specular(gpu, o, d, depth=6):
        a = sc.trace(o, d, 1e-9)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        o = o + a.t[:, None]*d
        d = d - 2*np.sum(d*a.normal, axis=1)[:, None]*a.normal
    h = _hits(wall, o[:3] + 1e-6*d[:3], d[:3])
    surface = Surface(_constant(.55))
    a, b = [reflect_light(h, scene, surface, n_photons=2048, max_reflections=10,
                          roulette=.2, seed=61) for scene in (sc, gpu)]
    for name in ("power", "order", "history", "point", "triangle", "energy"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@device
def test_exchange():
    sc = tube(1.)
    gpu = accelerate(sc, backend)
    a, b = [exchange(Patches(s, np.linspace(0, 1., 9), 4, axis=Z), 256) for s in (sc, gpu)]
    np.testing.assert_array_equal(a.G.toarray(), b.G.toarray())
    np.testing.assert_array_equal(a.flight, b.flight)
    assert gpu._core.stats['checked'] > 0


def test_wrong_candidates(monkeypatch):
    """A device that proposes wrong triangles: the default check and the guard give the CPU hits."""
    scene = Scene()
    for z in np.linspace(1., 2., 20):
        scene.add_mesh([[-9, -9, z], [9, -9, z], [9, 9, z], [-9, 9, z]], [[0, 1, 2], [0, 2, 3]])
    rng = np.random.default_rng(3)

    class Wrong:
        def __init__(self, boxes, triangles):
            self.n = len(triangles)

        def predict(self, rays, depth, eps):
            return rng.integers(-1, self.n, (depth, len(rays))).astype(np.int32)

    monkeypatch.setattr("shinku.kosen.gpu._Cuda", Wrong)
    o = np.zeros((2000, 3))
    d = np.column_stack((rng.normal(size=(len(o), 2)), np.full(len(o), 4.)))
    ref = scene.trace(o, d)

    def wrong(hit):
        return sum(int(np.sum(a != b)) for a, b in zip(ref, hit))

    checked, unchecked = accelerate(scene, "cuda"), accelerate(scene, "cuda", verify=False)
    assert wrong(checked.trace(o, d)) == 0
    assert checked._core.stats["checked"] == len(o)
    assert checked._core.stats["discrepancies"] > 0
    assert wrong(unchecked.trace(o, d)) > 0
    unchecked._core.guard = True        # as for overlapping chambers
    assert wrong(unchecked.trace(o, d)) == 0


def test_nearer_surface_guard():
    # A valid hint on the back plane must not hide a nearer intersection.
    scene = Scene()
    for z in (1., 2.):
        scene.add_mesh([[0, 0, z], [1, 0, z], [0, 1, z]], [[0, 1, 2]])
    o, d = np.array([[.3, .2, 0.]]), np.array([[0., 0., 1.]])
    ref = scene.trace(o, d)
    hints = np.array([[1, 0]], dtype=np.int64)
    actual = scene._core.trace(o, d, _hints=hints, _guard=True)
    assert ref.t[0] == 1.
    for a, b in zip(actual, ref):
        np.testing.assert_array_equal(a, b)
