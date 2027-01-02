"""Device policy, fallbacks and independent Metal checks."""
import importlib
import os

import numpy as np
import pytest

from shinku import _device
from shinku.kiryu.chamber import ellipse
from shinku.kiryu.conductance import _convex, duct
from shinku.kosen.gpu import accelerate
from shinku.kosen.scene import Scene

metal = pytest.mark.skipif(os.getenv("SHINKU_TEST_METAL") != "1", reason="requires Metal")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("SHINKU_TUNE_DIR", str(tmp_path))
    monkeypatch.delenv("SHINKU_DEVICE", raising=False)
    monkeypatch.delenv("SHINKU_TUNE_MODE", raising=False)
    monkeypatch.setattr(_device, "_memory", {})


def test_modes_and_reuse(monkeypatch):
    assert _device.resolve() == "cpu"
    assert _device.budget()[0] == "sprint"
    assert _device.profitable(1, .5, 1, 5)
    assert not _device.profitable(1, .5, 1, 1)
    monkeypatch.setenv("SHINKU_DEVICE", "adaptive")
    assert _device.resolve() == "adaptive"
    assert _device.resolve("cpu") == "cpu"
    paths = set()
    for mode in ("sprint", "quick", "full"):
        monkeypatch.setenv("SHINKU_TUNE_MODE", mode)
        paths.add(_device._path(("duct", 5)))
    assert len(paths) == 3
    monkeypatch.setenv("SHINKU_TUNE_MODE", "invalid")
    with pytest.raises(ValueError):
        _device.budget()


def test_probe_cache(monkeypatch):
    calls = []

    def sample():
        calls.append(1)
        return (np.ones(3),)

    first = _device.calibrate("unit", sample, sample)
    assert len(calls) == 4
    _device._memory.clear()
    assert _device.calibrate("unit", sample, sample) == first
    assert len(calls) == 4
    _device._memory.clear()
    _device._path("unit").write_text("[NaN, -1]")
    with pytest.raises(ArithmeticError):
        _device.calibrate("unit", sample, lambda: (np.zeros(3),))
    monkeypatch.setenv("OMP_NUM_THREADS", "17")
    assert not _device._path("unit").exists()


def test_concave_and_crossing():
    t = np.arange(21)*2*np.pi/21
    circle = np.column_stack([np.cos(t), np.sin(t)])
    star = circle[(np.arange(21)*2) % 21]
    for p, ok in ((circle, True), (circle[::-1], True), (star, False)):
        assert bool(_convex(p, np.roll(p, -1, axis=0)-p)) == ok
    circle[0] *= .3
    stats = {}
    assert duct(circle, backend="auto", stats=stats) == duct(circle)
    assert stats["selected"] == "cpu"


def test_restart_after_partial_batch(monkeypatch):
    c = importlib.import_module("shinku.kiryu.conductance")
    original = c._distances

    def fail(*args):
        if args[-1] == "metal":
            yield np.ones(10)
            raise RuntimeError("lost device")
        yield from original(*args)

    monkeypatch.setattr(c, "_select", lambda *a: ("metal", "test"))
    monkeypatch.setattr(c, "_distances", fail)
    stats = {}
    shape = ellipse(.09, .05)
    assert duct(shape, n=128, backend="adaptive", stats=stats) == duct(shape, n=128)
    assert stats["selected"] == "cpu"
    with pytest.raises(RuntimeError):
        duct(shape, n=128, backend="metal")


def test_scene_fallback(monkeypatch):
    scene = Scene()
    scene.add_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    o = np.array([[.2, .3, 1.]])
    d = np.array([[0., 0., -1.]])
    ref = scene.trace(o, d)
    for mode in ("auto", "adaptive"):
        sc = accelerate(scene, mode)
        for a, b in zip(sc.trace(o, d), ref):
            np.testing.assert_array_equal(a, b)
        assert sc._core.stats["selected"] == "cpu"
        assert sc._core.engine is None
        with pytest.raises(ValueError):
            accelerate(sc, mode)
    with pytest.raises(ValueError):
        accelerate(scene, "adaptive", reuse=0)


@metal
@pytest.mark.parametrize("mode", ["sprint", "quick", "full"])
def test_real_duct(monkeypatch, mode):
    monkeypatch.setenv("SHINKU_TUNE_MODE", mode)
    shape = ellipse(.09, .05)
    stats = {}
    assert duct(shape, n=1024, backend="adaptive", stats=stats) == duct(shape, n=1024)
    assert stats["reason"] == "calibrated"
    assert duct(shape, n=1024, backend="auto") == duct(shape, n=1024, backend="verify")


def test_scene_forced_failure(monkeypatch):
    sc = Scene()
    sc.add_mesh([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], [[0, 1, 2]])
    trial = accelerate(sc, "adaptive", reuse=5)

    def fail(*args):
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(trial._core, "_choose", fail)
    o, d = [[.2, .3, 1.]], [[0., 0., -1.]]
    for a, b in zip(sc.trace(o, d), trial.trace(o, d)):
        np.testing.assert_array_equal(a, b)
    assert trial._core.failed


@metal
def test_guarded_auto(monkeypatch):
    # Two parallel planes. Give every ray the more distant candidate.
    from shinku.kosen import gpu

    scene = Scene()
    for z in (1., 2.):
        scene.add_mesh([[0., 0., z], [1., 0., z], [0., 1., z]], [[0, 1, 2]])
    candidate = accelerate(scene, "adaptive", reuse=10)
    candidate._core.size = 32768
    monkeypatch.setattr(_device, "calibrate", lambda *a: (10., .001))
    monkeypatch.setattr(gpu._Tracer, "predict",
                        lambda self, o, d, eps, depth: np.ones((1, len(o)), np.int32))
    o = np.tile([.3, .2, 0.], (32768, 1))
    d = np.tile([0., 0., 1.], (32768, 1))
    actual = candidate.trace(o, d)
    assert candidate._core.stats["selected"] == "metal"
    assert candidate._core.engine.guard
    assert candidate._core.engine.stats["corrected"] == len(o)
    for a, b in zip(actual, scene.trace(o, d)):
        np.testing.assert_array_equal(a, b)


def test_metal_not_installed(monkeypatch):
    import sys

    import shinku

    monkeypatch.delattr(shinku, "_metal", raising=False)
    monkeypatch.setitem(sys.modules, "shinku._metal", None)
    stats = {}
    p = ellipse(.09, .05)
    assert duct(p, n=1024, backend="adaptive", stats=stats) == duct(p, n=1024, backend="cpu")
    assert stats["selected"] == "cpu"
