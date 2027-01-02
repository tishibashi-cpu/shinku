"""Opt in to hardware tests with SHINKU_TEST_METAL=1."""
import os

import numpy as np
import pytest

from shinku.kiryu.chamber import ellipse
from shinku.kiryu.conductance import duct

gpu = pytest.mark.skipif(os.getenv("SHINKU_TEST_METAL") != "1", reason="requires Metal GPU")


def test_default_cpu():
    shape = ellipse(.09, .05)
    assert duct(shape, n=128) == duct(shape, n=128, backend="cpu")
    with pytest.raises(ValueError):
        duct(shape, backend="unknown")


@gpu
def test_metal_duct():
    for shape in [ellipse(.09, .05), np.array([[0., 0.], [2., 0.], [1., 1.], [2., 2.], [0., 2.]])]:
        for backend in ("metal", "verify"):
            assert duct(shape, n=256, backend=backend) == duct(shape, n=256)


@gpu
def test_parallel_and_vertex():
    from shinku import _kosen, _metal

    p = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    d = np.roll(p, -1, axis=0) - p
    x = np.array([[.5, .5], [.5, 1e-12], [1.-1e-12, .5]])
    c = np.array([[1., 1., 0.]])
    s = np.array([[1., 0., -1.]])
    got, fallback, device, _ = _metal.paths(p, d, x, c, s)
    assert fallback and device
    np.testing.assert_array_equal(got[0], _kosen._duct_paths(p, d, x, c[0], s[0]))
    with pytest.raises(ValueError):
        _metal.paths(p, d, x, c[:, :-1], s)


@gpu
def test_verify_rejects(monkeypatch):
    from shinku import _metal

    real = _metal.paths

    def changed(*args):
        paths, *meta = real(*args)
        paths[0, 0] += .01
        return paths, *meta

    monkeypatch.setattr(_metal, "paths", changed)
    with pytest.raises(ArithmeticError):
        duct(ellipse(.09, .05), n=64, backend="verify")
