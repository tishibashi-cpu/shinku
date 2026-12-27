"""The chamber behind a flange joint against a chain of thermal resistances."""

import math

import pytest

from shinku.kosen.bellows import CooledChamber, Ring, water_in_series
from shinku.kosen.cooling import heat_capacity_rate
from shinku.kosen.heat import HeatModel

SHAPE = dict(flange=20e-3, flange_size=(100e-3, 50e-3), neck=5e-3, body=(35e-3, 60e-3),
             body_size=(95e-3, 45e-3), channel=(40e-3, 52e-3), ring=Ring(45e-3, 30e-3, 38e-3))
SLOT = (60e-3, 6e-3)


def model(chamber, contact, h, mirror=1, direction=1, k=1e5, t=0.0, cell=3e-3):
    m = HeatModel("box", cell=cell, mirror=mirror)
    lo = 0 if mirror == 1 else -50e-3
    z = (-10e-3, 0) if direction == 1 else (0, 10e-3)
    m.add("pipe", k, (0, 100e-3), (lo, 50e-3), z)
    m.remove((0, SLOT[0]), (0 if mirror == 1 else -SLOT[1], SLOT[1]), z)
    chamber.attach(m, "pipe", 0.0, direction, SLOT, contact, h, temperature=t)
    m.heat_area(200.0, 2, z[0] if direction == 1 else z[1])
    return m.solve(check=False)


def test_chain_of_resistances():
    """With perfect conductors only the two contacts and the film are left."""
    c = CooledChamber(**SHAPE, k_flange=1e5, k_body=1e5, k_gasket=1e5)
    contact, h = 1e4, 3000.0
    w = c.gasket[1]
    gasket = 2 * ((SLOT[0] + w) * (SLOT[1] + w) - SLOT[0] * SLOT[1])        # both halves
    r, d = c.ring, 12e-3
    across = math.pi / 2 * (r.outer**2 - r.inner**2) + 2 * r.center * (r.outer - r.inner)
    walls = math.pi * (r.inner + r.outer) + 4 * r.center
    expected = 200 * (2 / (contact * gasket) + 1 / (h * (walls * d + 2 * across)))
    a = model(c, contact, h)
    assert a.peak("pipe").T == pytest.approx(expected, rel=5e-3)
    assert c.heat(a) == pytest.approx(200) and abs(a.balance) < 1e-6
    # both halves, the other direction
    for kw in (dict(mirror=None), dict(direction=-1)):
        assert model(c, contact, h, **kw).peak("pipe").T == pytest.approx(a.peak("pipe").T, rel=1e-3)
    # worse contact, warmer; better than nothing crossing the joint at all
    assert model(c, 1e3, h).peak("pipe").T > 3 * a.peak("pipe").T


def test_real_conductors():
    c = CooledChamber(**SHAPE, k_flange=330, k_body=390, k_gasket=390)
    a = model(c, 1e4, 3000.0, k=390)
    assert a.peak("pipe").T > model(CooledChamber(**SHAPE, k_flange=1e5, k_body=1e5, k_gasket=1e5),
                                    1e4, 3000.0).peak("pipe").T
    fine = model(c, 1e4, 3000.0, k=390, cell=2e-3)
    assert fine.peak("pipe").T == pytest.approx(a.peak("pipe").T, rel=0.02)


def test_series():
    c = CooledChamber(**SHAPE, k_flange=330, k_body=390, k_gasket=390)
    t, r = water_in_series(lambda x: model(c, 1e4, 3000.0, k=390, t=x), c, 5.0, 2.0)
    # all the heat goes to this water, whatever its temperature
    assert t == pytest.approx(5.0 + 100.0 / heat_capacity_rate(2.0))
    cold = model(c, 1e4, 3000.0, k=390)
    assert r.peak("pipe").T == pytest.approx(cold.peak("pipe").T + t)


def test_errors():
    with pytest.raises(ValueError):
        Ring(0.05, 0.03, 0.02)
    k = dict(k_flange=1, k_body=1, k_gasket=1)
    with pytest.raises(ValueError):
        CooledChamber(**{**SHAPE, "channel": (30e-3, 40e-3)}, **k)
    with pytest.raises(ValueError):
        CooledChamber(**{**SHAPE, "body_size": (80e-3, 45e-3)}, **k)
    c = CooledChamber(**SHAPE, **k)
    m = HeatModel("box", cell=5e-3, mirror=1).add("pipe", 1, (0, 0.1), (0, 0.05), (-0.01, 0))
    with pytest.raises(ValueError):
        c.attach(m, "pipe", 0, 1, (80e-3, 6e-3), 1e4, 3000)          # channel cuts the aperture
    with pytest.raises(ValueError):
        c.attach(m, "pipe", 0, 0, SLOT, 1e4, 3000)
    with pytest.raises(ValueError):
        c.attach(HeatModel("box", mirror=0), "pipe", 0, 1, SLOT, 1e4, 3000)
