"""Thermal outgassing and side spaces of the line in one dimension."""

import numpy as np
import pytest

from shinku.kiryu.line import Line
from shinku.kiryu.thermal import Outgassing


def test_outgassing():
    e = np.linspace(0, 10, 101)
    p = Line(e, 0.1, ring=True).pump(0.1, (0, 10)).outgassing(1e-8, 0.7).solve()
    np.testing.assert_allclose(p, 7e-8, rtol=1e-9)          # rate * width / speed per metre
    half = Line(e, 0.1).outgassing(1e-8, 0.7, (2, 4.05))
    assert half.gas.sum() == pytest.approx(1e-8 * 0.7 * 2.05)
    # parabola between two strong pumps at the ends: q L^2 / (8 c)
    p = Line(e, 0.1).pump(1e9, 0.0).pump(1e9, 10.0).outgassing(1e-8, 0.7).solve()
    assert p.max() == pytest.approx(7e-9 * 9.9**2 / 0.8, rel=2e-3)
    warm = np.where(e[1:] < 5, 293.15, 323.15)
    line = Line(e, 0.1).outgassing(Outgassing(1e-8, 66e3)(warm), 0.7)
    assert line.gas[-1] / line.gas[0] == pytest.approx(np.exp(66e3 / 8.314462618
                                                              * (1 / 293.15 - 1 / 323.15)))
    for bad in (-1.0, np.nan):
        with pytest.raises(ValueError):
            Line(e, 0.1).outgassing(bad, 0.7)
        with pytest.raises(ValueError):
            Line(e, 0.1).outgassing(1e-8, bad)


def test_side():
    e = np.linspace(0, 10, 101)

    def base():
        return Line(e, 0.1, ring=True).pump(0.1, (0, 10)).source(1e-8, (2, 3))

    p0 = base().solve()
    line = base().side("empty", 4.02, 1e-3)                 # no gas, no pump: no effect
    p = line.solve()
    np.testing.assert_allclose(p, p0, rtol=1e-12)
    assert line.side_pressures(p)["empty"] == pytest.approx(p[40])
    # against the network with the space as a node of its own
    c, q, u, i = 3e-3, 2e-8, 5e-4, 40
    a = np.zeros((101, 101))
    a[:100, :100] = base().matrix().toarray()
    a[i, i] += c
    a[i, 100] = a[100, i] = -c
    a[100, 100] = c + u
    x = np.linalg.solve(a, np.r_[base().gas, q])
    line = base().side("jaw", 4.02, c, q, u)
    p = line.solve()
    np.testing.assert_allclose(p, x[:100], rtol=1e-9)
    assert line.side_pressures(p)["jaw"] == pytest.approx(x[100])
    # without a pump the line does not depend on the conductance
    a = base().side("a", 4.02, 1e-3, q)
    b = base().side("a", 4.02, 1.0, q)
    np.testing.assert_allclose(a.solve(), b.solve(), rtol=1e-12)
    assert a.side_pressures(a.solve())["a"] - a.solve()[i] == pytest.approx(q / 1e-3)
    with pytest.raises(ValueError):
        a.side("a", 1.0, 1.0)
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            base().side("b", 1.0, bad)


@pytest.mark.parametrize("ring", [True, False])
def test_many_loads(ring):
    line = Line(np.linspace(0, 10, 101), .2, ring=ring).pump(.4, 5)
    loads = np.random.default_rng(100).random((100, 5)) * 1e-8
    for speed in (.1, .3):
        line.pump(speed, 3)
        old = line.gas.copy()
        batch = line.solve_many(loads)
        np.testing.assert_array_equal(line.gas, old)
        np.testing.assert_allclose(line.matrix() @ batch, loads, atol=1e-19)
        for col, pressure in zip(loads.T, batch.T):
            line.gas = col
            np.testing.assert_allclose(pressure, line.solve(), rtol=1e-12)
            np.testing.assert_allclose(pressure @ line.speed, col.sum(), rtol=1e-11)
    for bad in (loads.T, loads[:, :0], -loads, loads * np.nan):
        with pytest.raises(ValueError):
            line.solve_many(bad)
