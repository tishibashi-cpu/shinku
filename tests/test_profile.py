"""Curves, and pressures along them."""

import numpy as np
import pytest

from shinku.constants import K_BOLTZMANN
from shinku.kiryu.chamber import Chamber
from shinku.kiryu.model import Model
from shinku.kiryu.profile import Profile, curve, distance


def test_curves():
    p = curve([(0, 0, 0), (0, 0, 1), (2, 0, 1)], step=0.25).points
    assert len(p) == 13 and np.allclose(np.linalg.norm(np.diff(p, axis=0), axis=1), 0.25)
    assert np.allclose(p[4], (0, 0, 1))
    # the distance is that along the curve, also where a corner lies between two places
    q = curve([(0, 0, 0), (0, 0, 1), (1, 0, 1)], n=4)
    assert np.allclose(q.s, [0, 2 / 3, 4 / 3, 2]) and distance(q.points)[-1] < 1.9
    a = np.linspace(0, 2 * np.pi, 13)
    ring = np.column_stack([np.cos(a), np.sin(a), 0 * a])
    c = curve(ring, n=101, smooth=True)
    assert np.linalg.norm(c.points, axis=1) == pytest.approx(np.ones(101), abs=1e-3)
    assert c.s[-1] == pytest.approx(2 * np.pi, rel=1e-3)
    f = curve(lambda t: (np.cos(t), np.sin(t), t), n=11).points
    assert np.allclose(np.diff(f[:, 2]), 0.1)
    for bad in (dict(points=[(0, 0, 0)], n=3), dict(points=[(0, 0, 0)] * 2, n=3),
                dict(points=ring), dict(points=ring, n=3, step=1.0)):
        with pytest.raises(ValueError):
            curve(**bad)


def test_averages_and_file(tmp_path):
    s = np.linspace(0, 9, 10)
    p = Profile(s, {"H2": 1e-7 + 0 * s, "CO": 1e-8 * s}, 300.0)
    assert p.average() == pytest.approx({"H2": 1e-7, "CO": 4.5e-8, "total": 1.45e-7})
    # the closing piece goes from 9 back to 0
    assert p.average(period=10.0)["CO"] == pytest.approx(4.5e-8)
    assert p.average(period=11.0)["CO"] == pytest.approx(1e-8 * (40.5 + 9) / 11)
    w = np.where(s > 7, 1.0, 0.0)
    assert p.average(weight=w)["CO"] > 7e-8 and p.average(weight=w)["H2"] == pytest.approx(1e-7)
    assert p.density["H2"][0] == pytest.approx(1e-7 / K_BOLTZMANN / 300)
    assert p.equivalent({"H2": 0.45, "CO": 1.05})[2] == pytest.approx(0.45e-7 + 2.1e-8)
    with pytest.raises(ValueError, match="CO"):
        p.equivalent({"H2": 1})
    with pytest.raises(ValueError, match="more than one period"):
        p.average(period=5)
    p.write_csv(tmp_path / "p.csv")
    q = np.genfromtxt(tmp_path / "p.csv", delimiter=",", names=True)
    assert q.dtype.names[:4] == ("s_m", "p_H2_Pa", "p_CO_Pa", "p_total_Pa")


def test_on_a_curve_in_a_chamber():
    ch = Chamber().pipe("main", 0.1, 0.6, ends=("main", "pump"))
    r = Model(ch, 0.03, 256).pump("p", "pump", sticking=1.0).outgassing(
        {"main": {"H2": 1e-8}}).solve()
    line = r.along((0, 0, 0.05), (0, 0, 0.55), 6, 1024)
    c = r.on_curve(curve([(0, 0, 0.05), (0, 0, 0.55)], n=6), 1024)
    assert c.pressure["H2"] == pytest.approx(line["H2"]) and c.s == pytest.approx(line["s"])
    screw = curve(lambda t: (0.03 * np.cos(9 * t), 0.03 * np.sin(9 * t), 0.05 + 0.5 * t), n=30)
    q = r.on_curve(screw, 1024)
    on_axis = np.interp(screw.points[:, 2], np.linspace(0.05, 0.55, 6), line["H2"])
    assert q.total == pytest.approx(on_axis, rel=0.05)
    with pytest.warns(UserWarning, match="not inside"):
        out = r.on_curve([(0, 0, 0.3), (0.2, 0, 0.3)], 256)
    assert np.isnan(out.total[1]) and out.total[0] > 0
