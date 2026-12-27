"""Cooling circuits, finned channels and measured series against exact solutions."""

import math

import numpy as np
import pytest

from shinku.kosen.cooling import (
    Piece,
    Section,
    WaterLine,
    coupled_water,
    flow_for_temperature,
    heat_capacity_rate,
    pressure_drop,
    split_flow,
)
from shinku.kosen.heat import HeatModel
from shinku.kosen.measured import follows_beam, rise_per_ampere, steady, surface_sensor
from shinku.kosen.water import DENSITY, section_film, viscosity, water_film


def test_section_film():
    a = water_film(8, 6e-3, 10e-3)
    b = section_film(8, 60e-6, 32e-3)
    assert b.h == pytest.approx(a.h) and b.reynolds == pytest.approx(a.reynolds)
    assert b.rise_per_watt == pytest.approx(1 / heat_capacity_rate(8))
    with pytest.raises(ValueError):
        section_film(8, 60e-6, 20e-3)              # shorter than a circle


def test_pressure_drop():
    pipe = Section.round(0.01)
    # laminar: Hagen-Poiseuille
    q = 0.5 / 60000
    exact = 128 * viscosity(30) * 2.0 * q / (math.pi * 0.01**4)
    assert pressure_drop(0.5, Piece(pipe, 2.0)) == pytest.approx(exact, rel=1e-9)
    # turbulent, smooth: Prandtl's implicit law 1/sqrt(f) = 2 log10(Re sqrt(f)) - 0.8
    v = 20 / 60000 / pipe.area
    re = DENSITY * v * 0.01 / viscosity(30)
    f = 0.02
    for _ in range(50):
        f = (2 * math.log10(re * math.sqrt(f)) - 0.8) ** -2
    got = pressure_drop(20, Piece(pipe, 2.0, roughness=0.0))
    assert got == pytest.approx(0.5 * DENSITY * v**2 * f * 200, rel=0.02)
    assert pressure_drop(20, Piece(pipe, loss=3.0)) == pytest.approx(1.5 * DENSITY * v**2)


def test_split_flow():
    a, b = Section.round(0.01), Section.round(0.008)
    # only losses: the flow goes with area / sqrt(loss)
    q, p = split_flow(10, [[Piece(a, loss=4)], [Piece(a, loss=1)], [Piece(b, loss=1)]])
    w = np.array([0.5, 1.0, 0.64])
    assert np.allclose(q, 10 * w / w.sum(), rtol=1e-9)
    assert pressure_drop(q[0], Piece(a, loss=4)) == pytest.approx(p, rel=1e-6)
    q, p = split_flow(20, [[Piece(a, 5.0)], [Piece(a, 2.0), Piece(b, 1.0, 2.0)]])
    assert q.sum() == pytest.approx(20)
    assert pressure_drop(q[1], [Piece(a, 2.0), Piece(b, 1.0, 2.0)]) == pytest.approx(p, rel=1e-6)


def test_water_line():
    s = np.random.default_rng(1).permutation(np.linspace(0, 2, 2001))
    w = WaterLine(5.0, s, 1000 / 2001, inlet=1.0)
    end = 1 + 1000 / heat_capacity_rate(5)
    assert w.outlet == pytest.approx(end) and w.at(-1) == 1.0
    assert w.at(1.0) == pytest.approx(0.5 * (1 + end), rel=1e-3)
    r = WaterLine(5.0, s, 1000 / 2001, inlet=1.0, reverse=True)
    assert r.at(3.0) == 1.0 and r.at(-0.1) == pytest.approx(end)
    assert r.at(np.array([0.5]))[0] == pytest.approx(1 + 0.75 * (end - 1), rel=1e-3)


def test_coupled_water():
    c = heat_capacity_rate(4.0)
    # loss to the air: exponential approach to heat / loss
    z = np.linspace(0, 3, 4)
    t = coupled_water([4.0], z, np.full((1, 3), 600.0), [[-50.0]])
    assert np.allclose(t[0], 12 * (1 - np.exp(-50 * z / c)))
    # exchange between two equal channels: the sum follows the heat, the difference decays
    t = coupled_water([4.0, 4.0], z, [[600.0] * 3, [0.0] * 3], [[-80, 80], [80, -80]])
    assert np.allclose(t.sum(axis=0), 600 * z / c)
    assert np.allclose(t[0] - t[1], 600 / 160 * (1 - np.exp(-160 * z / c)))


def test_channel_with_fin():
    """Straight fin with a cooled tip on a base of one temperature."""
    k, h, t, height, w, depth, dz = 330.0, 4000.0, 3e-3, 8e-3, 15e-3, 12e-3, 5e-3
    m = HeatModel("box", cell=2.5e-4)
    m.add("base", 1e7, (0, w), (-2e-3, 0), (0, dz)).add("lid", k, (0, w), (depth, depth + 1e-3), (0, dz))
    m.channel(h, (0, w), (0, depth), (0, dz), name="water",
              fins=[("fin", k, ((w - t) / 2, (w + t) / 2), (0, height), (0, dz))])
    m.heat_area(100.0, 1, -2e-3)
    r = m.solve(check=False)
    a = math.sqrt(2 * h / (k * t))
    n = h / (a * k)
    fin = math.sqrt(2 * h * k * t) * (math.sinh(a * height) + n * math.cosh(a * height)) / (
        math.cosh(a * height) + n * math.sinh(a * height))
    assert r.peak("base").T == pytest.approx(100.0 / dz / (fin + h * (w - t)), rel=0.01)
    assert abs(r.balance) < 1e-7
    with pytest.raises(ValueError):
        HeatModel().add("a", k, (0, 1), (0, 1), (0, 1)).channel(
            h, (0.2, 0.4), (0.2, 0.4), (0, 1), fins=[("a", k, (0.3, 0.5), (0.2, 0.3), (0, 1))])


def test_heated_pipe_with_warming_water():
    """The whole chain by hand: film, wall and warming of the water along a long channel."""
    q, length, wall, b, k = 5000.0, 0.6, 4e-3, 20e-3, 330.0        # heat per length [W/m]
    film = water_film(8.0, 6e-3, b)
    n = 12
    z = np.linspace(0, length, n + 1)
    fine = (np.arange(1200) + 0.5) / 1200 * length
    water = WaterLine(8.0, fine, q * length / 1200)
    m = HeatModel("box", cell=(1e-3, 5e-3, 2.5e-2))
    m.add("wall", k, (0, wall), (0, b), (0, length))
    for i, (u, v) in enumerate(zip(z, z[1:])):
        m.cool(film.h, 0, wall, c=(u, v), name=f"w{i}", temperature=water.at(0.5 * (u + v)))
    m.heat_area(q * length, 0, 0.0)
    r = m.solve(check=False)
    mid = 0.5 * (r.edges[2][1:] + r.edges[2][:-1])
    got = r.T[0, 0, :]
    hand = q * mid * film.rise_per_watt + q / b * (1 / film.h + (wall - 0.5e-3) / k)
    assert np.allclose(got[2:-2], hand[2:-2], rtol=5e-3)
    assert r.heat_out["w0"] == pytest.approx(q * length / n, rel=0.05)


def test_flow_for_temperature():
    f = lambda q: 30 / q**0.8 + 60 / q                       # noqa: E731
    assert flow_for_temperature(f, f(7.0), 1, 50) == pytest.approx(7.0, rel=1e-3)
    assert math.isnan(flow_for_temperature(f, 1000, 1, 50))


def test_measured():
    rng = np.random.default_rng(2)
    current = np.repeat([0.0, 0.8, 0.0, 1.2], 500)
    lag = np.exp(-np.arange(200) / 8)
    heat = np.convolve(current, lag / lag.sum())[:2000]
    t = 24 + 5 * heat + rng.normal(0, 0.05, 2000)
    t[700] = np.nan
    ok = steady(current, 60, 0.01)
    assert not ok[:59].any() and ok[59] and not ok[500:559].any() and ok[559]
    r = rise_per_ampere(current, t, 60, 0.5, 0.01, 0.01)
    assert r.per_ampere == pytest.approx(5, abs=0.02) and r.baseline == pytest.approx(24, abs=0.02)
    assert follows_beam(100 - 10 * current, current, 60, 1.0, 0.01, 0.01) == pytest.approx(-0.12)
    with pytest.raises(ValueError):
        rise_per_ampere(current[500:900], t[500:900], 60, 0.5, 0.01, 0.01)


def test_surface_sensor():
    """Against a model of the sensor on a plate at a fixed temperature."""
    a, d, hc, ha = 10e-3, 4e-3, 500.0, 20.0
    m = HeatModel("box", cell=1e-3)
    m.add("plate", 400, (0, a), (0, a), (-2e-3, 0)).add("sensor", 400, (0, a), (0, a), (0, d))
    m.contact("plate", "sensor", hc).cool(math.inf, 2, -2e-3, temperature=1.0)
    m.cool(ha, 2, d)
    for i in (0, 1):
        for x in (0, a):
            m.cool(ha, i, x, c=(0, d))
    got = m.solve(check=False).at([(a / 2, a / 2, d / 2)])[0]
    assert surface_sensor(hc, a * a, ha, a * a + 4 * a * d) == pytest.approx(got, rel=2e-3)
