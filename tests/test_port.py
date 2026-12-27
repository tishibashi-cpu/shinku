"""Pumps behind screens: transmission of openings, limits, use in Kiryu."""

import numpy as np
import pytest

from shinku.kiryu.gas import mean_speed
from shinku.kiryu.port import Port, Section, add_housing, add_panel, add_screen, slots
from shinku.kosen.scene import Scene


def plain(holes, thickness, sticking=1.0, radius=None, size=(0.12, 0.12)):
    """A screen straight in front of a pump that covers everything behind it."""
    sc = Scene()
    add_screen(sc, holes, thickness, size, radius=radius)
    add_housing(sc, thickness, [Section("rectangle", (0.1, 0.1), 0.05)], bottom="pump")
    return Port(sc, {"pump": sticking, "housing": sticking})


def slit(x):
    """Transmission of a slit, x = depth / width (A. S. Berman, 1965)."""
    r = np.sqrt(1 + x * x)
    return (1 + r - x) / 2 - 1.5 * (x - np.log(x + r)) ** 2 / (x**3 + 3 * x**2 + 4 - (x**2 + 4) * r)


def test_round_hole():
    # length / radius 1 and 5 (R. J. Cole, 1977)
    for ratio, w in ((1, 0.67198), (5, 0.31053)):
        p = plain(slots(4e-3, 4e-3, 8e-3, 8e-3, 5, 5, "circle"), 2e-3 * ratio)
        s = p.speed("CO", n=100_000)
        assert s.pumped["CO"] == pytest.approx(w, abs=4 * s.error["CO"] / s.speed["CO"] * w + 2e-3)
        assert s.lost < 1e-4


def test_long_slot():
    p = plain(slots(0.09, 2e-4, 0.1, 1e-3, 1, 20), 3e-4)
    s = p.speed("H2", n=100_000)
    assert s.pumped["H2"] == pytest.approx(slit(1.5), abs=6e-3)
    assert s.openings == pytest.approx(20 * 0.09 * 2e-4, rel=1e-9)


def test_weak_pump_has_its_own_speed_and_gases_scale_with_mass():
    sc = Scene()
    add_screen(sc, slots(8e-3, 4e-3, 1e-2, 1e-2, 8, 8), 3e-3, (0.12, 0.12))
    add_housing(sc, 3e-3, [Section("rectangle", (0.1, 0.1), 0.02), Section("circle", 0.15, 0.03),
                           Section("circle", 0.06, 0.01)], bottom="pump")
    weak = {g: 1e-3 for g in ("H2", "CO")}
    s = Port(sc, speeds={"pump": weak}).speed(["H2", "CO"], n=60_000)
    assert s.lost < 1e-4
    for g in weak:          # behind a large conductance: S = 1 / (1 / S_pump + 1 / C)
        assert 0.97 * weak[g] < s.speed[g] < weak[g] * (1 + 4 * s.error[g] / s.speed[g])
    strong = Port(sc, {"pump": 1.0}).speed(["H2", "CO"], n=20_000)
    assert strong.pumped["H2"] == strong.pumped["CO"]
    assert strong.speed["H2"] / strong.speed["CO"] == pytest.approx(
        mean_speed("H2") / mean_speed("CO"))


@pytest.mark.parametrize("shape", ["rectangle", "slot"])
def test_bent_screen_is_closed(shape):
    sc = Scene()
    h = slots(8e-3, 4e-3, 1e-2, 7e-3, 8, 7, shape)
    a = add_screen(sc, h, 5e-3, (0.12, np.pi * 0.04), radius=0.04)
    assert a == pytest.approx(h.open_area, rel=2e-2)
    add_housing(sc, -0.03, [Section("rectangle", (0.1, 0.1), 0.1)], bottom="pump")
    s = Port(sc, {"pump": 0.1}).speed("CO", n=20_000)
    assert s.lost == 0
    assert 0.1 < s.pumped["CO"] < 0.6


def test_panels_and_checks():
    sc = Scene()
    add_screen(sc, slots(8e-3, 4e-3, 1e-2, 1e-2, 8, 4), 3e-3, (0.12, 0.12))
    add_housing(sc, 3e-3, [Section("rectangle", (0.1, 0.05), 0.04)])
    add_panel(sc, (0, 0, 0.02), (0.045, 0, 0), (0, 0, 0.01), "strip")
    p = Port(sc, {"strip": {"H2": 0.008, "CO": 0.7}})
    s = p.speed(["H2", "CO", "CH4"], n=20_000)
    assert s.speed["CH4"] == 0 and s.pumped["CO"] > s.pumped["H2"] > 0
    assert p.area("strip") == pytest.approx(0.09 * 0.02)
    with pytest.raises(ValueError, match="too small"):
        Port(sc, speeds={"strip": {"CO": 10.0}}).speed("CO")
    with pytest.raises(KeyError):
        Port(sc, {"nothing": 1.0})
    with pytest.raises(ValueError, match="overlap"):
        add_screen(Scene(), slots(8e-3, 4e-3, 7e-3, 1e-2, 2, 2), 3e-3, (0.1, 0.1))
