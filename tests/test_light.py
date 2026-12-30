"""``Lattice.light`` and what goes with it (docs/python.md)."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import shinku
from shinku.inputfile import complete
from shinku.kosen.beam import beam_sigma
from shinku.kosen.direct import direct_light
from shinku.kosen.optics import Reflectivity
from shinku.kosen.post import deposits
from shinku.kosen.reflect import Surface

EX = Path(__file__).parents[1] / "examples" / "tutorial"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


@pytest.fixture(autouse=True, scope="module")
def no_window():
    pytest.importorskip("matplotlib").use("Agg")


@pytest.fixture(scope="module")
def ring():
    return shinku.Lattice(EX / "ring.sad", "RING")


@sad
def test_light_is_that_of_the_steps(ring, tmp_path):
    options = dict(h_res=0.02, n_number=8)
    q = ring.light(EX / "wall.wall3d", (18, 22.5), current=0.5, upstream=9, size="none", **options)
    s = q.sources.s
    assert np.array_equal(q.select, (s >= 9) & (s <= 22.5))
    hits = direct_light(q.sources, q.table, q.scene, 0.5, q.select, **options)
    d = deposits(hits, q.scene, q.sources, q.table)
    assert q.deposits.total()[0] == pytest.approx(d.power[(d.s >= 18) & (d.s <= 22.5)].sum())
    assert q.deposits.total()[0] == pytest.approx(ring.sources.energy_loss() * 0.5 / 48, rel=0.02)
    part = q.deposits.between(21, 21.6)
    assert part.s.min() >= 21 and part.s.max() < 21.6
    assert q.direct is q.deposits and "reflection" not in q.report()

    # a mirror that sends on half of the light
    e, a = np.geomspace(1, 1e6, 5), np.linspace(1e-3, np.pi / 2, 5)
    r = q.reflected(Surface(Reflectivity(e, a, np.full((5, 5), 0.5))), n_photons=5000)
    assert r.hits is q.hits and r.direct.total()[0] == pytest.approx(q.deposits.total()[0])
    first = r.on_wall("first").total()[0]
    assert first == pytest.approx(0.5 * q.deposits.total()[0]) and r.deposits.total()[0] > first
    assert "after a reflection" in r.report() and not q.has_reflections
    q.write(tmp_path)
    assert {"report.txt", "profile.csv", "origins.csv", "power.png", "plan.png"} <= {
        p.name for p in tmp_path.iterdir()}
    table = np.genfromtxt(tmp_path / "profile.csv", delimiter=",", skip_header=1)
    assert table[:, 1].sum() * np.diff(q.edges)[0] == pytest.approx(q.deposits.total()[0], rel=1e-6)


@sad
def test_range_below_zero_and_wrong_input(ring):
    options = dict(current=0.5, upstream=3, size="none", h_res=0.05, n_number=4)
    a = ring.light(EX / "wall.wall3d", (-1.0, 1.0), **options)
    b = ring.light(EX / "wall.wall3d", (8.0, 10.0), **options)       # a cell further on
    assert a.deposits.s.min() < 0 < a.deposits.s.max()
    assert a.deposits.total()[0] == pytest.approx(b.deposits.total()[0], rel=0.03)
    with pytest.raises(ValueError, match="smaller"):
        ring.light(EX / "wall.wall3d", (2, 1))
    with pytest.raises(ValueError, match="direction"):
        ring.light(EX / "wall.wall3d", (1, 2), direction="back")
    with pytest.raises(ValueError, match="emit_x"):
        ring.beam({"emit_z": 1})
    with pytest.raises(shinku.InputError, match="against s"):
        ring.light(EX / "wall.wall3d", (200, 210), direction="-s")


@sad
def test_beam_and_joints(ring):
    size = {"emit_y": 1.2e-9}
    q = ring.light(EX / "plain.wall3d", (21.8, 22.5), current=0.5, upstream=3, size=size,
                   h_res=0.02, beam_rays=1, n_number=4)
    b = beam_sigma(ring.text, ring.sources, ring.table, use="RING", emittances=(None, 1.2e-9, None))
    np.testing.assert_allclose(q.beam.sigma5, b.sigma5)
    assert ring.beam(size) is q.beam and ring.beam("none") is None
    (found,) = q.joints()
    # by hand: the light of (step / angle + thickness) of wall, for the largest step of 0.5 mm
    power = found.line_power * (0.5e-3 / np.tan(found.angle) + 1e-3)
    assert found.name == "F5" and found.power == pytest.approx(power, rel=0.05)
    # with much finer rays 11.66 W; the ray that comes first must not matter
    for up in (3, 7, 14):
        (more,) = ring.light(EX / "plain.wall3d", (21.8, 22.5), current=0.5, upstream=up,
                             size=size).joints()
        assert more.power == pytest.approx(11.66, rel=0.02)


@sad
def test_errors_also_reach_the_beam():
    """The commands in ``setup`` change the optics, so they must change the beam as well."""
    text = (EX / "ring.sad").read_text()
    a = shinku.Lattice(text, "RING")
    b = shinku.Lattice(text, "RING", setup='LINE["K1","QF"]=LINE["K1","QF"]*1.02;')
    x, y = (np.sqrt(r.beam().sigma5[:, 0, 0]) for r in (a, b))
    assert np.abs(x / y - 1).max() > 0.003
    # the size at the sources agrees with the optics of the same ring
    for r, s in ((a, x), (b, y)):
        near = np.interp(r.sources.s, r.optics.s, r.sizes()[:, 0])
        assert np.median(np.abs(s / near - 1)) < 5e-3


@sad
def test_sizes(ring):
    o, e = ring.optics, ring.emittances
    w = np.sqrt(e[0] * o.beta[:, 0] + (o.dispersion[:, 0] * o.ring["energy_spread"])**2)
    np.testing.assert_allclose(ring.sizes()[:, 0], w, rtol=1e-2)
    np.testing.assert_allclose(ring.sizes(emit_y=1e-9)[:, 1], np.sqrt(1e-9 * o.beta[:, 1]), rtol=1e-3)


@sad
def test_check_of_the_cells():
    case = shinku.load(EX / "pressure.toml").changed(
        pressure={"rays": 64, "cell": 0.1, "check": True}, light={"photons": 2000, "spacing": 0.02},
        dose={"ampere_hours": 100})
    r = case.run(progress=False)
    q = case.changed(pressure={"cell": 0.2, "check": False}).run(progress=False)
    c = r.cases[0]
    np.testing.assert_allclose(c.coarser.total, q.cases[0].orbit.total)
    change = c.coarser.average()["CO"] / c.orbit.average()["CO"] - 1
    assert -0.2 < change < -0.03
    assert f"{100 * change:+.1f} %" in r.report() and "cells twice as long" in r.report()
    assert "twice as long" not in q.report() and "check = true" in q.report()


def test_period_of_a_pressure():
    from shinku.kagero.inputfile import complete as lifetime
    from shinku.kagero.pressure import entry
    from shinku.kiryu.profile import Profile
    at = np.linspace(20.1, 29.1, 181)
    p = Profile(at, {"CO": 2 + np.cos(2 * np.pi * at / 9.0)})
    s = np.linspace(0, 216, 1000, endpoint=False)
    row = {"name": "cells", "file": p, "period": 9.0}

    def make(**more):
        d = lifetime({"lattice": {"file": "x"}, "aperture": {"wall": "y"},
                      "pressure": [{**row, **more}]})
        return entry(d["pressure"][0], s, 216.0)
    e = make()
    assert e.mask.all()
    np.testing.assert_allclose(e.gases["CO"], 2 + np.cos(2 * np.pi * s / 9.0), atol=1e-3)
    arc = make(s=[[10, 40]])
    assert np.array_equal(arc.mask, (s >= 10) & (s <= 40))
    for more, text in (({"period": 10.0}, "one period"), ({"period": 5.0}, "one period"),
                       ({"gauges": "g.csv", "readings": "r.csv"}, "without gauges")):
        with pytest.raises(shinku.InputError, match=text):
            make(**more)
    with pytest.raises(shinku.InputError, match="whole number"):
        entry(lifetime({"lattice": {"file": "x"}, "aperture": {"wall": "y"},
                        "pressure": [row]})["pressure"][0], s, 220.0)
    with pytest.raises(shinku.InputError, match="goes with file"):
        lifetime({"lattice": {"file": "x"}, "aperture": {"wall": "y"},
                  "pressure": [{"name": "a", "value": 1e-7, "period": 9.0}]})


def test_check_is_a_setting_of_the_pressure():
    d = shinku.load(EX / "pressure.toml").data
    assert complete(d)["pressure"]["check"] is False


def test_figures_of_the_height_and_of_a_mirror():
    from shinku.kosen.plots import plot_across, plot_reflectivity
    from shinku.kosen.post import Deposits
    n = 1000
    y = np.random.default_rng(1).normal(0, 2e-4, n)
    zero = np.zeros(n, int)
    d = Deposits(np.full(n, 1.0), np.zeros(n), y, np.full(n, 0.6), np.ones(n), zero, zero,
                 np.full(n, -1), np.zeros((n, 3)), zero)
    ax = plot_across({"a": d, "b": replace(d, power=2 * d.power)}, np.linspace(-2e-3, 2e-3, 41),
                     length=0.5)
    areas = [q.get_data().values.sum() * 0.1 * 500 for q in ax.patches]      # W/mm^2 * mm * mm
    assert areas == pytest.approx([600, 1200])
    ax = plot_reflectivity(lambda e, a: np.exp(-e * a / 100), (0.01, 0.1))
    assert len(ax.get_lines()) == 2


@sad
def test_whole_ring_and_its_energy_loss(ring):
    options = dict(size="none", method="montecarlo", n_photons=20_000,
                   precision=dict(n_theta=60, tol=1e-4, tol_shape=1e-3))
    text = ring.light(EX / "wall.wall3d", (0, ring.circumference), upstream=0, **options).report()
    share = float(text.split("energy loss of the beam")[1].split(",")[1].split("%")[0])
    assert share == pytest.approx(100, abs=1.5)
    assert "energy loss" not in ring.light(EX / "wall.wall3d", (0, 9), **options).report()


@sad
def test_chamber_and_bends_in_a_figure(ring):
    from shinku.kosen.plots import mark_bends, new_axes, plot_3d, plot_outline
    q = ring.light(EX / "wall.wall3d", (-3.0, 9.0), size="none", h_res=0.05, n_number=4, upstream=0)
    ax = q.plot("chamber")
    s, x = ax.lines[0].get_data()
    s2, x2 = ax.lines[1].get_data()
    shapes = {w.s: q.wall.shapes[w.shape] for w in q.wall.sections if not w.sub}
    for at, shape in shapes.items():        # behind and in front of s = 0
        for place in (at, at - ring.circumference):
            if -2.9 < place < 8.9 and np.ptp(x[np.abs(s - place) < 0.02]) < 1e-3:
                k = np.argmin(abs(s - place))
                assert x[k] == pytest.approx(1e3 * shape.radius(np.array([0.0]))[0], rel=1e-3)
                assert x2[k] == pytest.approx(-1e3 * shape.radius(np.array([np.pi]))[0], rel=1e-3)
    t, ax = q.table, new_axes()
    rows = mark_bends(ax, t, (-3.0, 9.0))
    ends = [(t.s[i] - turn, t.s[i] + t.param["L"][i] - turn) for turn in (0, t.s[-1])
            for i in range(len(t)) if t.type[i] == "BEND" and t.param["ANGLE"][i]]
    assert len(rows) == len(ax.patches) == sum(b > -3 and a < 9 for a, b in ends) > 0
    assert ax.get_xlim() == (-3.0, 9.0)
    assert mark_bends(new_axes(), t, (-3.0, 9.0), min_angle=10) == []
    with pytest.raises(ValueError, match="s_range"):
        mark_bends(ax, t, z=lambda s: -s)
    with pytest.raises(ValueError, match="beam"):
        plot_outline(q.scene, t, (0, 1), beam="left")
    # the cross sections of the file, thinned to what the eye can tell apart
    ax = plot_3d(q.scene, t, (-3.0, 9.0), rings=q.wall)
    places = {p.s for p in q.wall.unrolled().sections if -3 <= p.s < 9}
    drawn = [line.get_data_3d()[0][0] for line in ax.lines[:-4]]
    assert drawn and set(np.round(drawn, 9)) <= set(np.round(list(places), 9))


def test_warning_before_the_memory_is_full(monkeypatch):
    from shinku.kosen import direct
    monkeypatch.setattr(direct, "HIT_BYTES", 1e12)
    if not os.environ.get("SHINKU_SAD"):
        pytest.skip("SAD not found")
    q = shinku.Lattice(EX / "ring.sad", "RING").light(EX / "wall.wall3d", (0, 3), size="none",
                                                     h_res=0.1, n_number=4, upstream=0)
    with pytest.warns(UserWarning, match="montecarlo"):
        q.hits


@sad
def test_in_parts(ring):
    """The same light without keeping the rays."""
    light = ring.light(EX / "wall.wall3d", (18, 20), current=0.5, upstream=2, h_res=2e-2, chunk=50_000)
    a = light.in_parts(lambda h: h.per_triangle(len(light.scene.parts[0][1]))[0])
    b = light.hits.per_triangle(len(light.scene.parts[0][1]))[0]
    assert a.parts > 1 and a.rays == len(light.hits)
    np.testing.assert_allclose(a.value, b, rtol=1e-9, atol=1e-12 * b.max())
