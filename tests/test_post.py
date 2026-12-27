"""Sums, spectra and origins of the light, the scan of the joints, and the figures."""

import numpy as np
import pytest

from ring import ring_table
from shinku.constants import E_CHARGE
from shinku.kosen.builder import WallBuilder, inset, racetrack
from shinku.kosen.direct import direct_light
from shinku.kosen.joints import (
    Joint,
    joint_report,
    joints_from_sections,
    main,
    read_joints,
    scan_joints,
    write_joint_lights,
)
from shinku.kosen.optics import Reflectivity
from shinku.kosen.post import (
    aperture,
    cell_areas,
    deposits,
    energy_edges,
    energy_spectrum,
    locate,
    write_table,
)
from shinku.kosen.reflect import Surface, reflect_light
from shinku.kosen.sources import build_sources
from shinku.kosen.wall import element_frame
from shinku.kosen.wall3d import Wall3D

RX, RY = 0.04, 0.02


@pytest.fixture(scope="module")
def light():
    # bends of 0.02 rad, not a ring; the light of the second lands in the last straight
    t = ring_table(n=314, straight=2.0)
    n = 10
    t = type(t)(**{**t.__dict__, "name": [f"B1.{i}" if i % 2 else f"D.{i}" for i in range(n)],
                   "type": t.type[:n], "s": t.s[:n], "orbit": t.orbit[:n],
                   "geometry": t.geometry[:n], "param": {k: v[:n] for k, v in t.param.items()}})
    src, _ = build_sources(t, ds_max=0.02)
    wall = WallBuilder("-y").pipe(0, t.s[-1], racetrack(RX, RY)).build()
    scene = wall.to_scene(t)
    sel = src.s < 9
    direct = direct_light(src, t, scene, select=sel, n_power=12, n_number=24)
    table = Reflectivity.from_table([1, 1e6], [0, 0.5, 1.6], [[1, 0.5, 0.1], [0.5, 0.1, 0.01]])
    refl = reflect_light(direct, scene, Surface(table, 1e-7, 5e-6), n_photons=20000)
    return t, src, wall, scene, direct, refl


def test_deposits_add_up(light):
    t, src, _, scene, direct, refl = light
    every = deposits(refl, scene, src, t)
    first, later = (deposits(refl, scene, src, t, k) for k in ("first", "reflected"))
    arrive = deposits(refl, scene, src, t, "direct")
    p, err = every.total()
    assert p == pytest.approx(first.power.sum() + later.power.sum())
    assert arrive.power.sum() == pytest.approx(direct.power.sum())
    assert arrive.total()[1] == 0 < err < 0.02 * p
    assert p + refl.lost_power + refl.unfinished_power == pytest.approx(
        direct.power.sum(), rel=0.02)
    edges = np.linspace(0, t.s[-1], 50)
    _, q, e = every.profile(edges)
    assert (q * np.diff(edges)).sum() == pytest.approx(p) and np.all(e[q > 0] >= 0)
    a, w, _ = every.around()
    assert w.sum() * 5 == pytest.approx(p)
    assert every.unrolled(edges, np.linspace(-180, 180, 37)).sum() == pytest.approx(p)
    # the bends turn towards -x: the direct light is at +x
    assert arrive.power[np.abs(np.degrees(arrive.angle)) > 45].sum() < 1e-3 * direct.power.sum()
    m = refl.first.per_tag(scene)
    assert refl.per_tag(scene)["wall"][0] == pytest.approx(p) and m["wall"][0] < p


def test_origins(light, tmp_path):
    t, src, _, scene, direct, _ = light
    d = deposits(direct, scene, src, t)
    (one,) = d.by_element("name")
    assert one.name == "B1" and one.fraction == pytest.approx(1)
    rows = d.by_element("element")
    assert {r.name for r in rows} <= {"B1.1", "B1.3", "B1.5"}
    assert sum(r.power for r in rows) == pytest.approx(d.power.sum())
    assert [r.name for r in d.by_element("type")] == ["BEND"]
    assert [r.name for r in d.by_element("field")] == ["bend"]
    names, m = d.matrix({"a": (0, 8), "b": (8, 30)}, "element")
    assert names == [r.name for r in rows] and m.sum(axis=1) == pytest.approx(
        [r.power for r in rows])
    f = tmp_path / "a.csv"
    write_table(f, rows)
    assert f.read_text().startswith("name,power,") and len(f.read_text().splitlines()) == 1 + len(rows)
    with pytest.raises(ValueError):
        d.by_element("magnet")


def test_fringe_ramps_are_a_field_of_their_own():
    from shinku.kosen.post import source_labels
    from test_sources import _table

    t = _table([("DRIFT", {"L": 1.0}), ("BEND", {"L": 1.0, "ANGLE": 0.01, "F1": 0.1, "FB1": 0.1,
                                                "FB2": 0.0, "FRINGE": 1.0}), ("DRIFT", {"L": 1.0})])
    src, _ = build_sources(t, ds_max=0.005)
    names, k = source_labels(src, t, "field")
    ramp = names[k] == "bend, fringe ramp"
    assert set(names) == {"bend", "bend, fringe ramp"}
    assert src.s[ramp & (src.s < 1.5)].max() < 1.1 < src.s[~ramp].min()
    assert src.s[~ramp].max() < 1.95 < src.s[ramp & (src.s > 1.5)].min()


def test_spectrum_is_that_of_the_theory(light):
    from scipy.integrate import quad
    from scipy.special import kv

    _, src, _, _, direct, _ = light
    q = energy_spectrum(direct, edges=energy_edges(1e-3, 1e7, 10))
    assert q.power.sum() == pytest.approx(direct.power.sum(), rel=1e-4)
    assert q.photons.sum() == pytest.approx(direct.photons.sum(), rel=0.01)
    ec = src.critical_energy[src.g > 0]
    assert np.ptp(ec) < 1e-9 * ec[0]
    # S(y) = 9 sqrt(3) / (8 pi) y int_y^inf K_5/3; half of the power is above y = 1

    def part(a, b):         # integral of S from a to b, by parts
        def tail(y):
            return quad(lambda v: kv(5 / 3, v), y, 60, limit=200)[0]
        return quad(lambda y: 9 * np.sqrt(3) / (8 * np.pi) * y * tail(y), a, b)[0]

    for a, b in ((0.1, 1.0), (1.0, 3.0)):
        p = q.above(a * ec[0])[0] - q.above(b * ec[0])[0]
        assert p / direct.power.sum() == pytest.approx(part(a, b), rel=0.01)


def test_spectra_of_reflected_light_add_up(light):
    *_, direct, refl = light
    e = energy_edges(1e-3, 1e7, 5)
    away, later = (energy_spectrum(refl, k, e) for k in ("leaving", "reflected"))
    assert away.power.sum() == pytest.approx(refl.reflected_power, rel=3e-3)
    assert later.power.sum() == pytest.approx(refl.power.sum(), rel=1e-3)
    total = energy_spectrum(refl, "absorbed", e)
    assert total.power.sum() + refl.lost_power + refl.unfinished_power == pytest.approx(
        direct.power.sum(), rel=0.02)
    # a part of the wall, through the masks of Deposits
    m = direct.point[:, 0] > np.median(direct.point[:, 0])
    a, b = energy_spectrum(refl, "first", e, m), energy_spectrum(refl, "first", e, ~m)
    whole = energy_spectrum(refl, "first", e)
    assert a.power + b.power == pytest.approx(whole.power, abs=1e-6 * whole.power.max())
    assert a.power.sum() == pytest.approx(refl.first.power[m].sum(), abs=3e-3 * direct.power.sum())
    mono = refl.power.sum() / (refl.photons.sum() * E_CHARGE)
    assert later.power.sum() / later.photons.sum() / E_CHARGE == pytest.approx(mono, rel=0.01)
    with pytest.raises(ValueError, match="direct light only"):
        energy_spectrum(direct, "reflected")


def test_locate_inverts_the_frame():
    t = ring_table()
    rng = np.random.default_rng(1)
    want, pts = [], []
    for _ in range(60):
        i = int(rng.integers(len(t) - 1))
        s = t.s[i] + rng.random() * t.param["L"][i]
        x, y = rng.normal(size=2) * 0.02
        r, ex, ey, _ = element_frame(t, i, s)
        want.append((s, x, y))
        pts.append(r + x * ex + y * ey)
    want = np.array(want)
    assert locate(pts, t) == pytest.approx(want, abs=1e-9)
    assert locate(pts, t, want[:, 0] + 0.3, reach=4.0) == pytest.approx(want, abs=1e-9)


def test_aperture_and_areas(light):
    t, _, _, scene, *_ = light
    r = aperture(scene, t, [0.5, 2.5, 6.0], [0, 90, 180, 270])
    assert r == pytest.approx(np.tile([RX, RY, RX, RY], (3, 1)), abs=2e-5)
    a = cell_areas(scene, t, np.linspace(0.1, 1.9, 5), np.linspace(-180, 180, 361))
    around = 2 * np.pi * RY + 4 * (RX - RY)
    assert np.nansum(a) == pytest.approx(1.8 * around, rel=1e-3)


# ---- joints -----------------------------------------------------------------------

def test_joints_against_a_gasket_in_the_wall(light):
    t, src, wall, scene, *_ = light
    s0, w = 7.4, 1e-3
    names = [(s0, "gasket"), (0.3, "dark"), (8.0, "next")]
    hs = (1e-4, 3e-4)
    found = scan_joints(src, t, scene, names, hs, width=w, h_res=2e-4, select=src.s < 9)
    assert {q.name for q in found[:2]} == {"gasket", "next"} and found[-1].name == "dark"
    assert found[-1].power == 0 and found[0].power >= found[1].power
    q = next(q for q in found if q.name == "gasket")
    assert q.side == "+x" and q.x == pytest.approx(RX, abs=1e-4) and q.source.startswith("B1.")
    sel = src.s < 9
    for h in hs:
        b = WallBuilder("-y").pipe(0, t.s[-1], racetrack(RX, RY))
        b.modify(s0 - w / 2, s0 + w / 2, lambda p, h=h: inset(p, h))
        sc = b.build().to_scene(t)
        d = deposits(direct_light(src, t, sc, select=sel, h_res=2e-4, max_sub=2048, n_power=8,
                                  n_number=2), sc)
        on = d.power[np.abs(d.s - s0) < w / 2 + 1e-7].sum()
        assert q.powers[h] == pytest.approx(on, rel=0.02)
    assert q.flush == pytest.approx(q.line_power * w)
    assert q.flush < q.powers[1e-4] < q.powers[3e-4] == q.power


def test_joint_shadow_from_the_section(light, monkeypatch):
    # the two ways to get the distance of a ray from the wall at the joint agree
    from shinku.kosen import joints

    t, src, _, scene, *_ = light
    kw = dict(h_res=2e-4, select=src.s < 9, refine=0)
    near = scan_joints(src, t, scene, [7.4, 8.0], **kw)
    monkeypatch.setattr(joints, "NEAR", 0.0)
    far = scan_joints(src, t, scene, [7.4, 8.0], **kw)
    for a, b in zip(near, far):
        assert a.s == b.s and a.power > 0
        for h in (1e-4, 3e-4, 5e-4):
            assert b.powers[h] == pytest.approx(a.powers[h], rel=0.03)


def test_joint_position_not_well_known(light):
    t, src, _, scene, *_ = light
    a = scan_joints(src, t, scene, [Joint(7.0, "a"), Joint(7.0, "b", 0.05)], select=src.s < 9)
    a = {q.name: q for q in a}
    assert a["b"].power >= a["a"].power and abs(a["b"].s_worst - 7.0) <= 0.05


def test_joint_lists(light, tmp_path, capsys):
    t, src, _, scene, *_ = light
    b = WallBuilder("-y").pipe(0, 2, racetrack(RX, RY)).joint(1.0, "one").joint(1.5)
    w = b.build()
    f = tmp_path / "a.wall3d"
    w.write(f)
    assert Wall3D.read(f).joints == [(1.0, "one"), (1.5, "")] == WallBuilder.from_wall(w).build().joints
    assert [j.name for j in read_joints(f)] == ["one", ""]
    c = tmp_path / "j.csv"
    c.write_text("# a comment\ns,name,tolerance,note\n7.0,x,0.01,hello\n8,y,,\n")
    j = read_joints(c)
    assert j == [Joint(7.0, "x", 0.01, "hello"), Joint(8.0, "y")]
    found = scan_joints(src, t, scene, j, select=src.s < 9)
    text = joint_report(found)
    assert "2 joints" in text and "hello" in text and "flush" in text
    write_joint_lights(tmp_path / "out.csv", found)
    assert len((tmp_path / "out.csv").read_text().splitlines()) == 3
    w.sections[0].name = "flange 1"
    assert [q.s for q in joints_from_sections(w)] == [0.0]
    (tmp_path / "b.wall3d").write_text(WallBuilder().pipe(0, 1, racetrack(RX, RY)).build().to_text())
    assert main(["none.sad", str(tmp_path / "b.wall3d")]) == 2
    assert "only holds the shape" in capsys.readouterr().err


# ---- figures -------------------------------------------------------------------------

def test_figures(light, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    from shinku.kosen import plots as p
    from shinku.kosen.heat import HeatModel

    plt.close("all")                     # figures left open by other tests
    t, src, _, scene, direct, refl = light
    d, a = deposits(direct, scene, src, t), deposits(refl, scene, src, t)
    e = np.linspace(3, 12, 91)
    p.plot_profile({"direct": d, "absorbed": a}, e, log=True, z=lambda s: 5 - s)
    p.plot_radii(scene, t, e, up="-y")
    p.plot_unrolled(a, e, np.linspace(-180, 180, 73), scene, up="-y")
    p.plot_unrolled(a, e)
    p.plot_around({"direct": d, "absorbed": a}, up="-y")
    s = {k: energy_spectrum(refl, k) for k in ("direct", "leaving", "absorbed")}
    for q in ("power", "photons", "bandwidth"):
        p.plot_spectrum(s, quantity=q)
    p.plot_origins(d.by_element("element"), n=2)
    p.plot_source_map(d, e, np.linspace(0, 9, 60))
    p.plot_plan(src, t, scene, (2, 12), rays=d[d.s > 7])
    p.plot_plan(src, t, scene, (2, 12), vertical=True, up="-y")
    p.plot_across(d, np.linspace(-1e-3, 1e-3, 41), up="-y")
    p.plot_face(d, np.linspace(0.039, 0.0401, 20), np.linspace(-1e-3, 1e-3, 20), up="-y")
    p.plot_3d(scene, t, (3, 12), a, n=200)
    p.plot_3d(scene, t, (3, 12), a, n=200, up="-y", z=lambda s: 5 - s, rings=[4.0, 6.0, 20.0])
    m = HeatModel("box", cell=2e-3).add("a", 300, (0, 0.02), (0, 0.02), (0, 0.01))
    r = m.cool(1e4, 2, 0.01).heat_area(100, 2, 0.0, (0.008, 0.012), (0.008, 0.012)).solve()
    p.plot_temperature(r, 1, 0.01)
    p.plot_temperature_lines(r, 0, {"top": (0.01, 1e-4), "deep": (0.01, 8e-3)})
    j = scan_joints(src, t, scene, [Joint(7.0, "a"), Joint(8.0)], h_res=2e-3, select=src.s < 9)
    p.plot_joints(j)
    for i in plt.get_fignums():
        plt.figure(i).savefig(tmp_path / f"{i}.png")
    assert len(list(tmp_path.glob("*.png"))) == 19
    plt.close("all")


def test_error_of_a_spectrum():
    from shinku.kosen.post import _binned

    rng = np.random.default_rng(1)
    edges = np.geomspace(1.0, 100.0, 5)
    runs = [_binned(np.exp(rng.uniform(0, np.log(100), n)), np.full(n, 2.0), edges)
            for n in rng.poisson(400, 1000)]
    for value, error in (("photons", "photons_error"), ("power", "power_error")):
        spread = np.std([getattr(r, value) for r in runs], axis=0)
        assert np.mean([getattr(r, error) for r in runs], axis=0) == pytest.approx(spread, rel=0.1)
    a, b = runs[:2]
    assert (a - b).photons_error == pytest.approx(np.hypot(a.photons_error, b.photons_error))
