"""Chambers without an accelerator, conductances, the line, and the command."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from shinku.kiryu.chamber import (  # noqa: E402
    Chamber,
    circle,
    ellipse,
    polygon,
    racetrack,
    read_stl,
    rectangle,
    refine,
)
from shinku.kiryu.cli import main  # noqa: E402
from shinku.kiryu.conductance import (  # noqa: E402
    aperture,
    beam,
    conductance,
    duct,
    effective_speed,
    speed_at,
    tube,
    tube_intensity,
    tube_transmission,
)
from shinku.kiryu.gas import Adsorption, Diffusion, PowerLaw, bake, mean_speed  # noqa: E402
from shinku.kiryu.line import Line  # noqa: E402
from shinku.kiryu.model import Model, write_profile  # noqa: E402
from shinku.kiryu.port import Port  # noqa: E402
from shinku.kiryu.pumpdown import pump_down  # noqa: E402
from shinku.kiryu.pumpdown import volume as inside  # noqa: E402
from shinku.kiryu.solve import view  # noqa: E402


def volume(v, f):
    c = v[f]
    return -np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])) / 6     # normals inwards


def closed(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    there, back = {tuple(q) for q in e}, {tuple(q[::-1]) for q in e}
    return len(there) == len(e) and there == back


def test_shapes():
    a = np.linspace(0, 2 * np.pi, 20001)
    for shape, area in [(circle(0.2), np.pi * 0.01), (rectangle(0.2, 0.1), 0.02),
                        (ellipse(0.2, 0.1), np.pi * 0.005),
                        (racetrack(0.2, 0.1), 0.01 + np.pi * 0.0025),
                        (racetrack(0.1, 0.2), 0.01 + np.pi * 0.0025),
                        (polygon([(1, -1), (1, 1), (-1, 1), (-1, -1)]), 4)]:
        r = shape.radius(a)
        assert 0.5 * trapezoid(r**2, a) == pytest.approx(area, rel=1e-6)
    with pytest.raises(ValueError, match="seen from the origin"):
        polygon([(1, 0), (2, 0), (2, 1)])


def test_parts_are_closed_and_have_their_volume():
    ch = Chamber(96)
    ch.pipe("cone", 0.1, 0.3, to=0.05, direction=(1, 1, 0)).box("box", (0.1, 0.2, 0.3))
    ch.bend("bend", rectangle(0.04, 0.03), 0.2, 90, toward=(0, 1, 0))
    want = {"cone": np.pi / 12 * 0.3 * (0.01 + 0.005 + 0.0025), "box": 0.006,
            "bend": 0.04 * 0.03 * 0.2 * np.pi / 2}
    for name, (v, f, t) in ch._mesh.items():
        assert closed(f)
        assert volume(v, f) == pytest.approx(want[name], rel=2e-3)
        v2, f2, t2 = refine(v, f, t, 0.02)
        assert closed(f2)
        assert volume(v2, f2) == pytest.approx(volume(v, f), rel=1e-9)
        c = v2[f2]
        assert np.linalg.norm(c - np.roll(c, 1, axis=1), axis=2).max() <= 0.02
    # the inside is known for every kind
    b = ch.bodies["bend"]
    p = b.place(np.array([0.0, 0.0199, 0.0201, 0]), np.array([0.0149, 0, 0, 0.0151]),
                np.full(4, 0.1))
    assert list(b.depth(p) > 0) == [True, True, False, False]


def test_tube_formulas():
    for x, w in [(0.1, 0.9524), (1, 0.6720), (2, 0.5142), (10, 0.1910), (100, 0.0253)]:
        assert tube_transmission(x, 2) == pytest.approx(w, abs=6e-5)     # known values
    for x in (1e-2, 2e3):       # the parts join
        assert tube_transmission(x * 0.9999, 2) == pytest.approx(
            tube_transmission(x * 1.0001, 2), rel=1e-3)
    assert tube(1000, 0.1) == pytest.approx(duct(0.1) / 1000, rel=1e-3)
    assert effective_speed(1.0, 1.0, 1.0) == pytest.approx(1 / 3)
    # 1 cm^2, nitrogen at 20 C: 11.8 l/s
    assert aperture(1e-4) == pytest.approx(11.77e-3, rel=2e-3)


def test_duct_of_any_section():
    v = mean_speed("N2")
    assert duct(circle(0.1)) == pytest.approx(np.pi / 12 * 1e-3 * v, rel=2e-3)
    # a square: the integral of the chords in closed form
    square = 4 * 1e-3 * (np.log(1 + 2**0.5) + (1 - 2**0.5) / 3) * v / 8
    assert duct(rectangle(0.1, 0.1)) == pytest.approx(square, rel=3e-3)
    # an outline that is not seen from one point, and does not depend on the way round
    u = np.array([(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)]) * 0.01
    assert duct(u) == pytest.approx(duct(u[::-1]), rel=3e-3)


def test_conductance_and_reciprocity():
    ch = Chamber().pipe("a", 0.1, 0.1, ends=("in", "a")).pipe(
        "b", rectangle(0.12, 0.05), 0.1, after="a", ends=(None, "out"))
    one = conductance(ch, "in", "out", ["N2", "H2"], n=60_000)
    back = conductance(ch, "out", "in", ["N2"], n=60_000)
    assert one.lost < 1e-4
    assert one.value["N2"] == pytest.approx(back.value["N2"],
                                           abs=4 * np.hypot(one.error["N2"], back.error["N2"]))
    assert one.value["H2"] / one.value["N2"] == pytest.approx(
        mean_speed("H2") / mean_speed("N2"))
    t = Chamber(96).pipe("t", 0.1, 0.2, ends=("in", "out"))
    r = conductance(t, "in", "out", ["N2"], n=60_000)
    assert r.value["N2"] == pytest.approx(tube(0.2, 0.1), rel=0.02)
    # joined by after: a bend and pipes, nothing left between them
    e = Chamber().pipe("a", 0.1, 0.1, ends=("in", None)).bend("b", 0.1, 0.1, 90, after="a").pipe(
        "c", 0.1, 0.1, after="b", ends=(None, "out"))
    r = conductance(e, "in", "out", ["N2"], n=20_000)
    assert r.lost < 1e-4
    assert 0.85 < r.transmission / tube_transmission(0.2 + 0.05 * np.pi, 0.1) < 1.0
    with pytest.raises(ValueError, match="already follows"):
        e.pipe("d", 0.1, 0.1, after="a")


def branch():
    ch = Chamber().pipe("main", 0.1, 0.4, ends=("gas", "main"))
    return ch.pipe("port", 0.06, 0.2, start=(0, 0, 0.2), direction=(1, 0, 0), ends=(None, "pump"))


def test_branch_is_one_volume():
    m = Model(branch(), 0.02, 256)
    assert m.exchange.lost < 1e-5
    # the wall without the opening of the branch (two cylinders that cross)
    y = np.linspace(-0.03, 0.03, 20001)
    hole = trapezoid(2 * np.sqrt(0.03**2 - y**2) / np.sqrt(1 - (y / 0.05) ** 2), y)
    n = 48 / np.pi * np.sin(np.pi / 48)          # polygon instead of a circle
    assert m.area("main") == pytest.approx(np.pi * 0.1 * 0.4 * n + np.pi * 0.0025 - hole, rel=5e-3)
    m.pump("p", "pump", speed={"N2": 0.05, "H2": 0.05})
    m.leak("in", {"N2": 1e-7}, tag="gas").outgassing({"main": {"H2": 1e-8}})
    r = m.solve()
    p = r.at([(0, 0, 0.05), (0.18, 0, 0.2), (0.5, 0, 0)][:2])
    assert p["total"] == pytest.approx(p["N2"] + p["H2"])
    # the pump sees Q / S; the chamber more, by the pipe between
    k = m.patches.select("pump")
    cells = np.unique(m.patches.strip_patch[k])
    a = m.exchange.area[cells]
    assert (r["N2"].pressure[cells] @ a) / a.sum() == pytest.approx(1e-7 / 0.05, rel=1e-9)
    assert 0.9 * 1e-7 / 0.05 < p["N2"][1] < p["N2"][0]
    assert sum(q[3] for q in r.balance() if q[1] == "pump" and q[0] == "H2") == pytest.approx(
        1e-8 * m.area("main"), rel=1e-9)
    with pytest.warns(UserWarning, match="not inside"):
        assert np.isnan(r.at([(0.5, 0, 0)])["N2"][0])


def test_no_pump_same_pressure_and_obstacle():
    ch = Chamber().box("room", (0.3, 0.2, 0.2)).box("block", (0.1, 0.1, 0.1), solid=True)
    m = Model(ch, 0.05, 256)
    assert m.area("block") == pytest.approx(0.06, rel=0.02)
    assert m.area("room") == pytest.approx(0.32, rel=0.02)
    assert m.exchange.lost == 0
    # weakly pumped: one pressure Q / S everywhere, also in front of the block
    m.pump("all", "room", speed={"N2": 1e-4}).leak("q", {"N2": 1e-6}, tag="block")
    r = m.solve()
    assert r.wall() == pytest.approx(np.full(len(m.patches), 0.01), rel=1e-3)
    assert ch.depth([(0, 0, 0), (0.1, 0, 0), (0.2, 0, 0)])[1] > 0
    assert np.all(ch.depth([(0, 0, 0), (0.2, 0, 0)]) < 0)


def walls(chamber, n=100, seed=2):
    """Area by tag that is left of the walls, from many points on every triangle."""
    p = Model(chamber, 0.05, 2).patches
    a = np.sort(np.random.default_rng(seed).random((n * len(p.corners), 2)), axis=1)
    b = np.column_stack([a[:, 0], a[:, 1] - a[:, 0], 1 - a[:, 1]])
    ok = p.valid(np.repeat(np.arange(len(p.corners)), n), b).reshape(-1, n).mean(axis=1)
    return {t: float((p.tri_area * ok)[p.tag == i].sum()) for t, i in p.scene.tags.items()}


def _near(x):
    return pytest.approx(x, rel=5e-3, abs=1e-5)


def test_walls_in_the_same_plane_count_once():
    near = _near
    a, b = ("a", (0.2, 0.2, 0.4)), ("b", (0.4, 0.2, 0.2), (0.2, 0, 0.1))
    # b crosses a; its top, bottom and one side lie on those of a
    q = walls(Chamber().box(*a).box(*b))
    assert q == {"a": near(0.36), "b": near(0.28)}
    q = walls(Chamber().box(*b).box(*a))
    assert q == {"a": near(0.30), "b": near(0.34)}
    # three times the same box: the first stays
    ch = Chamber()
    for name in "abc":
        ch.box(name, (0.2, 0.2, 0.2))
    assert walls(ch) == {"a": near(0.24), "b": 0, "c": 0}
    # a tag of its own goes before the order: an end, and a mark
    ch = Chamber().pipe("main", 0.1, 0.4).pipe("side", 0.04, 0.4, start=(0.01, 0, 0),
                                               ends=("in", None))
    end = 48 / 2 * np.sin(2 * np.pi / 48) * 0.02**2
    assert walls(ch)["in"] == near(end)
    ch = Chamber().box("a", (0.2, 0.2, 0.2)).box("b", (0.2, 0.1, 0.2))
    ch.mark("spot", (0.1, 0, 0), (0.02, 0.1, 0.2), of="b")
    q = walls(ch)
    assert q == {"a": near(0.24 - 0.1 * 0.2), "b": near(0), "spot": near(0.02)}
    # volumes that only touch stay apart: both sides of the wall between them count
    q = walls(Chamber().box("a", (0.2, 0.2, 0.2)).box("b", (0.2, 0.2, 0.2), (0, 0, 0.2)))
    assert q == {"a": near(0.24), "b": near(0.24)}


def test_obstacles_on_walls():
    room, near = (0.4, 0.4, 0.4), _near
    block = (0.1, 0.1, 0.1)
    # on the floor: neither its bottom nor the floor below it meets gas
    ch = Chamber().box("room", room).box("block", block, (0, -0.15, 0), solid=True)
    assert walls(ch) == {"room": near(0.95), "block": near(0.05)}
    # sunk into the floor up to its top: only the floor is left
    ch = Chamber().box("room", room).box("block", block, (0, -0.25, 0), solid=True)
    assert walls(ch) == {"room": near(0.96), "block": 0}
    # two on each other
    ch = Chamber().box("room", room).box("one", block, (0, -0.05, 0), solid=True)
    ch.box("two", block, (0, 0.05, 0), solid=True)
    assert walls(ch) == {"room": near(0.96), "one": near(0.05), "two": near(0.05)}
    # on the wall, where a branch opens: its face towards the branch is free
    ch = Chamber().box("room", room).box("branch", (0.2, 0.2, 0.2), (0, 0, 0.25))
    ch.box("block", block, (0, 0, 0.15), solid=True)
    assert walls(ch)["block"] == near(0.06)


def test_rays_on_walls_in_the_same_plane():
    """Every hit belongs to the wall that stays, and the pressure without a pump is even."""
    ch = Chamber().box("a", (0.2, 0.2, 0.4)).box("b", (0.4, 0.2, 0.2), (0.2, 0, 0.1))
    ch.box("c", (0.2, 0.1, 0.4))
    m = Model(ch, 0.05, 1024)
    assert m.exchange.lost == 0 and m.area("c") < 1e-5
    assert m.area("a") == pytest.approx(0.36, rel=0.01)
    rng = np.random.default_rng(3)
    d = rng.normal(size=(20_000, 3))
    sc = m.patches.scene
    h = sc.trace(np.zeros((len(d), 3)) + [0.01, 0.02, 0.03], d)
    names = {i: t for t, i in sc.tags.items()}
    assert {names[t] for t in np.unique(h.tag)} == {"a", "b"}
    assert np.all((h.tag == sc.tags["a"]) == (h.object == 0))
    m.pump("all", "a", speed={"N2": 1e-4}).leak("q", {"N2": 1e-6}, tag="b")
    assert m.solve().wall()[m.exchange.area > 0] == pytest.approx(0.01, rel=2e-3)


def test_openings_that_another_part_hides():
    # bars across the whole length of a slit leave ten ducts
    bars = Chamber().pipe("slit", rectangle(0.03, 0.001), 0.001, ends=("in", "out"))
    for i in range(10):
        bars.box(f"bar {i}", (0.002, 0.0012, 0.001), (-0.0135 + 0.003 * i, 0, 0.0005), solid=True)
    r = conductance(bars, "in", "out", gases=["N2"], n=40_000)
    assert r.lost == 0 and r.area == pytest.approx(1e-5, rel=0.01)
    one = conductance(Chamber().pipe("a", rectangle(0.001, 0.001), 0.001, ends=("in", "out")),
                      "in", "out", gases=["N2"], n=40_000)
    # two of the eleven are half as wide
    half = conductance(Chamber().pipe("a", rectangle(0.0005, 0.001), 0.001, ends=("in", "out")),
                       "in", "out", gases=["N2"], n=40_000)
    assert r.value["N2"] == pytest.approx(9 * one.value["N2"] + 2 * half.value["N2"], rel=0.025)
    # a pump of which half is hidden: the speed belongs to the half that is left
    ch = Chamber().box("room", (0.2, 0.2, 0.2)).pipe("leg", rectangle(0.1, 0.2), 0.2,
                                                    start=(0.1, 0, 0), ends=(None, "pump"))
    ch.box("lid", (0.05, 0.2, 0.05), (0.125, 0, 0.2), solid=True)
    port = Port(ch.scene(), speeds={"pump": {"N2": 0.1}}, opening="room")
    assert port.area("pump") == pytest.approx(0.01, rel=0.01)
    assert port.sticking("N2")["pump"] == pytest.approx(0.1 / aperture(0.01), rel=0.01)
    with pytest.raises(ValueError, match="hidden"):
        conductance(Chamber().box("a", (0.2, 0.2, 0.2)).pipe("b", 0.05, 0.05, ends=("in", "out")),
                    "in", "a", gases=["N2"], n=100)


def test_speed_behind_a_pipe():
    ch = Chamber().pipe("t", 0.1, 0.1, ends=("in", "pump"))
    r = speed_at(ch, "in", speeds={"pump": {"N2": 0.1}}, gases=["N2"], n=60_000)
    # the end of the tube is the pump: 1/S = 1/C + 1/S0 - 1/(opening)
    want = 1 / (1 / tube(0.1, 0.1) + 1 / 0.1 - 1 / aperture(np.pi * 0.0025))
    assert r.speed["N2"] == pytest.approx(want, rel=0.02)


def test_mesh_and_stl(tmp_path):
    ch = Chamber().box("room", (0.1, 0.1, 0.1))
    ch.scene().write_stl(tmp_path / "room.stl")
    c = read_stl(tmp_path / "room.stl")
    text = "solid x\n" + "".join(
        "facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {p[0]} {p[1]} {p[2]}\n" for p in q)
        + "endloop\nendfacet\n" for q in 1e3 * c) + "endsolid x\n"
    (tmp_path / "mm.stl").write_text(text)
    for name, scale in [("room.stl", 1.0), ("mm.stl", 1e-3)]:
        m = Chamber().stl("room", tmp_path / name, scale)
        m.mark("pump", (0.05, 0, 0), (1e-3, 0.2, 0.2)).mark("leak", (-0.05, 0, 0), 0.02)
        q = Model(m, 0.025, 128)
        assert q.exchange.lost == 0
        assert q.area("pump") == pytest.approx(0.01, rel=0.03)
        assert 0 < q.area("leak") < 0.002
    with pytest.raises(ValueError, match="no surface in its region"):
        ch.mark("nowhere", (1, 1, 1), 0.01).scene(0.05)


def test_line():
    # even gas, a pump at each end: parabola
    n, L, c, q, S = 400, 10.0, 0.1, 1e-8, 0.05
    a = Line(np.linspace(0, L, n + 1), c).source(q, (0, L)).pump(S, 0.0).pump(S, L)
    p, s = a.solve(), a.s
    # (the pumps sit in the middle of the first and last cell)
    assert p == pytest.approx(q * L / 2 / S + q / (2 * c) * s * (L - s), rel=7e-3)
    # even pump and gas: q / S'; a lump of gas falls as cosh to the closed end
    b = Line(np.linspace(0, L, n + 1), c).source(q, (0, L)).pump(0.1, (0, L))
    assert b.solve() == pytest.approx(np.full(n, q / 0.1))
    d = Line(np.linspace(0, L, n + 1), c).source(1e-7, 5.0).pump(0.1, (0, L)).solve()
    assert d[320] / d[280] == pytest.approx(np.cosh(1.9875) / np.cosh(2.9875), rel=1e-3)
    # a ring does not know where it was cut
    e = np.linspace(0, L, n + 1)
    here = Line(e, c, ring=True).source(1e-7, 3.0).pump(S, 9.0).solve()
    there = Line(e, c, ring=True).source(1e-7, 8.0).pump(S, 4.0).solve()
    assert np.roll(here, n // 2) == pytest.approx(there)
    assert here.max() - here.min() == pytest.approx(1e-7 / c / (1 / 4 + 1 / 6), rel=2e-2)
    with pytest.raises(ValueError, match="nothing pumps"):
        Line([0, 1, 2], 1.0).solve()


FILE = """
title = "T piece </script>"
length_unit = "mm"
speed_unit = "l/s"
[model]
size = 25
rays = 64
[[part]]
name = "main"
shape = 100
length = 300
ends = ["in", ""]
[[part]]
name = "port"
shape = { rectangle = [60, 40] }
length = 150
start = [0, 0, 150]
direction = [1, 0, 0]
ends = ["", "pump"]
[[pump]]
tag = "pump"
speed = { N2 = 50, H2 = 60 }
[[gas]]
tag = "main"
rate = { H2 = 1e-8 }
[[gas]]
name = "leak"
tag = "in"
total = { N2 = 1e-8 }
[[line]]
name = "axis"
from = [0, 0, 10]
to = [0, 0, 290]
n = 5
[[curve]]
name = "to the pump"
points = [[0, 0, 20], [0, 0, 150], [140, 0, 150]]
step = 30
[[speed]]
at = "in"
n = 2000
"""


def test_command(tmp_path, capsys):
    (tmp_path / "t.toml").write_text(FILE)
    assert main([str(tmp_path / "t.toml"), "-o", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "effective speed at in" in out and "leak" in out and "H2" in out
    rows = (tmp_path / "out" / "axis.csv").read_text().splitlines()
    assert rows[0] == "s_m,p_H2_Pa,p_N2_Pa,p_total_Pa" and len(rows) == 6
    rows = (tmp_path / "out" / "to the pump.csv").read_text().splitlines()
    assert rows[0] == "s_m,x_m,y_m,z_m,p_H2_Pa,p_N2_Pa,p_total_Pa,n_H2_m-3,n_N2_m-3"
    assert len(rows) == 11 and rows[-1].startswith("0.27,0.14,0,0.15,")
    page = (tmp_path / "out" / "wall.html").read_text()
    assert page.count("</script>") == 1 and "&lt;/script&gt;" in page
    data = json.loads(re.search(r"const D=(\{.*\}),\$=", page).group(1))
    assert list(data["p"]) == ["total", "H2", "N2"] and "pump" in data["tags"]
    vtk = (tmp_path / "out" / "wall.vtk").read_text()
    assert "SCALARS p_total_Pa float 1" in vtk
    # mistakes are named
    for old, new, text in [('shape = 100', 'shap = 100', "unknown entry shap"),
                           ('tag = "pump"\n', 'tag = "pmp"\n', "pmp"),
                           ('"l/s"', '"l/h"', "speed_unit"),
                           ('step = 30\n', "step = 30\nn = 4\n", "step or n"),
                           ('length = 300\n', "", "length is missing")]:
        (tmp_path / "bad.toml").write_text(FILE.replace(old, new))
        assert main([str(tmp_path / "bad.toml"), "-o", str(tmp_path / "bad")]) == 1
        assert text in capsys.readouterr().err


def test_figures(tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    from shinku.kiryu import plots

    m = Model(branch(), 0.03, 64).pump("p", "pump", speed={"N2": 0.05, "H2": 0.05})
    r = m.outgassing({"main": {"H2": 1e-8, "N2": 1e-9}}).solve()
    q = r.along((0, 0, 0.01), (0, 0, 0.39), 5, 256)
    write_profile(tmp_path / "p.csv", q)
    ax = plots.plot_pressure(q, unit="mbar", measured=([0.1], [1e-7]))
    assert len(ax.get_lines()) == 4
    assert ax.get_lines()[0].get_ydata() == pytest.approx(0.01 * q["total"])
    plots.plot_wall(r, "H2")
    plots.plot_balance(r)
    plots.plot_speeds({"a": {"H2": 1.0, "N2": 0.5}, "b": {"H2": 0.7}})


def test_example_of_the_orifice(tmp_path):
    pytest.importorskip("matplotlib")
    ex = Path(__file__).resolve().parents[1] / "examples/chamber/orifice.py"
    r = subprocess.run([sys.executable, ex, tmp_path, "20000"], check=True, capture_output=True,
                       text=True, env={**os.environ, "MPLBACKEND": "Agg"})
    q = {k.strip(): (float(v), float(e)) for k, v, e in
         re.findall(r"^  (.*?)\s+(0\.\d+) \+- (0\.\d+)$", r.stdout, re.M)}
    # a straight hole as thick as it is wide; the edges in the order of their losses
    assert q["straight hole"][0] == pytest.approx(tube_transmission(1, 1), abs=0.015)
    w = [q[f"cone {a} deg, land 0.1 mm"][0] for a in (30, 45, 60)]
    assert 0.88 < w[0] < w[1] < w[2] < 1
    assert q["cone 60 deg, land 1 mm"][0] < tube_transmission(0.1, 1) + 0.01
    for t, a, e, b in re.findall(r"diameter (\S+): (\S+) \+- (\S+), Berman (\S+)", r.stdout):
        assert abs(float(a) - float(b)) < 5 * float(e) + 1e-3, t
    assert (tmp_path / "orifice.png").exists()


def example(name, folder, n):
    pytest.importorskip("matplotlib")
    ex = Path(__file__).resolve().parents[1] / f"examples/chamber/{name}.py"
    r = subprocess.run([sys.executable, ex, folder, str(n)], check=True, capture_output=True,
                       text=True, env={**os.environ, "MPLBACKEND": "Agg"})
    assert (folder / f"{name}.png").exists()
    return r.stdout


def test_example_of_conductances_in_series(tmp_path):
    text = example("series", tmp_path, 4000)
    rows = re.findall(r"^ +[\d.]+ +(\S+) \+- (\S+) +(\S+) +(\S+) \(.*?\) +(\S+) \(", text, re.M)
    assert len(rows) == 6
    for w, e, exact, plain, once in np.array(rows, dtype=float):
        assert abs(w - exact) < 5 * e
        assert plain < once < exact and once > 0.95 * exact
    big = re.search(r"vessel 8 d: (\S+) \+- (\S+)", text)
    assert abs(float(big[1]) - tube_transmission(2, 1) / 2) < 5 * float(big[2]) + 0.003


def test_example_of_the_test_dome(tmp_path):
    text = example("test_dome", tmp_path, 128)
    middle = re.findall(r"(\S+) \+-", re.search(r"^ +0\.50 .*$", text, re.M)[0])
    np.testing.assert_allclose(np.array(middle, dtype=float), [1.005, 1.015, 1.06], atol=0.02)
    for h, a, b in re.findall(r"H = (\S+): (\S+) to (\S+) at all", text):
        assert float(a) == pytest.approx(1 / (1 - float(h)), rel=0.01) == float(b)


def test_example_of_the_cavity(tmp_path):
    text = example("cavity", tmp_path, 2000)
    rows = [np.array(q.split(), dtype=float)
            for q in re.findall(r"^ +(0\.\d+(?: +0\.\d+){8}) ", text, re.M)]
    assert len(rows) == 4
    for s, *w, deep in rows:
        assert w[0] == pytest.approx(s / (s + (1 - s) / 2), rel=0.1)         # shallow: 0.25 d
        assert max(w) < 1
    assert rows[1][7] == pytest.approx(rows[1][8], rel=0.15)                    # s = 0.01, 16 d


def test_beam_from_a_tube():
    # the formula summed over all directions is the transmission, for every length
    for q in (0.3, 1, 4, 20):
        t = np.unique(np.r_[np.linspace(0, np.pi / 2, 20001), np.arctan(1 / q)])
        total = trapezoid(2 * np.sin(t) * tube_intensity(np.degrees(t), q, 1), t)
        assert total == pytest.approx(tube_transmission(q, 1), rel=1e-5)
        assert tube_intensity(0, q, 1) == pytest.approx(1)
    b = beam(Chamber(180).pipe("w", 0.01, 0.02, ends=("in", "out")), "in", "out", n=60_000)
    assert b.transmission == pytest.approx(tube_transmission(2, 1), abs=0.01)
    a, j, e = b.intensity([0, 10, 20, 30, 45, 60, 75, 90])
    assert np.all(np.abs(j - tube_intensity(a, 2, 1)) < 4 * e + 0.01)
    np.testing.assert_allclose(np.linalg.norm(b.direction, axis=1), 1)
    assert np.all(b.position[:, 2] == pytest.approx(0.02))
    assert b.share(90)[0] == 1 and b.share(10)[0] > 2 * np.sin(np.radians(10)) ** 2
    # a thin opening: the cosine law
    b = beam(Chamber(180).pipe("w", 0.01, 1e-5, ends=("in", "out")), "in", "out", n=60_000)
    a, j, e = b.intensity([0, 20, 40, 60, 90])
    assert np.all(np.abs(j - np.cos(np.radians(a))) < 4 * e + 0.005)


def test_walls_at_different_temperatures():
    def model(cold=None):
        ch = Chamber(24).pipe("warm", 0.1, 0.1, ends=("pump", None))
        ch.pipe("tube", 0.04, 0.06, after="warm").pipe("cold", 0.1, 0.1, after="tube")
        m = Model(ch, 0.02, n_rays=256)
        if cold:
            m.wall_temperature({"cold": cold})
        # source and pump at the same place: no net flow
        return m.pump("p", "pump", speed={"H2": 1e-4}).leak("gas", {"H2": 1e-6}, tag="pump")

    middle = [[0, 0, 0.21]]
    r, one, same = model(77).solve(), model().solve(), model(293.15).solve()
    p, tag = r.model.patches, r.model.patches.scene.tags
    k = (p.patch_tag == tag["cold"]) & (r.model.exchange.area > 0)
    warm = r.wall()[p.patch_tag == tag["warm"]].mean()
    np.testing.assert_allclose(r.wall()[k] / warm, np.sqrt(77 / 293.15), rtol=1e-3)
    # a gauge at room temperature reads the same everywhere
    np.testing.assert_allclose(r["H2"].gauge_pressure()[k], warm, rtol=1e-3)
    # inside: warm molecules come through the mouth of the tube, the part f of all directions
    n = r.density_at(middle)["H2"][0]
    f, hot = (1 - 0.05 / np.hypot(0.05, 0.02)) / 2, np.sqrt(293.15 / 77)
    want = (1 + f * (hot - 1)) / (1 + f * (1 / hot - 1))
    assert r.at(middle)["H2"][0] / (n * 1.380649e-23 * 77) == pytest.approx(want, abs=0.01)
    np.testing.assert_allclose(r.on_curve(np.array([[0, 0, 0.2], *middle])).density["H2"][1], n,
                               rtol=5e-3)
    assert "cold 77 K" in r.report() and "another temperature" not in one.report()
    # one temperature: as before
    np.testing.assert_allclose(same.wall(), one.wall(), rtol=1e-12)
    np.testing.assert_allclose(same.at(middle)["H2"], one.at(middle)["H2"], rtol=1e-12)
    # the response stays that of the solution
    kiryu = r.model.kiryu
    v = view(p, np.array(middle), 512)
    q = r["H2"].source
    assert kiryu.response(v, "H2") @ q == pytest.approx(r["H2"].pressure_at(v), rel=1e-6)
    with pytest.raises(ValueError, match="above 0"):
        r.model.wall_temperature({"cold": 0})
    with pytest.raises(KeyError):
        r.model.wall_temperature({"cool": 77})


def test_wall_temperature_in_the_input_file(tmp_path, capsys):
    f = tmp_path / "c.toml"
    text = """
        [model]
        size = 0.02
        rays = 128
        [[part]]
        name = "main"
        shape = 0.1
        length = 0.2
        ends = ["pump", "far"]
        [[pump]]
        tag = "pump"
        speed = {N2 = 0.01}
        [[gas]]
        tag = "main"
        rate = {N2 = 1e-8}
        [wall_temperature]
        """
    f.write_text(text + "far = 20\n")
    assert main([str(f), "-o", str(tmp_path / "out")]) == 0
    assert "far 20 K" in (tmp_path / "out" / "report.txt").read_text()
    for bad in ("far = -5", "nowhere = 20", 'far = "cold"'):
        f.write_text(text + bad + "\n")
        assert main([str(f), "-o", str(tmp_path / "out")]) == 1
        assert "wall_temperature" in capsys.readouterr().err


def test_example_of_beaming(tmp_path):
    text = example("beaming", tmp_path, 10000)
    for j, e, theory in re.findall(r"deg (\S+) \+- (\S+) \(formula (\S+)\)", text):
        assert abs(float(j) - float(theory)) < 5 * float(e) + 0.02


def test_example_of_transpiration(tmp_path):
    text = example("transpiration", tmp_path, 128)
    ratio = [float(x) for x in re.findall(r"on the wall (\S+),", text)]
    assert ratio == pytest.approx([np.sqrt(77 / 293.15)] * 2, abs=2e-3)


def test_laws_of_outgassing():
    assert PowerLaw(1.0)(36000) == pytest.approx(0.1) and PowerLaw(1.0)(1) == PowerLaw(1.0)(60)
    wall = Diffusion(1e-3, 1e-10, hold=1e-3)
    assert wall(3600) == pytest.approx(1)
    # early: a half space; the two series agree where they meet
    assert wall.rate(10, 2.0) == pytest.approx(2 * np.sqrt(1e-10 / (np.pi * 10)), rel=1e-3)
    before, after = (wall.rate(3000 * (1 + d), 1.0) for d in (-1e-9, 1e-9))
    assert before == pytest.approx(after, rel=1e-6)
    # all the gas comes out
    t = np.r_[0, np.geomspace(1e-3, 1e6, 4000)]
    assert trapezoid(wall.rate(t, 5.0), t) == pytest.approx(5.0 * 1e-3, rel=2e-3)
    with pytest.raises(ValueError):
        Diffusion(1e-3, 0.0)


def vessel(speed=0.02):
    m = Model(Chamber(24).pipe("main", 0.3, 0.3, ends=("pump", None)), 0.06, n_rays=256)
    return m.pump("p", "pump", speed={"N2": speed, "H2O": speed})


def test_pumping_down():
    m = vessel()
    V = inside(m)
    assert V == pytest.approx(0.3 * 12 * np.sin(np.pi / 12) * 0.15**2, rel=0.01)
    m.outgassing({"main": {"H2O": 5e-6}}, law=PowerLaw(1.0))
    m.leak("valve", {"N2": 1e-9}, tag="main")
    t = np.r_[0, 1, 5, 10, 1e3, 1e5]
    h = pump_down(m, t, start={"N2": 0.01})
    p = h.mean()
    assert p["N2"][0] == pytest.approx(0.01)
    leak = 1e-9 / 0.02
    want = leak + (0.01 - leak) * np.exp(-t[:4] * 0.02 / V)
    np.testing.assert_allclose(p["N2"][:4], want, rtol=0.02)
    # late: gas load over speed, and the constant leak
    load = 5e-6 * m.area("main") * PowerLaw(1.0)(t[4:])
    np.testing.assert_allclose(p["H2O"][4:], load / 0.02, rtol=0.01)
    np.testing.assert_allclose(p["N2"][4:], m.solve().wall("N2").mean(), rtol=1e-3)
    r = h.state(1e3)
    k = {q[1]: q[3] for q in r.balance() if q[0] == "H2O"}
    assert k["source"] == pytest.approx(load[0], rel=1e-6)
    assert k["source"] + k["volume"] == pytest.approx(k["pump"]) and k["volume"] > 0
    middle = [[0, 0, 0.15]]
    np.testing.assert_allclose(h.at(middle)["total"][-1], h.state().at(middle)["total"])
    assert "gas in the chamber" in r.report()


def test_rise_with_the_pump_closed():
    m = vessel()
    m.outgassing({"main": {"N2": 1e-6}})
    steady = m.solve()
    # nothing changes from the steady state; then the pump is closed
    mean = m.exchange.area @ steady.wall() / m.exchange.area.sum()
    np.testing.assert_allclose(pump_down(m, [1, 100], start=steady).mean()["N2"], mean, rtol=1e-6)
    h = pump_down(m, [10, 100], start=steady, off="p")
    p = h.mean()["N2"]
    assert (p[1] - p[0]) / 90 == pytest.approx(1e-6 * m.area("main") / inside(m), rel=5e-3)
    assert h.state()["N2"].pumped == {"p": 0.0}
    again = pump_down(m, [200], start=h)
    assert again.mean()["N2"][0] == pytest.approx(steady.wall().mean(), rel=0.01)
    # a valve that opens after 5 s
    m.leak("valve", {"H2O": 1e-6}, tag="main", law=lambda t: float(t >= 5))
    p = pump_down(m, [4, 5, 6, 60], breaks=[5]).mean()["H2O"]
    assert p[0] == p[1] == 0 and p[3] == pytest.approx(1e-6 / 0.02, rel=0.02)
    rate = 0.02 / inside(m)
    assert p[2] == pytest.approx(1e-6 / 0.02 * (1 - np.exp(-rate)), rel=0.02)


def test_wrong_input_of_a_pump_down():
    m = vessel()
    with pytest.raises(ValueError, match="no gas"):
        pump_down(m, [1])
    with pytest.raises(ValueError, match="increase"):
        pump_down(m, [2, 1], start={"N2": 1e-3})
    with pytest.raises(ValueError, match="no pump"):
        pump_down(m, [1], start={"N2": 1e-3}, off="q")
    with pytest.raises(ValueError, match="0 or more"):
        pump_down(m, [1], start={"N2": -1})
    with pytest.raises(ValueError, match="another model"):
        pump_down(m, [1], start=pump_down(vessel(), [1], start={"N2": 1e-3}))
    with pytest.warns(UserWarning, match="no free molecular flow"):
        pump_down(m, [1], start={"N2": 10})
    m.outgassing({"main": {"N2": 1e-6}}, law=lambda t: -1)
    with pytest.raises(ValueError, match="law of a gas load"):
        pump_down(m, [1])


def test_a_tube_empties():
    # molecules left in a tube of 20 x 200 mm, closed at one end, after 2 ... 24 ms: 150 000
    # molecules with Maxwell speeds followed by a separate program (293.15 K, N2)
    t = np.array([0, 2, 6, 12, 24]) * 1e-3
    want = np.array([1, 0.6375, 0.3381, 0.1325, 0.0205])
    m = Model(Chamber().pipe("t", 0.02, 0.2, ends=("pump", None)), 0.004, n_rays=512)
    h = pump_down(m.pump("p", "pump", sticking=1.0), t, start={"N2": 1e-3})
    left = h.leaving["N2"] @ m.exchange.flight
    np.testing.assert_allclose(left / left[0], want, atol=0.01)


def test_pump_down_in_the_input_file(tmp_path, capsys):
    f = tmp_path / "c.toml"
    text = """
        [model]
        size = 0.02
        rays = 128
        [[part]]
        name = "main"
        shape = 0.1
        length = 0.2
        ends = ["pump", "far"]
        [[pump]]
        tag = "pump"
        speed = {N2 = 0.01, H2O = 0.01}
        [[gas]]
        tag = "main"
        rate = {H2O = 1e-6}
        """
    f.write_text(text + "decay = {power = 1}\n[pump_down]\nuntil = 1e4\nstart = {N2 = 0.01}\n")
    assert main([str(f), "-o", str(tmp_path / "out")]) == 0
    assert "state after 10000 s" in (tmp_path / "out" / "report.txt").read_text()
    q = np.genfromtxt(tmp_path / "out" / "history.csv", delimiter=",", names=True)
    assert q["time_s"][-1] == 1e4 and q["p_H2O_Pa"][-1] < 0.2 * q["p_H2O_Pa"][-10]
    for bad in ("decay = {}", "decay = {power = 1, thickness = 1}", "decay = {thickness = 1}",
                "decay = {power = 1, at = 0}", "[pump_down]", "[pump_down]\nuntil = 1\nfrom = 2"):
        f.write_text(text + bad + "\n")
        assert main([str(f), "-o", str(tmp_path / "out")]) == 1, bad
    capsys.readouterr()


def test_example_of_pumping_down(tmp_path):
    text = example("pump_down", tmp_path, 128)
    volume_over_speed, fall = (float(x) for x in re.findall(r"(?:V/S =|1/e in) (\S+) s", text))
    assert fall == pytest.approx(volume_over_speed, rel=0.02)
    assert re.findall(r"s +\S+ +(H2O|H2|N2) ", text)[0] == "H2O"


def test_diffusion_during_a_bakeout():
    q = {"thickness": 1e-3, "diffusivity": 1e-16, "energy": 48e3, "age": 1e7}
    heat = bake(423.15, 1e4, 5e4, ramp=1e3)
    assert heat == ((1e4, 293.15), (1.1e4, 423.15), (6.1e4, 423.15), (6.2e4, 293.15))
    warm, cold = Diffusion(**q, temperature=heat), Diffusion(**q)
    up = np.exp(-48e3 / 8.314462618 * (1 / 423.15 - 1 / 293.15))
    assert warm(5e3) == pytest.approx(cold(5e3), rel=1e-6)
    # after the bakeout: as after the longer time that it stands for
    t = np.linspace(1e4, 6.2e4, 200001)
    k = np.exp(-48e3 / 8.314462618 * (1 / np.interp(t, *zip(*heat)) - 1 / 293.15))
    assert k.max() == pytest.approx(up)
    assert warm(1e5) == pytest.approx(cold(1e5 - 5.2e4 + trapezoid(k, t)), rel=1e-6)
    for bad in ([(0, 300), (0, 400)], [(0, -1)], [1, 2, 3]):
        with pytest.raises(ValueError):
            Diffusion(**q, temperature=bad)


@pytest.mark.parametrize("heat", [None, bake(353.15, 1e4, 2e4, ramp=2e3)])
def test_water_on_the_wall(heat):
    from scipy.integrate import solve_ivp
    m = vessel()
    a = Adsorption(bins=20)
    t = np.array([10, 100, 1e3, 9e3, 1.5e4, 3e4, 4e4, 1e6])
    h = pump_down(m.adsorption("main", {"H2O": a}), t, temperature=heat)
    p = h.mean()["H2O"]
    # the same for gas that is even in the vessel, by another solver
    area, V, E, N = m.area("main"), inside(m), a.energies(), a.density / 20
    v0 = mean_speed("H2O")

    def warmth(s):
        return 293.15 if heat is None else np.interp(s, *zip(*heat))

    def change(s, y):
        x = y[0] * mean_speed("H2O", warmth(s)) / 4 / V
        r = a.sticking * x * (N - y[1:]) / a.density \
            - 1e13 * np.exp(-E / 8.314462618 / warmth(s)) * y[1:]
        return np.r_[-area * r.sum() - 0.02 * x * 4 / v0, r]

    y, now, want = np.r_[0, np.full(20, N)], 0.0, []
    for s in sorted({*t, *([] if heat is None else (q[0] for q in heat))}):
        y, now = solve_ivp(change, (now, s), y, "BDF", rtol=1e-7, atol=1e6).y[:, -1], s
        if s in t:
            want.append(y[0] / V * 1.380649e-23 * warmth(s))
    np.testing.assert_allclose(p, want, rtol=0.02)
    if heat is None:            # 1/t with density R T / width of the energies
        q = p[3] * 0.02 / area / (1.380649e-23 * 293.15)
        assert q == pytest.approx(a.density * 8.314462618 * 293.15 / 60e3 / 9e3, rel=0.03)
    assert np.all(np.diff(h.on_wall("H2O", "main")) < 0)
    # what leaves the wall goes to the pump
    k = {q[1]: q[3] for q in h.state(4e4).balance()}
    assert k["source"] == pytest.approx(k["pump"], rel=0.01)


def test_water_between_a_cold_and_a_warm_wall():
    ch = Chamber(24).pipe("main", 0.3, 0.3, ends=("pump", "plate"))
    m = Model(ch, 0.06, n_rays=256).pump("p", "pump", speed={"H2O": 0.02})
    a = {"H2O": Adsorption(bins=30)}
    m.adsorption("main", a, 0.3).adsorption("plate", a, 0.0)
    before = pump_down(m, [1e3])
    assert before.on_wall("H2O", "plate")[0] > 0
    # closed: nothing is lost, and in the end the wall is in equilibrium with the gas
    h = pump_down(m, [2e3, 1e9, 1e12], start=before, off="p", temperature={"plate": 350.0})
    A, e = m.exchange.area, m.exchange
    total = [b @ A + (J * e.flight).sum() / mean_speed("H2O")
             for b, J in zip(h.bound["H2O"], h.leaving["H2O"])]
    start = before.bound["H2O"][0] @ A
    np.testing.assert_allclose(total, start, rtol=2e-3)
    x = h.leaving["H2O"][-1].mean()
    for tag, warmth in (("main", 293.15), ("plate", 350.0)):
        q = a["H2O"]
        hit = q.sticking * x / q.density
        want = q.density * np.mean(hit / (hit + q.freed(warmth)))
        assert h.on_wall("H2O", tag)[-1] == pytest.approx(want, rel=0.01)
    # molecules gather on the colder wall
    assert h.on_wall("H2O", "plate")[-1] < h.on_wall("H2O", "main")[-1]
    with pytest.raises(ValueError, match="from 1000 s or later"):
        pump_down(m, [1], start=before)
    with pytest.raises(ValueError, match="already"):
        m.adsorption("plate", a)
    with pytest.raises(ValueError, match="sticking"):
        Adsorption(sticking=2)


def test_going_on_is_the_same_as_one_run():
    m = vessel()
    m.adsorption("main", {"H2O": Adsorption(bins=20)})
    m.outgassing({"main": {"N2": 1e-6}}, law=PowerLaw(1.0))
    once = pump_down(m, [100, 1e4, 1e5]).mean()
    then = pump_down(m, [1e4, 1e5], start=pump_down(m, [100])).mean()
    for g in ("H2O", "N2"):
        np.testing.assert_allclose(then[g], once[g][1:], rtol=2e-3)


def test_a_bakeout_in_the_input_file(tmp_path, capsys):
    f = tmp_path / "c.toml"
    text = """
        [model]
        size = 0.04
        rays = 128
        [[part]]
        name = "main"
        shape = 0.1
        length = 0.2
        ends = ["pump", "far"]
        [[pump]]
        tag = "pump"
        speed = {H2 = 0.01, H2O = 0.01}
        [[adsorption]]
        tag = "main"
        """
    down = "[pump_down]\nuntil = 1e5\nfrom = 100\nper_decade = 3\n"
    heat = "bake = {temperature = 400, start = 2e4, duration = 2e4, tags = ['main']}\n"
    gas = """[[gas]]
        tag = "main"
        rate = {H2 = 1e-9}
        decay = {thickness = 0.001, diffusivity = 1.4e-16, energy = 48, age = 1e7}
        """
    p = {}
    for name, end in (("cold", down), ("warm", down + heat + gas)):
        f.write_text(text + end)
        assert main([str(f), "-o", str(tmp_path / name)]) == 0
        q = np.genfromtxt(tmp_path / name / "history.csv", delimiter=",", names=True)
        p[name] = q["p_H2O_Pa"][-1]
    assert p["warm"] < 0.01 * p["cold"]
    k = np.argmin(abs(q["time_s"] - 3e4))
    assert q["p_H2_Pa"][k] > 50 * q["p_H2_Pa"][0] and q["p_H2_Pa"][-1] < q["p_H2_Pa"][0]
    for bad in ("", down + "bake = {temperature = 400}\n", down + heat.replace("400", "-1"),
                down + heat.replace("main", "none")):
        f.write_text(text + bad)
        assert main([str(f), "-o", str(tmp_path / "bad")]) == 1, bad
    capsys.readouterr()


def test_example_of_a_bakeout(tmp_path):
    text = example("bakeout", tmp_path, 128)
    rows = {q[0]: float(q[1]) for q in re.findall(r"^(\S.*?)  +\S+ +(\S+) +\S+ +\S+ +\S+%$", text, re.M)}
    assert rows["150 °C, 24 h"] < rows["80 °C, 24 h"] < 0.2 * rows["no bakeout"]
    water = [float(q) for q in re.findall(r"water (\d\S+) Pa, h", text)]
    assert len(water) >= 5 and water[1] > water[2] > water[3]
