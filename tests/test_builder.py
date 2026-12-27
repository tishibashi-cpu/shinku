"""Walls built from cross-sections: shapes, edits, checks, writing."""

import math

import numpy as np
import pytest

from shinku.kosen.builder import (
    WallBuilder,
    WallError,
    check_shape,
    circle,
    cut,
    ellipse,
    interpolated,
    polygon,
    racetrack,
    rectangle,
    shifted,
)
from shinku.kosen.wall3d import Shape, Wall3D
from test_wall3d import WALL, ray_from_axis, straight_table

TH = np.linspace(0, 2 * math.pi, 721)


def main_radius(wall, s, theta, origin=(0.0, 0.0)):
    secs = dict(wall.tubes())[""]
    x, y = origin[0] + np.cos(theta), origin[1] + np.sin(theta)
    return wall.radius_at(secs, np.full(len(theta), float(s)), x, y)[1]


def test_shape_sizes():
    for shp, x, y in [(circle(0.03), 0.03, 0.03), (ellipse(0.05, 0.02), 0.05, 0.02),
                      (rectangle(0.05, 0.02), 0.05, 0.02), (racetrack(0.05, 0.02), 0.05, 0.02),
                      (racetrack(0.02, 0.05), 0.02, 0.05), (racetrack(0.03, 0.03), 0.03, 0.03),
                      (rectangle(0.05, 0.02, corner=0.005), 0.05, 0.02)]:
        assert check_shape(shp) == []
        assert shp.radius(np.array([0.0, math.pi]))[0] == pytest.approx(x, abs=1e-12)
        assert shp.radius(np.array([math.pi / 2]))[0] == pytest.approx(y, abs=1e-12)
    # rounded corner: distance along the diagonal of the corner circle
    c, a = 0.005, math.pi / 4
    pt = np.array([0.045 + c * math.cos(a), 0.015 + c * math.sin(a)])
    r = rectangle(0.05, 0.02, corner=c).radius(np.array([math.atan2(pt[1], pt[0])]))[0]
    assert r == pytest.approx(np.hypot(*pt), abs=2e-6)
    with pytest.raises(ValueError):
        rectangle(0.05, 0.02, corner=0.021)
    with pytest.raises(ValueError):
        circle(-1)


def test_polygon_direction_and_center():
    pts = [(0.01, -0.02), (0.05, -0.02), (0.05, 0.02), (0.01, 0.02)]
    a, b = polygon(pts, center=(0.03, 0)), polygon(pts[::-1], center=(0.03, 0))
    assert check_shape(a) == check_shape(b) == []
    assert np.allclose(a.radius(TH), b.radius(TH))
    assert a.radius(np.array([0.0]))[0] == pytest.approx(0.02)


def test_cut_and_shift():
    q = cut(circle(0.04), x_max=0.03, y_min=-0.02)
    assert check_shape(q) == []
    with np.errstate(divide="ignore"):
        lim = np.minimum(np.where(np.cos(TH) > 1e-9, 0.03 / np.cos(TH), 1),
                         np.where(np.sin(TH) < -1e-9, -0.02 / np.sin(TH), 1))
    assert np.allclose(q.radius(TH), np.minimum(0.04, lim), atol=3e-5)
    # limits are relative to the reference orbit, not to the shape's origin
    m = cut(shifted(circle(0.04), 0.01), x_max=0.03)
    assert m.r0[0] + m.radius(np.array([0.0]))[0] == pytest.approx(0.03, abs=1e-12)
    with pytest.raises(ValueError):
        cut(circle(0.04), x_max=-0.01)
    absolute = Shape("a", np.array([[0.02, -0.01, 0, 0, 0], [0.04, -0.01, 0, 0, 0],
                                    [0.03, 0.02, 0, 0, 0]]), np.array([0.03, 0.0]), True)
    assert np.allclose(shifted(absolute, 0.1, 0.2).radius(TH), absolute.radius(TH))


def test_interpolated_shape():
    a, b = circle(0.02), rectangle(0.04, 0.03, center=(0.004, 0.0))
    q = interpolated(a, b, 0.25)
    assert np.allclose(q.r0, (0.001, 0))
    assert len(q.verts) <= 99
    assert np.allclose(q.radius(TH), 0.75 * a.radius(TH) + 0.25 * b.radius(TH), atol=2e-5)
    # the same shape at two places only moves, and stays exact
    c = shifted(a, 0.01)
    assert np.array_equal(interpolated(a, c, 0.3).verts, a.verts)
    assert interpolated(a, c, 0.3).r0[0] == pytest.approx(0.003)


def test_pipe_taper_step():
    a, b = circle(0.04), rectangle(0.03, 0.02)
    w = WallBuilder().pipe(0, 2, a).taper(3, 4, a, b).pipe(4, 10, b)
    w.add(10, circle(0.02)).add(12, circle(0.02))
    assert w.check(length=12) == []
    wall = w.build()
    assert set(wall.shapes) == {a.name, b.name, "circle_20"}
    assert np.allclose(main_radius(wall, 1, TH), a.radius(TH))
    assert np.allclose(main_radius(wall, 3.5, TH), (a.radius(TH) + b.radius(TH)) / 2)
    assert np.allclose(main_radius(wall, 9.999, TH), b.radius(TH))
    assert w.at(10, "before") is b and w.at(10).name == "circle_20"


def test_insert_keeps_the_rest():
    a, b = circle(0.04), rectangle(0.03, 0.02)
    old = WallBuilder().taper(0, 10, a, b).build()
    w = WallBuilder.from_wall(old).insert(4, 6, [(0.0, circle(0.01)), (2.0, circle(0.01))])
    new = w.build()
    assert w.check(length=10) == []
    for s in (0.5, 3.9, 6.1, 9.0):
        assert np.allclose(main_radius(new, s, TH), main_radius(old, s, TH), atol=3e-5)
    assert np.allclose(main_radius(new, 5, TH), 0.01, atol=3e-6)
    with pytest.raises(ValueError):
        w.insert(1, 2, [(1.5, a)])


def test_mask_with_ramps():
    w = WallBuilder().pipe(0, 10, circle(0.04))
    w.modify(5, 5.1, lambda q: cut(q, x_max=0.03), ramp=(0.2, 0.0))
    wall = w.build()
    assert w.check(length=10) == []
    x0 = np.array([0.0])
    got = [main_radius(wall, s, x0)[0] for s in (4.79, 4.9, 5.05, 5.11)]
    assert np.allclose(got, [0.04, 0.035, 0.03, 0.04], atol=1e-6)
    # the other side does not change
    assert main_radius(wall, 5.05, np.array([math.pi]))[0] == pytest.approx(0.04, abs=1e-6)


def test_shift():
    w = WallBuilder().pipe(0, 10, circle(0.04))
    w.shift(2, 3, dx=(0, 0.01)).shift(3, 5, dx=0.01).shift(5, 6, dx=(0.01, 0))
    assert w.check(length=10) == []
    assert np.allclose([w.at(s).r0[0] for s in (1, 2.5, 3, 4, 5.25, 7)],
                       [0, 0.005, 0.01, 0.01, 0.0075, 0])
    # no steps and no extra sections are left at the joints
    assert len(w.build().sections) == 6


def antechamber(end=0.03):
    w = WallBuilder().pipe(0, 10, circle(0.04))
    slot, tip = rectangle(0.04, 0.005, center=(0.06, 0)), rectangle(0.005, 0.005, center=(end, 0))
    return w.side_chamber("ante", [(3, tip), (4, slot), (6, slot), (7, tip)])


def test_side_chamber():
    w = antechamber()
    assert w.check(length=10) == []
    sc = w.build().to_scene(straight_table())
    t = straight_table()
    o, d = ray_from_axis(t, 5.0, np.array([0.0, math.pi / 2]))
    assert np.allclose(sc.trace(np.tile(o, (2, 1)), d).t, [0.1, 0.04], atol=1e-6)
    open_end = antechamber(end=0.042).check()
    assert [p.level for p in open_end] == ["warning", "warning"] and "open end" in str(open_end[0])
    # a flat chamber through the whole pipe has no corner inside it
    across = rectangle(0.08, 0.005)
    w.side_chamber("flat", [(8, across), (9, across)])
    assert [p.level for p in w.check()] == ["warning", "warning"]
    far = rectangle(0.01, 0.01, center=(0.2, 0))
    w.side_chamber("far", [(1, far), (2, far)])
    assert any("does not touch" in p.message for p in w.check())
    with pytest.raises(ValueError, match="overlaps itself"):
        w.side_chamber("far", [(1.5, far), (2.5, far)])


def test_checks_find_bad_walls(tmp_path):
    def message(pts, **k):
        shp = Shape("x", np.array([list(p) + [0] * (5 - len(p)) for p in pts], dtype=float))
        return " ".join(p.message for p in check_shape(shp))

    assert "clockwise" in message([(1, -1), (-1, -1), (-1, 1), (1, 1)])
    assert "outside" in message([(1, 2), (-1, 3), (-1, 1), (1, 1), (2, -0.1), (1.5, 1.5)])
    assert "hidden" in message([(3, -1), (3, 2), (1, 0.5), (2, 1.8), (-1, 1), (-1, -1)])
    assert "too small" in message([(1, -1), (1, 1, 0.5), (-1, 1), (-1, -1)])
    with pytest.raises(WallError, match="reaches from 1 to 9"):
        WallBuilder().pipe(1, 9, circle(0.04)).write(tmp_path / "w", length=10)
    assert not (tmp_path / "w").exists()
    with pytest.raises(ValueError, match="not allowed"):
        WallBuilder().pipe(0, 1, circle(0.04, name="a:b")).build()


def test_same_name_different_shapes():
    w = WallBuilder().pipe(0, 1, circle(0.04, name="a")).pipe(1, 2, circle(0.03, name="a"))
    assert set(w.build().shapes) == {"a", "a.2"}


def test_write_and_read_back(tmp_path):
    w = antechamber().modify(8, 8.1, lambda q: cut(q, x_max=0.03), ramp=(0.1, 0.1))
    w.shift(1, 2, dx=0.001, dy=-0.002)
    for wall in (w.write(tmp_path / "a.wall3d", length=10, title="invented\ntwo lines"),
                 Wall3D.parse(WALL)):
        wall.write(tmp_path / "b.wall3d", title="x")
        back = Wall3D.read(tmp_path / "b.wall3d")
        assert back.sections == wall.sections                      # exact numbers
        for n in {x.shape for x in wall.sections}:
            assert np.array_equal(back.shapes[n].verts, wall.shapes[n].verts)
            assert np.array_equal(back.shapes[n].r0, wall.shapes[n].r0)
            assert back.shapes[n].absolute == wall.shapes[n].absolute
