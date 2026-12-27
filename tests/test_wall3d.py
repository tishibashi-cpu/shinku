"""synrad3d wall files: shapes, tubes, interpolation, sub-chambers (union)."""

import math

import numpy as np
import pytest

from ring import ring_table
from shinku.kosen.builder import WallBuilder, circle, cut
from shinku.kosen.wall import reference_frame
from shinku.kosen.wall3d import Shape, Wall3D
from test_sources import _table

WALL = """
! invented chamber: racetrack -> step to an offset circle -> rectangle,
! with a round lobe (sub-chamber) sticking out on the +x side
&place section = 0.0, "a", "race" /
&place section = 2.0, "b", "race" /
&place section = 2.0, "c", "circ" /
&place section = 4.0, "d", "circ" /
&place section = 5.0, "e", "rect" /
&place section = 10.0, "f", "rect" /
&place section = 1.0, "lobe in", "lobe:blob@START" /
&place section = 1.5, "lobe out", "lobe:blob@END" /

&shape_def name = "race"
  v(1) = 0.03, 0
  v(2) = 0.01, 0.02, 0.02
  v(3) = 0, 0.02 /
&shape_def name = "circ"  r0 = 0.001, 0
  v(1) = 0, 0, 0.025 /
&shape_def name = "rect"  v(1) = 0.02, 0.015 /
&shape_def name = "blob"  r0 = 0.03, 0
  v(1) = 0, 0, 0.01 /
"""


def straight_table(length=10.0):
    t = _table([("DRIFT", {"L": length})])
    t.geometry[:, 0] = t.s        # reference orbit along +X
    return t


def ray_from_axis(t, s, theta, origin=(0.0, 0.0)):
    r0, ex, ey, _ = reference_frame(t, s)
    o = r0 + origin[0] * ex + origin[1] * ey
    return o, np.cos(theta)[:, None] * ex + np.sin(theta)[:, None] * ey


def test_shapes():
    w = Wall3D.parse(WALL)
    race = w.shapes["race"]
    assert race.radius(np.array([0.0]))[0] == pytest.approx(0.03, abs=1e-12)
    assert race.radius(np.array([math.pi / 2]))[0] == pytest.approx(0.02, abs=1e-12)
    # 45 degrees: on the arc of radius 0.02 about (0.01, 0)
    c = s = math.sqrt(0.5)
    r = 0.01 * c + math.sqrt((0.01 * c) ** 2 - 0.01**2 + 0.02**2)
    th = np.array([math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4])
    assert np.allclose(race.radius(th), r, atol=4e-6)       # arc sampled every 2 degrees
    rect = w.shapes["rect"]
    assert rect.radius(np.array([0.0, math.atan2(0.015, 0.02), math.pi]))[1] == \
        pytest.approx(0.025, abs=1e-12)
    assert np.allclose(w.shapes["circ"].radius(np.linspace(0, 6, 7)), 0.025, atol=4e-6)
    # single vertex with two radii: an ellipse
    ell = Shape("e", np.array([[0, 0, 0.03, 0.01, 0]]))
    th = np.linspace(0, 2 * math.pi, 13)
    exact = 1 / np.sqrt(np.cos(th) ** 2 / 0.03**2 + np.sin(th) ** 2 / 0.01**2)
    assert np.allclose(ell.radius(th), exact, rtol=2e-4)
    # negative radius: concave arc about the far centre (0.03, 0.01)
    notch = Shape("n", np.array([[0.03, 0, 0, 0, 0], [0.02, 0.01, -0.01, 0, 0],
                                 [0.0, 0.02, 0, 0, 0]]))
    q = np.array([0.03 - 0.01 * c, 0.01 - 0.01 * s])
    assert notch.radius(np.array([math.atan2(q[1], q[0])]))[0] == \
        pytest.approx(np.hypot(*q), abs=4e-6)


def test_tubes_and_interpolation():
    w = Wall3D.parse(WALL)
    tubes = w.tubes()
    assert [(n, len(x)) for n, x in tubes] == [("", 6), ("lobe", 2)]
    t = straight_table()
    sc = w.to_scene(t, tol_shape=1e-5)
    th = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    # between equal sections: the shape itself
    o, d = ray_from_axis(t, 0.5, th)
    h = sc.trace(np.tile(o, (len(th), 1)), d)
    assert np.allclose(h.t, w.shapes["race"].radius(th), atol=1e-9)
    # between different shapes: linear in s at fixed angle about the
    # interpolated origin (circle about x = 0.001 to rectangle about 0)
    o, d = ray_from_axis(t, 4.5, th, origin=(0.0005, 0.0))
    h = sc.trace(np.tile(o, (len(th), 1)), d)
    expect = 0.5 * w.shapes["circ"].radius(th) + 0.5 * w.shapes["rect"].radius(th)
    # two triangles per twisted quad of the ruled surface: error ~ (angle step)^2
    assert np.allclose(h.t, expect, atol=1e-5)
    fine = w.to_scene(t, n_theta=1440, tol_shape=1e-6).trace(np.tile(o, (len(th), 1)), d)
    assert np.abs(fine.t - expect).max() < np.abs(h.t - expect).max() / 8
    sxy = sc.interpolate("sxy", h.object, h.prim, h.u, h.v)
    assert np.allclose(sxy[:, 0], 4.5, atol=1e-9)
    # the step at s = 2: a ray going -s between the two outlines hits its face
    r0, ex, ey, es = reference_frame(t, 2.5)
    h = sc.trace((r0 + 0.0225 * ey)[None], (-es)[None])
    assert h.t[0] == pytest.approx(0.5, abs=1e-12)
    assert abs(h.normal[0] @ es) == pytest.approx(1.0)


def test_sub_chambers_form_a_union():
    w = Wall3D.parse(WALL)
    t = straight_table()
    sc = w.to_scene(t)
    assert len(sc.unions) == 1
    th = np.array([0.0, math.pi / 2])
    o, d = ray_from_axis(t, 1.25, th)
    h = sc.trace(np.tile(o, (2, 1)), d)
    # +x: through the racetrack's wall (inside the lobe) to the lobe at 0.04;
    # +y: the racetrack itself
    assert h.t[0] == pytest.approx(0.04, abs=1e-5)
    assert h.object[0] == 1
    assert h.t[1] == pytest.approx(0.02, abs=1e-9)
    # from inside the lobe, going -x: the lobe's own wall is skipped where it
    # lies inside the racetrack, the hit is the racetrack at -0.03
    o2, d2 = ray_from_axis(t, 1.25, np.array([math.pi]), origin=(0.035, 0.0))
    h2 = sc.trace(o2[None], d2)
    assert h2.t[0] == pytest.approx(0.065, abs=1e-9)
    assert h2.object[0] == 0


def test_bend_is_followed():
    t = _table([("DRIFT", {"L": 1.0}), ("BEND", {"L": 2.0, "ANGLE": 0.05}),
                ("DRIFT", {"L": 1.0})])
    t.geometry[1, 0] = 1.0          # (the table's geometry is right up to s = 3)
    w = Wall3D.parse("""&place section = 0.5, "", "r" /
                        &place section = 2.999, "", "r" /
                        &shape_def name = "r" v(1) = 0.03, 0.02 /""")
    sc = w.to_scene(t, tol=1e-5)
    assert len(sc.vertex_data["sxy"][0]) > 30 * 4     # rings added inside the bend
    for s in np.linspace(1.0, 2.95, 40):
        o, d = ray_from_axis(t, s, np.array([0.0, math.pi]))
        h = sc.trace(np.tile(o, (2, 1)), d)
        assert np.allclose(h.t, 0.03, atol=1.5e-5)


def test_step_where_the_reference_frame_jumps():
    t = _table([("DRIFT", {"L": 2.0}), ("MARK", {}), ("DRIFT", {"L": 2.0})])
    t.geometry[:, 0] = t.s
    t.geometry[1, 1] = 5.0                    # a marker with another frame: ignored
    t.geometry[2:, 1] = -0.003                # the frame moves by 3 mm at s = 2
    w = Wall3D.parse("""&place section = 0.5, "", "r" /
                        &place section = 3.5, "", "r" /
                        &shape_def name = "r" v(1) = 0.03, 0.02 /""")
    sc = w.to_scene(t)
    for s in (0.6, 1.0, 1.9, 1.999, 2.001, 2.1, 3.0):
        o, d = ray_from_axis(t, s, np.array([0.0, math.pi]))
        h = sc.trace(np.tile(o, (2, 1)), d)
        assert np.allclose(h.t, 0.03, atol=1e-9)      # no ramp on either side
        assert np.allclose(sc.interpolate("sxy", h.object, h.prim, h.u, h.v)[:, 0], s)
    # the face of the step closes the wall
    for y in (0.0285, -0.0285, 0.0315, -0.0315):
        h = sc.trace(np.array([[1.0 if y > 0 else 3.0, y - 0.0015, 0.0]]),
                     np.array([[1.0 if y > 0 else -1.0, 0.0, 0.0]]))
        assert h.object[0] >= 0


def test_unsupported_and_bad_input():
    with pytest.raises(NotImplementedError):
        Wall3D.parse('&multi_place name = "z" section(1) = 0, "a", "b" /')
    with pytest.raises(ValueError):
        Wall3D.parse('&place section = 0, "", "nope" /')
    with pytest.raises(ValueError):
        Wall3D.parse("""&place section = 0, "", "x:r@START" /
                        &shape_def name = "r" v(1) = 0.03, 0.02 /""").tubes()


def test_what_is_not_supported_is_reported():
    with pytest.warns(UserWarning, match="surface given for 1 sections"):
        Wall3D.parse(WALL.replace('"a", "race" /', '"a", "race" surface = "rough" /'))
    with pytest.raises(NotImplementedError, match="subchamber_branch"):
        Wall3D.parse(WALL + '&subchamber_branch subchamber_name = "lobe" branch_name = 1 /')
    # a sub-chamber from the end of a ring to its start
    ring = WALL.replace("blob@START", "blob@X").replace("blob@END", "blob@START")
    with pytest.raises(ValueError, match="across the end of a ring"):
        Wall3D.parse(ring.replace("blob@X", "blob@END")).tubes()


def test_range_across_the_start_of_a_ring():
    t = ring_table()
    C = t.s[-1]
    assert np.allclose(t.geometry[-1, :3], t.geometry[0, :3], atol=1e-12)
    b = WallBuilder("-y").pipe(0, C, circle(0.03))
    b.modify(C - 0.4, C - 0.3, lambda q: cut(q, y_max=0.02))
    w = b.build()
    both = w.to_scene(t, s_range=(-0.9, 0.9))
    parts = w.to_scene(t, s_range=(C - 0.9, C))
    w.to_scene(t, scene=parts, s_range=(0, 0.9))
    rng = np.random.default_rng(3)
    d = rng.normal(size=(20000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    o = np.broadcast_to(t.geometry[0, :3], d.shape)
    a, c = both.trace(o, d), parts.trace(o, d)
    hit = np.isfinite(a.t) & np.isfinite(c.t)
    assert np.mean(hit) > 0.99 and np.allclose(a.t[hit], c.t[hit], atol=2e-5)
    sa = both.interpolate("sxy", a.object, a.prim, a.u, a.v)[hit, 0]
    sc = parts.interpolate("sxy", c.object, c.prim, c.u, c.v)[hit, 0]
    assert sa.min() < -0.35 and np.allclose(np.mod(sa, C), np.mod(sc, C), atol=1e-4)
    with pytest.warns(UserWarning, match="beyond the wall"):
        w.to_scene(t, s_range=(C - 1, C + 1))
    with pytest.raises(ValueError, match="empty"):
        w.to_scene(t, s_range=(1, 1))
    t.geometry[-1, 0] += 1
    with pytest.raises(ValueError, match="not a ring"):
        w.to_scene(t, s_range=(-0.9, 0.9))


def test_range_of_a_long_pipe():
    """Two sections far apart: only the part in the range is built, with the same triangles."""
    t = ring_table()
    w = WallBuilder("-y").pipe(0, float(t.s[-1]), circle(0.03)).build()

    def triangles(scene, lo, hi):
        v, f, _ = scene.parts[0]
        s = scene.vertex_data["sxy"][0][f][:, :, 0]
        keep = (s.max(1) > lo) & (s.min(1) < hi)
        return len(f), v[f[keep]]
    n, a = triangles(w.to_scene(t, n_theta=24), 5.2, 6.1)
    m, b = triangles(w.to_scene(t, n_theta=24, s_range=(5.2, 6.1)), 5.2, 6.1)
    assert m < 0.1 * n and len(a) == len(b)
    np.testing.assert_array_equal(a, b)
    s = w.to_scene(t, n_theta=24, s_range=(5.2, 6.1)).vertex_data["sxy"][0][:, 0]
    assert s.min() <= 5.2 and s.max() >= 6.1
