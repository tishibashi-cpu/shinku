"""Chamber parts from STEP models (made here with OpenCASCADE)."""

import math

import numpy as np
import pytest

from shinku.kosen.builder import WallBuilder, circle, rectangle
from shinku.kosen.scene import Scene
from shinku.kosen.wall import reference_frame
from test_wall3d import straight_table

pytest.importorskip("OCP")
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon  # noqa: E402
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # noqa: E402
from OCP.BRepPrimAPI import (  # noqa: E402
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeTorus,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt  # noqa: E402
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer  # noqa: E402

from shinku.kosen import step  # noqa: E402
from shinku.kosen.step import read_step  # noqa: E402

TH = np.linspace(0, 2 * math.pi, 361)
ASIS = STEPControl_StepModelType.STEPControl_AsIs


def ax(z, x=0.0, y=0.0):
    return gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1))


def tube(z, r, length):
    return BRepPrimAPI_MakeCylinder(ax(z), float(r), float(length)).Shape()


def cone(z, r0, r1, length):
    return BRepPrimAPI_MakeCone(ax(z), float(r0), float(r1), float(length)).Shape()


def box(x0, y0, z0, x1, y1, z1):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def fuse(*q):
    out = q[0]
    for s in q[1:]:
        out = BRepAlgoAPI_Fuse(out, s).Shape()
    return out


@pytest.fixture
def save(tmp_path):
    def f(*shapes):
        w = STEPControl_Writer()
        for s in shapes:
            w.Transfer(s, ASIS)
        w.Write(str(tmp_path / "part.stp"))
        return tmp_path / "part.stp"
    return f


def radii(wall, s, theta=TH):
    secs = dict(wall.tubes())[""]
    return wall.radius_at(secs, np.full(len(theta), float(s)), np.cos(theta), np.sin(theta))[1]


def test_tube_taper_step(save):
    path = save(fuse(tube(0, 30, 100), cone(100, 30, 20, 50), tube(150, 20, 50), tube(200, 25, 40)))
    part = read_step(path, (0, 0, 0), (0, 0, 240))
    assert part.length == pytest.approx(0.24)
    p = part.profile()
    # nothing but the corners of the profile: 0, 100, 150, 200 (twice), 240 mm
    assert [[round(q.z, 6) for q in run] for run in p.runs] == [[0, 0.1, 0.15, 0.2], [0.2, 0.24]]
    assert p.warnings == []
    assert [q.main.radius(np.array([0.3]))[0] for q in p.sections] == \
        pytest.approx([0.03, 0.03, 0.02, 0.02, 0.025, 0.025], abs=5e-6)
    w = WallBuilder().pipe(0, 10, circle(0.03)).insert_profile(4, p)
    assert w.check(length=10) == []
    wall = w.build()
    assert np.allclose(radii(wall, 4.125), 0.025, atol=1e-5)
    assert np.allclose(radii(wall, 4.21), 0.025, atol=1e-5)


def test_curved_walls_are_followed(save):
    # bulge of a torus: radius 30 + sqrt(20^2 - z^2), in several solids that touch
    bulge = BRepAlgoAPI_Cut(tube(-20, 60, 40), BRepAlgoAPI_Cut(
        tube(-20, 60, 40), fuse(tube(-20, 30, 40),
                                BRepPrimAPI_MakeTorus(ax(0), 30.0, 20.0).Shape())).Shape()).Shape()
    path = save(tube(-60, 32, 40), bulge, tube(20, 32, 40))
    p = read_step(path, (0, 0, -60), (0, 0, 60)).profile(tol=5e-5)
    wall = WallBuilder().pipe(0, 1, circle(0.03)).insert_profile(0.5, p).build()
    z = np.linspace(-0.0195, 0.0195, 60)
    got = np.array([radii(wall, 0.56 + q, np.array([0.4]))[0] for q in z])
    exact = 0.03 + np.sqrt(0.02**2 - z**2)
    away = np.abs(z) < 0.0185                      # the wall is vertical at the ends
    assert np.abs(got - exact)[away].max() < 8e-5
    assert 10 < len(p.sections) < 200


def test_axis_direction_and_metal(save):
    # a metal block with an oblong channel, seen along -x of the model
    path = save(BRepAlgoAPI_Cut(box(0, -50, -50, 200, 50, 50),
                                box(-10, -10, -30, 210, 15, 40)).Shape())
    part = read_step(path, (200, 0, 0), (0, 0, 0), up=(0, 0, 1), kind="metal")
    p = part.profile()
    assert len(p.sections) == 2
    # up is z of the model, so y = -z; s = -x: x = y cross s = +y of the model, to the
    # right for someone who looks along -x with z up
    b = p.sections[0].main.outline() + p.sections[0].main.r0
    assert (*b.min(axis=0), *b.max(axis=0)) == pytest.approx((-0.01, -0.04, 0.015, 0.03))
    b = read_step(path, (200, 0, 0), (0, 0, 0), (0, 0, 1), "metal", "+y").profile()
    q = b.sections[0].main.outline() + b.sections[0].main.r0
    assert (*q.min(axis=0), *q.max(axis=0)) == pytest.approx((-0.015, -0.03, 0.01, 0.04))
    w = WallBuilder().pipe(0, 1, circle(0.05)).insert_profile(0.3, p)
    assert w.up == w.build().up == "-y"
    with pytest.raises(ValueError, match="lattice_up"):
        w.insert_profile(0.6, b)
    with pytest.raises(ValueError, match="no closed vacuum outline"):
        read_step(path, (200, 0, 0), (0, 0, 0), up=(0, 0, 1)).profile()
    with pytest.raises(ValueError, match="up is along"):
        read_step(path, (200, 0, 0), (0, 0, 0), up=(1, 0, 0))


def collimator():
    """Two wide chambers joined by a gap between tapered jaws."""
    wide = fuse(box(-30, -20, 0, -8, 20, 100), box(8, -20, 0, 30, 20, 100))
    return fuse(tube(-50, 25, 50), wide, box(-9, -3, 0, 9, 3, 100), tube(100, 25, 50))


def test_side_chambers(save):
    part = read_step(save(collimator()), (0, 0, -50), (0, 0, 150))
    p = part.profile()
    assert [len(run[0].sides) for run in p.runs] == [0, 2, 0]
    assert len(p.sections) == 6
    w = WallBuilder().pipe(0, 10, rectangle(0.03, 0.025)).insert_profile(5, p, "col")
    assert [x.level for x in w.check(length=10)] in ([], ["warning"] * 4)
    t = straight_table()
    a, b = w.build().to_scene(t), Scene()
    part.add_to_scene(b, t, 5.0)
    # the same hits on the sections and on the CAD surfaces
    rng = np.random.default_rng(3)
    r0, ex, ey, es = reference_frame(t, 5.01)
    d = rng.normal(size=(4000, 3)) * [0.12, 0.12, 1]
    d /= np.linalg.norm(d, axis=1)[:, None]
    d = d @ np.array([ex, ey, es])
    o = np.tile(r0, (len(d), 1))
    ha, hb = a.trace(o, d), b.trace(o, d)
    on = np.isfinite(hb.t)
    assert on.mean() > 0.4            # the others leave through the open ends
    q = b.interpolate("sxy", hb.object[on], hb.prim[on], hb.u[on], hb.v[on])
    clear = (np.abs(q[:, 0] - 5.05) > 3e-4) & (np.abs(q[:, 0] - 5.15) > 3e-4)
    assert np.quantile(np.abs(ha.t[on] - hb.t[on])[clear], 0.99) < 1e-3
    assert np.allclose(np.hypot(*q[(q[:, 0] < 5.05 - 1e-6)][:, 1:].T), 0.025, atol=3e-5)


def test_tapered_jaws(save):
    """Side chambers whose shape changes on the way: every cross-section of
    the wall is that of the model."""
    def block(sign, z0, h0, z1, h1):
        w = BRepOffsetAPI_ThruSections(True, True)
        for z, h in ((z0, h0), (z1, h1)):
            p = BRepBuilderAPI_MakePolygon()
            for x, y in ((-15, h), (15, h), (15, 60), (-15, 60)):
                p.Add(gp_Pnt(x, sign * y, z))
            p.Close()
            w.AddWire(p.Wire())
        w.Build()
        return w.Shape()

    vac = tube(0, 40, 60)
    for sign in (1, -1):
        vac = BRepAlgoAPI_Cut(vac, block(sign, 0, 20, 60, 5)).Shape()
    part = read_step(save(vac), (0, 0, 0), (0, 0, 60))
    p = part.profile(tol=1e-4)
    assert p.warnings == [] and {len(run[0].sides) for run in p.runs} == {2}
    assert len(p.sections) < 30
    wall = WallBuilder().pipe(0, 1, circle(0.04)).insert_profile(0.5, p).build()
    tubes = [secs for _, secs in wall.tubes()]
    q = np.random.default_rng(1).uniform(-0.04, 0.04, (3000, 2))
    for z in (0.0071, 0.0333, 0.0525):
        inside = np.zeros(len(q), dtype=bool)
        for secs in tubes:
            lo, hi = secs[0].s, secs[-1].s
            if lo <= 0.5 + z <= hi:
                r, r_wall = wall.radius_at(secs, np.full(len(q), 0.5 + z), *q.T)
                inside |= r < r_wall
        h = 0.02 - 0.015 * z / 0.06
        exact = (np.hypot(*q.T) < 0.04) & ((np.abs(q[:, 1]) < h) | (np.abs(q[:, 0]) > 0.015))
        edge = (np.abs(np.hypot(*q.T) - 0.04) < 2e-4) | (np.abs(np.abs(q[:, 1]) - h) < 2e-4) | (
            np.abs(np.abs(q[:, 0]) - 0.015) < 2e-4)
        assert np.array_equal(inside[~edge], exact[~edge])


def test_mesh_tags_and_ends(save):
    part = read_step(save(fuse(tube(0, 30, 100), tube(100, 20, 100))), (0, 0, 0), (0, 0, 200))
    v, f, names = part.mesh(
        tags=lambda mid, normal, area: "step" if abs(normal[2]) > 0.99 else "tube")
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    names = np.array(names)
    assert area[names == "step"].sum() == pytest.approx(math.pi * (0.03**2 - 0.02**2), rel=3e-3)
    assert area[names == "tube"].sum() == pytest.approx(2 * math.pi * 0.1 * 0.05, rel=2e-3)
    closed = part.mesh(ends=False)
    assert len(closed[1]) > len(f)
    v2, f2, _ = part.mesh(tags=lambda m, n, a: None if abs(n[2]) > 0.99 else "x")
    assert len(f2) == np.count_nonzero(names == "tube")


def test_bad_files(save, tmp_path):
    (tmp_path / "x.stp").write_text("nothing")
    with pytest.raises(ValueError, match="not a readable"):
        read_step(tmp_path / "x.stp", (0, 0, 0), (0, 0, 1))
    # a rod in the vacuum
    path = save(BRepAlgoAPI_Cut(tube(0, 30, 100), BRepPrimAPI_MakeCylinder(
        ax(-1, 15), 3.0, 102.0).Shape()).Shape())
    part = read_step(path, (0, 0, 0), (0, 0, 100), lattice_up="+y")
    with pytest.raises(ValueError, match="stands free"):
        part.outline(0.05)
    p = part.profile()
    assert len(p.sections) == 2 and "stands free" in p.warnings[0]
    assert p.sections[0].main.radius(np.array([0.0, 1.0])) == pytest.approx([0.012, 0.03], abs=1e-5)


def test_hidden_pockets(save):
    """Hooked slots cannot be made of shapes: what the axis sees is kept."""
    hook = fuse(box(-2, 0, 0, 2, 30, 40), box(-2, 26, 0, 8, 30, 40), box(6, 20, 0, 8, 30, 40))
    hook2 = fuse(box(-30, -2, 0, 0, 2, 40), box(-30, -2, 0, -26, 8, 40),
                 box(-30, 6, 0, -20, 8, 40))
    p = read_step(save(fuse(tube(0, 15, 40), hook, hook2)), (0, 0, 0), (0, 0, 40),
                  lattice_up="+y").profile()
    assert len(p.sections) == 2 and p.sections[0].sides == []
    assert "cannot be seen" in p.warnings[0]
    r = p.sections[0].main.radius(np.array([math.pi / 2, math.pi, 1.0]))
    assert r == pytest.approx([0.03, 0.03, 0.015], abs=2e-5)


def test_oblique_cut_of_a_round_pipe(save):
    """A pipe at an angle to the axis: an ellipse, from a few exact arcs."""
    part = read_step(save(tube(0, 25, 300)), (0, 0, 50), (3, 0, 250))
    p = part.profile()
    assert len(p.sections) <= 3 and p.warnings == []
    assert len(p.sections[0].main.verts) <= 12


def test_damaged_solid():
    """Segments with small gaps, short pieces and a fold still give outlines."""
    t = np.linspace(0, 2 * math.pi, 101)
    q = 10 * np.stack([np.cos(t), np.sin(t)], axis=1)
    segs = [[a, b] for a, b in zip(q, q[1:])]
    segs[7] = [segs[7][0], segs[7][1] * 0.999]                       # 10 um away
    segs += [[np.array([3.0, 0]), np.array([3.001, 0])]]             # a loose bit
    out = step._join(segs[::-1], 1e-3, 0.05)
    assert len(out) == 1 and out[0].area == pytest.approx(math.pi * 1e-4, rel=1e-3)
