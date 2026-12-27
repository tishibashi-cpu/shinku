"""Cross-sections from DXF drawings (written here with ezdxf)."""

import math

import numpy as np
import pytest

from shinku.kosen.builder import WallBuilder, check_shape, racetrack, rectangle
from shinku.kosen.wall import reference_frame
from test_wall3d import straight_table

ezdxf = pytest.importorskip("ezdxf")
from shinku.kosen.dxf import Outline, read_outline, read_outlines, read_shape  # noqa: E402

TH = np.linspace(0, 2 * math.pi, 721)


@pytest.fixture
def drawing(tmp_path):
    def make(draw, units=4, version="R2010"):
        doc = ezdxf.new(version)
        doc.header["$INSUNITS"] = units
        draw(doc.modelspace(), doc)
        doc.saveas(tmp_path / "part.dxf")
        return tmp_path / "part.dxf"
    return make


def race_lines(m, x, y, layer="0", shuffle=True, gap=0.0, at=(0, 0)):
    """Racetrack of loose lines and arcs, not in order, one line reversed."""
    a, (u, v) = x - y, at
    att = {"layer": layer}
    m.add_line((u - a, v + y), (u + a, v + y + gap), att)
    m.add_arc((u - a, v), y, 90, 270, dxfattribs=att)
    m.add_line((u - a, v - y), (u + a, v - y), att)
    m.add_arc((u + a, v), y, -90, 90, dxfattribs=att)


def gap_points(m, bulge=0.0):
    """Collimator: two chambers joined by a flat gap between two blades."""
    pts = [(5, 2), (5, 20), (30, 20), (30, -20), (5, -20), (5, -2),
           (-5, -2), (-5, -20), (-30, -20), (-30, 20), (-5, 20), (-5, 2)]
    m.add_lwpolyline([(x, y, bulge if i == 2 else 0) for i, (x, y) in enumerate(pts)],
                     format="xyb", close=True)


def inside(shapes, p):
    out = np.zeros(len(p), dtype=bool)
    for s in shapes:
        d = p - s.r0
        out |= np.hypot(*d.T) < s.radius(np.arctan2(d[:, 1], d[:, 0]))
    return out


def test_loose_lines_and_arcs(drawing):
    shp = read_shape(drawing(lambda m, d: race_lines(m, 45, 25)))
    assert shp.name == "part" and check_shape(shp) == []
    assert len(shp.verts) <= 8 and np.count_nonzero(shp.verts[:, 2]) == 4       # exact arcs
    assert np.allclose(shp.radius(TH), racetrack(0.045, 0.025).radius(TH), atol=5e-6)


def test_units_axis_and_nested_outlines(drawing):
    def draw(m, d):
        race_lines(m, 4.5, 2.5, "VACUUM", at=(100, 50))
        m.add_circle((100, 50), 6, dxfattribs={"layer": "PIPE"})
        m.add_circle((105.4, 50), 0.3, dxfattribs={"layer": "WATER"})
        m.add_text("cooling")

    path = drawing(draw, units=5)                    # cm
    every = read_outlines(path, axis=(100, 50))
    assert [q.layer for q in every] == ["PIPE", "VACUUM", "WATER"]
    assert every[0].area == pytest.approx(math.pi * 0.06**2, rel=1e-12)
    inner = read_outline(path, axis=(100, 50))
    assert inner.layer == "VACUUM"
    assert inner.bounds == pytest.approx((-0.045, -0.025, 0.045, 0.025), abs=1e-9)
    assert read_outline(path, axis=(100, 50), which="outer").layer == "PIPE"
    assert read_outline(path, axis=(100, 50), layers="pipe").layer == "PIPE"
    with pytest.raises(ValueError, match="contains the beam axis"):
        read_outline(path)
    path = drawing(draw, units=0)
    with pytest.raises(ValueError, match="does not name its unit"):
        read_outlines(path)
    assert read_outline(path, unit="mm", axis=(100, 50)).bounds[2] == pytest.approx(0.0045)


def test_blocks_mirrors_and_curves(drawing):
    def draw(m, d):
        b = d.blocks.new("HALF")
        b.add_arc((0, 0), 20, -90, 90)
        m.add_blockref("HALF", (10, 0))
        m.add_blockref("HALF", (-10, 0), {"xscale": -1})
        m.add_line((-10, 20), (10, 20))
        m.add_line((10, -20), (-10, -20))

    o = read_outline(drawing(draw))
    assert o.area == pytest.approx(math.pi * 0.02**2 + 0.02 * 0.04, rel=1e-9)
    # drawn from behind: x runs the other way
    o = read_outline(drawing(lambda m, d: m.add_lwpolyline(
        [(-10, -5, 0), (30, -5, 1), (30, 5, 0), (-10, 5, 0)], format="xyb", close=True,
        dxfattribs={"extrusion": (0, 0, -1)})))
    assert o.bounds == pytest.approx((-0.035, -0.005, 0.01, 0.005), abs=1e-9)
    o = read_outline(drawing(lambda m, d: m.add_ellipse((0, 0), (30, 0), 0.5)))
    assert o.area == pytest.approx(math.pi * 0.03 * 0.015, rel=1e-3)
    shp = o.shape("ell")
    exact = 1 / np.hypot(np.cos(TH) / 0.03, np.sin(TH) / 0.015)
    assert len(shp.verts) <= 99 and np.allclose(shp.radius(TH), exact, atol=5e-5)
    # the old format, without a unit, as many CAD programs write it
    path = drawing(lambda m, d: m.add_polyline2d([(20, -10), (20, 10), (-20, 10), (-20, -10)],
                                                 close=True), version="R12")
    assert read_outline(path, unit="mm").area == pytest.approx(8e-4)


def test_open_and_ambiguous_drawings(drawing):
    with pytest.raises(ValueError, match=r"no closed outline; open ends.*\n.*\(20, 25"):
        read_outlines(drawing(lambda m, d: race_lines(m, 45, 25, gap=0.05)))
    assert len(read_outlines(drawing(lambda m, d: race_lines(m, 45, 25, gap=0.05)),
                             join=1e-4)) == 1

    def branch(m, d):
        race_lines(m, 45, 25)
        m.add_line((20, 25), (20, 40))
    with pytest.raises(ValueError, match="more than two lines meet"):
        read_outlines(drawing(branch))


def test_concave_arcs_and_off_centre_shapes(drawing):
    # rounded shoulder between a gap and a wide chamber: arcs bent both ways
    path = drawing(lambda m, d: m.add_lwpolyline(
        [(30, -4, 0), (30, 4, 0), (12, 4, -0.2), (6, 10, 0.4), (-6, 10, 0), (-20, 0, 0),
         (-6, -10, 0.4), (6, -10, -0.2), (12, -4, 0)], format="xyb", close=True))
    o = read_outline(path)
    shp = o.shape("s")
    assert shp.verts[:, 2].min() < 0 < shp.verts[:, 2].max()
    p = np.random.default_rng(1).uniform((-0.02, -0.013), (0.03, 0.013), (100000, 2))
    exact = np.array([o.contains(q) for q in p[:3000]])
    assert np.mean(inside([shp], p[:3000]) != exact) < 1e-3
    # a lens whose corners both lie above the origin is not taken for a mirrored half
    lens = Outline([(0.02, 0.001, 1.0), (-0.02, 0.001, 1.0)]).shape("lens")
    assert lens.radius(np.array([1.5 * math.pi]))[0] == pytest.approx(0.019, abs=1e-5)


def test_pieces_of_a_collimator(drawing):
    o = read_outline(drawing(lambda m, d: gap_points(m, bulge=0.3)))
    with pytest.raises(ValueError, match="hidden"):
        o.shape("col")
    p = np.random.default_rng(2).uniform((-0.03, -0.02), (0.037, 0.02), (40000, 2))
    exact = np.array([o.contains(q) for q in p])
    for main, sides in (o.pieces("col"), o.pieces("col", x=(-0.005, 0.005))):
        assert [s.name for s in sides] == ["col_side1", "col_side2"]
        assert all(check_shape(s) == [] for s in [main, *sides])
        assert np.allclose(np.abs(main.outline()).max(axis=0), (0.005, 0.002), atol=2e-6)
        assert np.mean(inside([main, *sides], p) != exact) < 2e-4
    with pytest.raises(ValueError, match="hidden"):
        o.pieces("col", x=0.005)
    # with the beam in one of the wide chambers, a second cut would be needed there
    with pytest.raises(ValueError, match="side piece cannot be seen"):
        o.transformed(dx=-0.015).pieces("x", x=-0.01)
    # turned by 90 degrees the cut is in y; one that needs no cut stays whole
    main, sides = o.transformed(angle=math.pi / 2).pieces("v")
    assert np.allclose(np.abs(main.outline()).max(axis=0), (0.002, 0.005), atol=2e-6)
    whole = Outline([(0.02, 0.01, 0), (-0.02, 0.01, 0), (-0.02, -0.01, 0), (0.02, -0.01, 0)])
    assert whole.pieces("r")[1] == [] and whole.area == pytest.approx(8e-4)


def test_collimator_in_a_wall(drawing, tmp_path):
    main, sides = read_outline(drawing(lambda m, d: gap_points(m))).pieces("col")
    w = WallBuilder().pipe(0, 10, rectangle(0.03, 0.02))
    w.insert_pieces(5, 5.1, (main, sides))
    assert w.check(length=10) == []            # the ends lie in the wide chamber
    w.write(tmp_path / "w.wall3d", length=10)
    # without the overlap synrad3d would see walls at the ends
    w = WallBuilder().pipe(0, 10, rectangle(0.03, 0.02))
    w.insert_pieces(5, 5.1, (main, sides), overlap=0.0)
    assert ["exactly at a step" in str(p) for p in w.check(length=10)] == [True] * 4


@pytest.mark.parametrize("overlap", [0.0, 1e-4])
def test_light_passes_beside_a_collimator(drawing, overlap):
    # the face of the step is open where the side chambers begin, also with
    # rounding errors in the position of the hit
    pieces = read_outline(drawing(lambda m, d: gap_points(m))).pieces("col")
    s0 = 5.123456789
    w = WallBuilder().pipe(0, 10, rectangle(0.031, 0.021))
    w.insert_pieces(s0, s0 + 0.1, pieces, overlap=overlap)
    t = straight_table()
    t.geometry[:, 0] += 1234.56789
    sc = w.build().to_scene(t)
    r0, ex, ey, es = reference_frame(t, 1.0)
    n = 40
    x, y = (g.ravel() for g in np.meshgrid(np.linspace(0.006, 0.0305, n),
                                            np.linspace(-0.0205, 0.0205, n)))
    h = sc.trace(r0 + x[:, None] * ex + y[:, None] * ey, np.tile(es, (n * n, 1)))
    beside = (x < 0.03) & (np.abs(y) < 0.02)
    assert np.all(~np.isfinite(h.t[beside]) | (h.t[beside] > 8.9))      # to the open end
    assert np.allclose(h.t[~beside], s0 - 1.0, atol=1e-9)


def test_from_the_drawing_to_the_lattice(drawing):
    # a slot to the right and a step at the top right, as drawn
    pts = [(-30, -20), (50, -20), (50, 10), (20, 25), (-30, 25)]
    path = drawing(lambda m, d: m.add_lwpolyline(pts, close=True))

    def box(**how):
        q = read_outline(path, **how)
        assert q.area == pytest.approx(read_outlines(path)[0].area)      # still counter-clockwise
        return tuple(round(1e3 * v, 6) for v in q.bounds)

    # seen along +s, up at the top: x to the right and y down
    assert box(seen="+s") == (-30, -25, 50, 20)
    assert box(seen="-s") == (-50, -25, 30, 20)
    # a lattice with +y up has +x to the left
    assert box(seen="+s", lattice_up="+y") == (-50, -20, 30, 25)
    assert box(seen="-s", lattice_up="+y") == (-30, -20, 50, 25)
    # drawn lying: up is to the right in the drawing, so its -y is to the right
    assert box(seen="+s", up="+x") == (-25, -50, 20, 30)
    with pytest.warns(UserWarning, match="seen="):
        assert box() == (-30, -20, 50, 25)
    with pytest.raises(ValueError):
        box(seen="front")
    # arcs keep their side
    path = drawing(lambda m, d: race_lines(m, 45, 25))
    a, b = read_outline(path), read_outline(path, seen="+s")
    assert a.area == pytest.approx(b.area) and a.symmetric()
    assert b.shape("x").radius(TH) == pytest.approx(a.shape("x").radius(TH), abs=1e-6)
