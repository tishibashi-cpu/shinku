"""Showing and comparing walls, and which way is up."""

import base64
import json
import warnings

import numpy as np
import pytest

from shinku.kosen.builder import WallBuilder, circle, cut, polygon, racetrack, rectangle
from shinku.kosen.view import compare, main, write_html
from shinku.kosen.wall3d import Wall3D


def chamber(depth=0.02, up=None, slot=0.006):
    b = WallBuilder(up).pipe(0, 2, circle(0.03))
    b.modify(0.5, 0.6, lambda q: cut(q, y_max=depth))
    return b.side_chamber("ante", [(1.0, rectangle(0.03, slot, center=(0.05, 0))),
                                   (1.5, rectangle(0.03, slot, center=(0.05, 0)))])


def page_data(path):
    text = path.read_text()
    a = text.index("const DATA = ") + len("const DATA = ")
    return json.loads(text[a:text.index(";\n", a)])


def test_up_is_kept_and_changes_no_number():
    a, b, c = (chamber(up=u).build() for u in (None, "-y", "+y"))
    assert [w.up for w in (a, b, c)] == [None, "-y", "+y"]
    for w in (a, b, c):
        r = Wall3D.parse(w.to_text("a title"))
        assert r.up == w.up == WallBuilder.from_wall(r).up
        assert r.sections == a.sections
    strip = [[t for t in w.to_text().splitlines() if not t.startswith("!")] for w in (a, b, c)]
    assert strip[0] == strip[1] == strip[2]
    assert "+x points to the right and +y points down" in b.to_text()
    assert "+x points to the left and +y points up" in c.to_text()
    assert "not given" in a.to_text()
    with pytest.raises(ValueError):
        WallBuilder(up="down")
    with pytest.raises(ValueError):
        Wall3D.parse("! up = -y\n! up = +y\n")


def test_write_warns_if_up_matters(tmp_path):
    with pytest.warns(UserWarning, match="up is not given"):
        chamber().write(tmp_path / "a.wall3d")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chamber(up="-y").write(tmp_path / "a.wall3d")
        WallBuilder().pipe(0, 1, racetrack(0.04, 0.02)).write(tmp_path / "b.wall3d")


def test_compare_finds_the_difference():
    a = chamber().build()
    same = compare(a, Wall3D.parse(a.to_text()))
    assert same.distance.max() == 0 and same.places() == []
    d = compare(a, chamber(depth=0.019).build())
    (p,) = d.places()
    assert p["distance"] == pytest.approx(1e-3, rel=1e-6)
    assert 0.5 < p["s0"] <= p["s"] <= p["s1"] < 0.6
    assert p["y"] in (pytest.approx(0.02), pytest.approx(0.019))
    # the side chamber only; walls that coincide but have other vertices do not differ
    d = compare(a, chamber(slot=0.005).build())
    (p,) = d.places()
    assert p["distance"] == pytest.approx(1e-3, rel=1e-6) and 1.0 < p["s0"] < p["s1"] < 1.5
    box = WallBuilder().pipe(0, 2, rectangle(0.03, 0.02)).build()
    poly = polygon([(0.03, -0.02), (0.03, 0.01), (0.03, 0.02), (-0.03, 0.02), (-0.03, -0.02)])
    assert compare(box, WallBuilder().pipe(0, 2, poly).build()).distance.max() < 1e-8


def test_compare_refuses_other_frames():
    with pytest.raises(ValueError, match="different frames"):
        compare(chamber(up="+y").build(), chamber(up="-y").build())
    with pytest.raises(ValueError):
        compare(chamber().build(), WallBuilder().pipe(3, 4, circle(0.03)).build())


def test_page(tmp_path):
    out = tmp_path / "w.html"
    a, b = chamber(up="-y").build(), chamber(depth=0.019).build()
    b.write(tmp_path / "b<c>.wall3d")
    assert write_html(out, a, tmp_path / "b<c>.wall3d", s_range=(0.2, 1.2)) is not None
    q = page_data(out)
    assert q["up"] == "-y" and len(q["walls"]) == 2 and len(q["diff"]["places"]) == 1
    w = q["walls"][0]
    assert [t["name"] for t in w["tubes"]] == ["", "ante"]
    s = np.frombuffer(base64.b64decode(w["tubes"][0]["s"]), "<f8")
    assert np.array_equal(s, [0, 0.5, 0.5, 0.6, 0.6, 2])
    shp = w["shapes"][w["tubes"][0]["shape"][2]]
    p = np.frombuffer(base64.b64decode(shp["p"]), "<f4").reshape(-1, 2)
    assert p[:, 1].max() == pytest.approx(20) and p[:, 1].min() == pytest.approx(-30)
    assert "b<c>" not in out.read_text()
    with pytest.raises(ValueError):
        write_html(out, a, up="+y")
    with pytest.raises(ValueError):
        write_html(out, a, s_range=(5, 6))


def test_command(tmp_path, capsys):
    f, g = tmp_path / "a.wall3d", tmp_path / "b.wall3d"
    chamber(up="-y").write(f)
    chamber(0.019, up="-y").write(g)
    assert main([str(f), "--compare", str(g), "-o", str(tmp_path / "o.html")]) == 0
    assert "more than 0.05 mm: 1" in capsys.readouterr().out
    assert main([str(f), "--up=+y", "-o", str(tmp_path / "o.html")]) == 1
    assert "up = -y" in capsys.readouterr().err


def ring(depth=0.02):
    """5 m around, with a groove at 4.7 to 4.8 m and a side chamber that ends at s = 5 m."""
    b = WallBuilder("-y").pipe(0, 5, circle(0.03))
    b.modify(4.7, 4.8, lambda q: cut(q, y_max=depth))
    return b.side_chamber("ante", [(4.5, rectangle(0.03, 0.006, center=(0.05, 0))),
                                   (5.0, rectangle(0.03, 0.006, center=(0.05, 0)))])


def test_range_before_the_start_of_a_ring(tmp_path):
    out, a = tmp_path / "w.html", ring().build()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_html(out, a, s_range=(-1, 1))
    w = page_data(out)["walls"][0]
    tubes = [(t["name"], np.frombuffer(base64.b64decode(t["s"]), "<f8")) for t in w["tubes"]]
    assert [n for n, _ in tubes] == ["", "ante"] and w["length"] == 5
    assert np.allclose(tubes[0][1], [-5, -0.3, -0.3, -0.2, -0.2, 0, 4.7])
    assert np.allclose(tubes[1][1], [-0.5, 0])
    # a range before s = 0 only, which was "no wall in this range"
    write_html(out, a, s_range=(-0.25, -0.1))
    write_html(out, a, s_range=(0, 1))
    assert page_data(out)["walls"][0]["length"] is None
    # the same difference, at s - length
    b = ring(0.019).build()
    (p,), (q,) = compare(a, b).places(), compare(a, b, (-1, 1)).places()
    assert q["distance"] == pytest.approx(p["distance"]) == pytest.approx(1e-3)
    assert [q[k] + 5 for k in ("s0", "s1", "s")] == pytest.approx([p[k] for k in ("s0", "s1", "s")])


def test_range_beyond_the_wall(tmp_path, capsys):
    out = tmp_path / "w.html"
    with pytest.warns(UserWarning, match="beyond the wall"):        # not a ring: starts at 1
        write_html(out, WallBuilder().pipe(1, 2, circle(0.03)).build(), s_range=(-1, 1.5))
    with pytest.raises(ValueError, match="smaller s comes first"):
        write_html(out, ring().build(), s_range=(1, -1))
    f = tmp_path / "a.wall3d"
    ring().write(f)
    assert main([str(f), "--range", "-6", "6", "-o", str(out)]) == 0
    assert "goes beyond the wall" in capsys.readouterr().err
    assert main([str(f), "--range", "-0.35", "0.1", "-o", str(out)]) == 0
    assert capsys.readouterr().err == ""
