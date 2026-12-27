"""Tests of the wall mesh, the ray tracer and the direct light."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from shinku.kosen import spectrum
from shinku.kosen.direct import E_CHARGE, direct_light
from shinku.kosen.sources import build_sources
from shinku.kosen.wall import Wall, reference_frame
from test_sources import _table

ROOT = Path(__file__).resolve().parents[1]
needs_sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SHINKU_SAD not set")


def _integral(pdf, a, b, n=400001):
    """Integral of pdf from a to b with X = tan(u) (handles infinite ends)."""
    u = np.linspace(math.atan(a), math.atan(b), n)
    f = pdf(np.tan(u)) / np.cos(u) ** 2
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(u)))


def test_angular_distributions():
    for pdf, cdf in ((spectrum.power_pdf, spectrum.power_cdf),
                     (spectrum.number_pdf, spectrum.number_cdf)):
        assert _integral(pdf, -math.inf, math.inf) == pytest.approx(1.0, abs=1e-9)
        for x in (-3.0, -0.2, 0.0, 0.7, 5.0, 40.0):
            assert cdf(x) == pytest.approx(_integral(pdf, -math.inf, x), abs=1e-9)
    nodes, wp, wn = spectrum.strata()
    assert wp.sum() == pytest.approx(1.0, abs=1e-12)
    assert wn.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(nodes, -nodes[::-1])
    assert np.all(np.diff(nodes) > 0)


def _flat_wall_case(h_res):
    L, th, dist, size = 2.0, 0.05, 10.0, 5.0
    t = _table([("BEND", {"L": L, "ANGLE": th})])
    src, _ = build_sources(t)
    h = th / L
    # SAD's frame with all angles 0: s = +X, x = -Y, y = -Z; ANGLE > 0 bends to -x
    eu, es, ey = np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0])

    def r(phi):
        return (math.sin(phi) / h) * es + ((math.cos(phi) - 1) / h) * eu

    def tangent(phi):
        return math.cos(phi) * es - math.sin(phi) * eu

    n = tangent(th)
    q = r(th) + dist * n
    w_ax = np.cross(ey, n)
    corners = [q + size * (a * w_ax + b * ey) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    wall = Wall(np.array(corners), np.array([[0, 1, 2], [0, 2, 3]]))
    hits = direct_light(src, t, wall, current=2.0, h_res=h_res)
    # analytic: power uniform in the emission angle phi
    phis = np.linspace(0.0, th, 200001)
    wa = np.array([(r(p) + ((q - r(p)) @ n) / (tangent(p) @ n) * tangent(p) - q) @ w_ax
                   for p in phis])
    return src, hits, (hits.point - q) @ w_ax, (hits.point - q) @ ey, wa


def test_direct_light_on_flat_wall():
    src, hits, w, z, wa = _flat_wall_case(h_res=1e-3)
    power = 2.0 * src.energy_loss()
    assert hits.power.sum() == pytest.approx(power, rel=1e-12)
    assert hits.photons.sum() == pytest.approx(2.0 * np.sum(src.flux * src.ds) / E_CHARGE,
                                               rel=1e-12)
    assert hits.lost_power == 0.0
    edges = np.linspace(wa.min(), wa.max(), 11)
    ours, _ = np.histogram(w, edges, weights=hits.power)
    exact = np.histogram(wa, edges)[0] / len(wa) * power
    # point-sampling error: about one emission point per bin
    spacing = np.median(np.diff(np.unique(np.round(w, 9))))
    tol = 2 * spacing / (edges[1] - edges[0])
    assert np.abs(ours[1:-1] / exact[1:-1] - 1).max() < tol
    assert abs(np.average(z, weights=hits.power)) < 1e-12
    core = np.abs(hits.x) < 10   # at most the bend angle (0.05) from the normal
    assert np.all(hits.cos_incidence[core] > math.cos(0.05) - 1e-9)


def test_tube_from_sections():
    t = _table([("DRIFT", {"L": 10.0})])
    t.geometry[:, 0] = t.s          # straight line along +X (SAD frame with all angles 0)
    m = 48
    phi = 2 * np.pi * np.arange(m) / m
    ring = 0.03 * np.c_[np.cos(phi), np.sin(phi)]
    s = np.linspace(0.0, 10.0, 21)
    wall = Wall.from_sections(t, s, [ring] * len(s))
    assert len(wall) == 2 * m * 20
    perimeter = m * 2 * 0.03 * math.sin(math.pi / m)
    assert wall.areas.sum() == pytest.approx(perimeter * 10.0, rel=1e-12)
    r0, _, _, es = reference_frame(t, 2.0)
    ang = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    d = np.c_[0.3 * np.ones_like(ang), np.cos(ang), np.sin(ang)]   # local (s, x, y)
    _, ex, ey, _ = reference_frame(t, 2.0)
    dirs = d[:, :1] * es + d[:, 1:2] * ex + d[:, 2:3] * ey
    tt, tri, _, _ = wall.trace(np.tile(r0, (len(ang), 1)), dirs)
    assert np.all(tri >= 0)
    hit = r0 + tt[:, None] * dirs
    rad = np.hypot((hit - r0) @ ex, (hit - r0) @ ey)
    assert np.all(rad > 0.03 * math.cos(math.pi / m) - 1e-12) and np.all(rad < 0.03 + 1e-12)
    assert np.all(wall.labels[tri] == 4)   # hits at s = 2.009, between sections 4 and 5
    tt2, tri2, _, _ = wall.trace(np.tile(r0, (2, 1)), np.array([es, -es]))
    assert np.all(tri2 == -1)              # open ends


def test_stl_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    tris = rng.normal(size=(30, 3, 3))
    lines = ["solid x"]
    for tr in tris:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {a:.17g} {b:.17g} {c:.17g}" for a, b, c in tr]
        lines += ["endloop", "endfacet"]
    lines.append("endsolid x")
    (tmp_path / "a.stl").write_text("\n".join(lines))
    wa = Wall.from_stl(tmp_path / "a.stl", scale=1e-3)
    assert np.allclose(np.sort(wa.corners.reshape(-1)), np.sort(tris.reshape(-1) * 1e-3))
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tris
    (tmp_path / "b.stl").write_bytes(b"\0" * 80 + np.uint32(len(tris)).tobytes() + rec.tobytes())
    wb = Wall.from_stl(tmp_path / "b.stl")
    assert len(wb) == 30
    assert np.allclose(np.sort(wb.corners.reshape(-1)),
                       np.sort(tris.astype(np.float32).astype(float).reshape(-1)))


@needs_sad
def test_test_ring_chamber_conserves_power():
    from shinku.sad.export import export_lattice
    table = export_lattice((ROOT / "examples/test_ring/test_ring.sad").read_text(), use="RING")
    src, _ = build_sources(table)
    # a 60 mm x 40 mm rectangular chamber over the first 40 m, closed ends
    rect = np.array([[0.03, 0.02], [-0.03, 0.02], [-0.03, -0.02], [0.03, -0.02]])
    s = np.linspace(0.0, 40.0, 401)
    wall = Wall.from_sections(table, s, [rect] * len(s), closed_ends=True)
    sel = np.nonzero(src.s < 39.0)[0]
    hits = direct_light(src, table, wall, current=1.0, select=sel)
    total = float(np.sum((src.power * src.ds)[sel]))
    assert hits.power.sum() + hits.lost_power == pytest.approx(total, rel=1e-12)
    assert hits.lost_power < 1e-3 * total   # only through the closed end's fan gaps, if any
    # light from a bend lands on the outer side (-x for ANGLE > 0) of the chamber
    p, n = hits.per_triangle(len(wall))
    assert p.sum() == pytest.approx(hits.power.sum())


def test_warning_if_the_slices_are_too_long():
    with pytest.warns(UserWarning, match="max_sub"):
        _flat_wall_case(h_res=1e-5)
