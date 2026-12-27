"""Scenes: instances, perforated plates against their explicit triangles."""

import math
from collections import Counter

import numpy as np
import pytest

from shinku.kosen.scene import HoleArray, Plate, Scene
from shinku.kosen.wall import Wall


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def screen(origin=(0, 0, 0), axes=None):
    # invented screen: two rows of round holes and a row of slots
    return Plate(np.asarray(origin, float), np.eye(3) if axes is None else axes,
                 0.1, 0.03, 0.0015,
                 [HoleArray("circle", 0.01, 0.008, 0.006, 0.007, 14, 2, 0.002),
                  HoleArray("slot", 0.01, 0.024, 0.02, 0.01, 4, 1, 0.004, 0.003)])


def test_instances_match_the_mesh_in_the_global_frame():
    rng = np.random.default_rng(3)
    v = rng.uniform(-1, 1, (300, 3))
    f = np.arange(300).reshape(-1, 3)
    sc, ref = Scene(), Scene()
    part = sc.add_part(v, f, "wall")
    placed = []
    for k in range(3):
        o, a = rng.normal(size=3), rotation(k)
        sc.add_instance(part, o, a)
        placed.append(o + v @ a)
    ref.add_mesh(np.vstack(placed), np.vstack([f + 300 * k for k in range(3)]))
    org = rng.uniform(-2, 2, (5000, 3))
    d = rng.normal(size=(5000, 3))
    h, r = sc.trace(org, d), ref.trace(org, d)
    assert np.array_equal(h.object >= 0, r.object >= 0)
    hit = h.object >= 0
    assert hit.sum() > 500
    assert np.array_equal(h.object[hit] * 100 + h.prim[hit], r.prim[hit])
    assert np.allclose(h.t[hit], r.t[hit], rtol=1e-12, atol=1e-12)
    assert np.all(np.einsum("ij,ij->i", h.normal[hit], d[hit]) < 0)


def test_explicit_plate_mesh_is_closed():
    sc = Scene()
    p = screen()
    sc.add_plate(p)
    m = sc.to_mesh(32)
    e = np.vstack([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]])
    c = Counter(map(tuple, e))
    # every edge once in each direction: closed and consistently oriented
    assert all(v == 1 and c.get((k[1], k[0]), 0) == 1 for k, v in c.items())
    vol = np.einsum("ij,ij->i", m.corners[:, 0],
                    np.cross(m.corners[:, 1], m.corners[:, 2])).sum() / 6
    exact = (p.lu * p.lv - sum(h.open_area for h in p.holes)) * p.thick
    # polygons of 32 corners are inside the holes: a little more material
    assert vol > exact and vol / exact - 1 < 0.01
    assert set(np.unique(m.labels)) == {sc.tags["screen"], sc.tags["screen_hole"]}


@pytest.mark.parametrize("seed", [0, 1])
def test_plate_agrees_with_its_triangles(seed):
    a = rotation(seed + 10)
    o = np.array([0.3, -0.2, 0.1])
    sc = Scene()
    sc.add_plate(screen(o, a))
    rng = np.random.default_rng(seed)
    n = 100000
    loc = np.c_[rng.uniform(0.0, 0.1, n), rng.uniform(0.0, 0.03, n), np.full(n, -0.01)]
    dl = np.c_[rng.uniform(-0.3, 0.3, (n, 2)), np.ones(n)]
    org, d = o + loc @ a, dl @ a
    h = sc.trace(org, d)
    assert 0.2 < (h.object < 0).mean() < 0.5   # some rays pass the holes
    med = []
    for n_arc in (256, 1024):
        r = Scene.from_wall(sc.to_mesh(n_arc)).trace(org, d)
        # differences only from the polygon corners of the holes
        assert np.mean((h.object >= 0) != (r.object >= 0)) < 1e-4
        both = (h.object >= 0) & (r.object >= 0)
        dt = np.abs(h.t[both] - r.t[both])
        wall = h.prim[both] == 2
        assert np.all(dt[~wall] < 1e-9)        # faces: exact
        med.append(np.median(dt[wall]))
    # hole walls: the polygon error falls as 1/n_arc^2 (16 times here)
    assert med[1] < 1e-7 and med[0] / med[1] > 10


def test_normal_incidence_passes_the_open_fraction():
    sc = Scene()
    p = screen()
    sc.add_plate(p)
    rng = np.random.default_rng(5)
    n = 400000
    org = np.c_[rng.uniform(0, p.lu, n), rng.uniform(0, p.lv, n), np.full(n, -1.0)]
    h = sc.trace(org, np.tile([0.0, 0.0, 1.0], (n, 1)))
    f = (h.object < 0).mean()
    assert abs(f - p.open_fraction) < 4 * np.sqrt(f * (1 - f) / n)
    assert np.all(h.prim[h.object >= 0] == 0)


def test_holes_must_fit_their_cells():
    with pytest.raises(ValueError):
        Scene().add_plate(Plate(np.zeros(3), np.eye(3), 0.1, 0.1, 0.001,
                                [HoleArray("circle", 0.01, 0.01, 0.005, 0.02, 3, 3, 0.003)]))


def test_export(tmp_path):
    sc = Scene()
    sc.add_plate(screen())
    sc.write_stl(tmp_path / "s.stl")
    sc.write_obj(tmp_path / "s.obj")
    w = Wall.from_stl(tmp_path / "s.stl")
    assert len(w) == len(sc.to_mesh())
    assert "g screen_hole" in (tmp_path / "s.obj").read_text()


@pytest.mark.parametrize("shift", [0.0, 1234.5678])
def test_no_ray_is_lost_on_an_edge(shift):
    """Rays aimed at vertices and edges of a closed tube, far from the origin too."""
    a = np.radians(np.arange(0, 360, 3.0))
    ring = np.stack([np.zeros(len(a)), 0.03 * np.cos(a), 0.03 * np.sin(a)], axis=1)
    v = np.concatenate([ring + [x, 0, 0] for x in np.linspace(0, 2, 41)])
    turn = math.radians(30)
    rot = np.array([[math.cos(turn), math.sin(turn), 0], [-math.sin(turn), math.cos(turn), 0],
                    [0, 0, 1]])
    v = v @ rot + [shift, -shift, 0.0]
    n = len(a)
    k = np.arange(40 * n).reshape(40, n)
    p, q = k.ravel(), np.roll(k, -1, axis=1).ravel()
    f = np.concatenate([np.c_[p, q, p + n], np.c_[q, q + n, p + n]])
    sc = Scene()
    sc.add_mesh(v, f)
    e = f[n:-n]
    aim = np.concatenate([v[e[:, 0]], 0.5 * (v[e[:, 0]] + v[e[:, 1]]),
                          0.3 * v[e[:, 1]] + 0.7 * v[e[:, 2]]])
    start = np.array([0.001, 0.0002, 0.0]) @ rot + [shift, -shift, 0.0]
    d = aim - start
    h = sc.trace(np.tile(start, (len(d), 1)), d)
    assert np.all(h.object >= 0)
    assert np.allclose(h.t, 1.0, atol=1e-6)
