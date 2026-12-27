import numpy as np
import pytest
from tests.ring import ring_table

from shinku.kosen.builder import WallBuilder, circle, rectangle
from shinku.kosen.cut import cut_mesh, cut_scene


def _area(v, f):
    x = v[f]
    return 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)


def test_cut_keeps_area_and_closure():
    rng = np.random.default_rng(3)
    # tetrahedra, with a corner and an edge on a cut
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.3, 1]]) + 0.0
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    for places in ([0.5], [0.25, 0.5, 0.8], rng.uniform(0, 1, 5)):
        w, q, g, parent = cut_mesh(v, v, f, places)
        assert np.allclose(w, q)
        a = _area(w, g)
        assert np.allclose(np.bincount(parent, a, 4), _area(v, f))
        for s in places:                                    # no triangle goes across
            d = w[g, 0] - s
            assert not np.any((d.min(axis=1) < -1e-6) & (d.max(axis=1) > 1e-6))
        good = g[a > 1e-12]
        e = np.sort(np.concatenate([good[:, [0, 1]], good[:, [1, 2]], good[:, [2, 0]]]), axis=1)
        assert np.all(np.unique(e, axis=0, return_counts=True)[1] == 2)
        x = w[g]
        assert np.sum(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2]))) == \
            pytest.approx(np.sum(np.einsum("ij,ij->i", v[f][:, 0], np.cross(v[f][:, 1], v[f][:, 2]))))


def test_many_cuts_keep_the_mesh_closed():
    w = WallBuilder().pipe(0, 4, circle(0.02)).build()
    scene = w.to_scene(ring_table(), n_theta=16, s_range=(1, 3))
    v, f, _ = scene.parts[0]
    q = scene.vertex_data["sxy"][0]
    places = np.arange(1.003, 3, 0.01)
    x, y, g, parent = cut_mesh(v, q, f, places)
    a = _area(x, g)
    np.testing.assert_allclose(np.bincount(parent, a, len(f)), _area(v, f), rtol=1e-9)
    k = np.searchsorted(places, y[g, 0].mean(axis=1))       # each piece in one cell
    lo, hi = np.r_[-np.inf, places][k], np.r_[places, np.inf][k]
    assert np.all(y[g, 0].min(axis=1) > lo - 1e-6) and np.all(y[g, 0].max(axis=1) < hi + 1e-6)

    def open_edges(f):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        n = np.unique(e, axis=0, return_counts=True)[1]
        assert n.max() == 2
        return np.sum(n == 1)
    assert open_edges(g) == open_edges(f)


def test_cut_scene_with_side_chamber():
    t = ring_table()
    w = WallBuilder("-y").pipe(0, 4, circle(0.03))
    slot = rectangle(0.02, 0.006, center=(-0.04, 0))
    w.side_chamber("ante", [(1.0, slot), (3.0, slot)])
    scene = w.build().to_scene(t, s_range=(0, 4), n_theta=48)
    out, objects, parents = cut_scene(scene, [0.5, 2.0, 3.5], (0.5, 3.5))
    assert set(out.chambers.values()) == {"main", "ante"}
    assert len(out.unions) == 1
    for n, o in enumerate(objects):
        s = out.vertex_data["sxy"][n][:, 0]
        assert s.min() >= 0.5 - 1e-9 and s.max() <= 3.5 + 1e-9
        assert parents[n].max() < len(scene.parts[scene.objects[o][1]][1])
    # half the length of the round pipe, half the area
    a = _area(*out.parts[out.objects[0][1]][:2]).sum()
    assert a == pytest.approx(3 * 2 * np.pi * 0.03, rel=0.01)
