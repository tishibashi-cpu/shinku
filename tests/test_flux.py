"""Photon numbers above an energy, and the photon flux given to desorption."""

import math
from dataclasses import replace

import numpy as np
import pytest

from ring import ring_table
from shinku.kosen import spectrum
from shinku.kosen.builder import WallBuilder, racetrack
from shinku.kosen.direct import direct_light
from shinku.kosen.flux import PhotonFlux, photon_flux
from shinku.kosen.optics import Reflectivity
from shinku.kosen.post import deposits, energy_edges, energy_spectrum
from shinku.kosen.reflect import Surface, reflect_light
from shinku.kosen.scene import HoleArray, Plate, Scene
from shinku.kosen.sources import build_sources


@pytest.fixture(scope="module")
def ring():
    t = ring_table(n=8, straight=1.0, length=1.0)
    src, _ = build_sources(t)
    scene = WallBuilder().pipe(0, t.s[-1], racetrack(0.04, 0.02)).build().to_scene(t)
    return t, src, scene, direct_light(src, t, scene, current=0.5, h_res=8e-3)


def flat(r):
    return Surface(Reflectivity([1e-3, 1e9], [1e-9, 2.0], [[r, r], [r, r]]))


@pytest.fixture(scope="module")
def light(ring):
    # reflectivity that falls steeply with energy times angle
    e, a = np.geomspace(1, 1e6, 200), np.geomspace(1e-5, math.pi / 2, 200)
    r = 0.95 / (1 + (e[:, None] * a / 40.0) ** 2)
    return reflect_light(ring[3], ring[2], Surface(Reflectivity(e, a, r), 1e-7, 5e-6),
                         n_photons=30_000)


def tail(y):
    """Fraction of the photons above y critical energies: int_y^inf (v - y) K_5/3(v) dv
    over its value at y = 0, 5 pi / 3."""
    from scipy.integrate import quad
    from scipy.special import kv

    return quad(lambda u: (math.exp(u) - y) * kv(5 / 3, math.exp(u)) * math.exp(u),
                math.log(y), math.log(100), limit=500)[0] * 3 / (5 * math.pi)


def test_number_above_an_energy_is_that_of_the_theory(ring):
    _, src, _, h = ring
    ec = src.critical_energy[src.g > 0]
    assert np.ptp(ec) < 1e-9 * ec[0]
    n0 = h.photons.sum()
    for y in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 3.0, 8.0):
        assert h.above(y * ec[0])[1].sum() / n0 == pytest.approx(tail(y), rel=4e-3)
    p, n = h.above(0.0)
    assert np.array_equal(p, h.power) and np.array_equal(n, h.photons)


def test_energy_and_number_fractions():
    edges, w = spectrum.xi_grid()
    for (kind, pol), v in w.items():
        assert spectrum.fraction_above(0.0, kind, pol) == 1.0
        assert spectrum.fraction_above(edges[300], kind, pol) == pytest.approx(v[300:].sum())
        # far above the critical energy, where 1 minus the rest would be rounding errors
        top = spectrum.fraction_above(edges[-3], kind, pol)
        assert top == pytest.approx(v[-2:].sum(), rel=1e-12, abs=0)
        assert spectrum.fraction_above(np.array([edges[-1], np.inf]), kind, pol).tolist() == [0.0, 0.0]


def test_absorbed_and_arriving_at_constant_reflectivity(ring):
    t, src, scene, h = ring
    R = 0.6
    r = reflect_light(h, scene, flat(R), n_photons=50_000)
    for e in (0.0, 10.0, 2e4):
        n = h.above(e)[1].sum()
        first = r.first_above(e)
        assert first[1] == pytest.approx((1 - R) * h.above(e)[1], rel=1e-9)
        assert first[0] == pytest.approx((1 - R) * h.above(e)[0], rel=1e-9)
        d = deposits(r, scene, src, t, "absorbed", e)
        a = deposits(r, scene, src, t, "arriving", e)
        got, err = d.total("photons")
        assert abs(got - n) < 4 * err + 1e-3 * n
        got, err = a.total("photons")
        assert abs(got - n / (1 - R)) < 4 * err + 1e-3 * n
        for k in (1, 3):            # hits after k reflections
            m = r.arriving[(r.order == k) & (r.energy >= e)].sum()
            assert m == pytest.approx(R**k * n, rel=0.02)


def test_threshold_agrees_with_the_spectrum(ring, light):
    t, src, scene, _ = ring
    edges = energy_edges(1e-3, 1e7, 40)          # 10 and 1000 eV are among them
    for kind in ("absorbed", "direct", "first", "reflected", "arriving"):
        q = energy_spectrum(light, kind, edges)
        for e in (10.0, 1000.0):
            d = deposits(light, scene, src, t, kind, e)
            power, photons = q.above(e)
            # the first hits: a Monte Carlo difference in the spectrum
            assert d.power.sum() == pytest.approx(power, rel=0.015)
            assert d.photons.sum() == pytest.approx(photons, rel=0.015)
    assert np.all(light.first_above(1000.0)[1] >= 0)
    # nothing is lost between the first hits and the reflected light
    away = light.incident.above(1000.0)[1].sum() - light.first_above(1000.0)[1].sum()
    start = light.start_photons[light.start_energy >= 1000.0].sum()
    assert away == pytest.approx(start, rel=0.02)


def test_thresholds_with_single_photons(ring):
    t, src, scene, h = ring
    mc = direct_light(src, t, scene, current=0.5, method="montecarlo", n_photons=200_000)
    r = reflect_light(mc, scene, flat(0.5), n_photons=50_000)
    d = deposits(r, scene, src, t, "first", 100.0)
    n, err = d.total("photons")
    assert abs(n - 0.5 * h.above(100.0)[1].sum()) < 4 * err
    assert err < 0.02 * n


@pytest.fixture(scope="module")
def limited(ring, light):
    return reflect_light(ring[3], ring[2], light_surface(), n_photons=30_000, seed=5, e_min=100.0)


def light_surface():
    e, a = np.geomspace(1, 1e6, 200), np.geomspace(1e-5, math.pi / 2, 200)
    return Surface(Reflectivity(e, a, 0.95 / (1 + (e[:, None] * a / 40.0) ** 2)), 1e-7, 5e-6)


def test_an_energy_limit_keeps_the_light_above_it(ring, light, limited):
    t, src, scene, _ = ring
    assert limited.energy.min() >= 100.0 and limited.start_energy.min() >= 100.0
    assert light.e_min == light.cut_power == light.cut_photons == 0
    # the first hits do not change, and nothing is lost in the balance
    assert np.array_equal(limited.first.power, light.first.power)
    assert limited.reflected_power + limited.cut_power == pytest.approx(light.reflected_power)
    assert limited.reflected_photons + limited.cut_photons == pytest.approx(light.reflected_photons)
    assert 0 < limited.cut_photons < light.reflected_photons
    start = (limited.start_energy * limited.start_photons).sum() * 1.602176634e-19
    assert start == pytest.approx(limited.reflected_power, rel=0.01)
    assert limited.start_photons.sum() == pytest.approx(limited.reflected_photons, rel=0.01)
    # the same light and the same spectrum above the limit
    edges = np.geomspace(100, 1e5, 7)
    for kind in ("absorbed", "reflected", "arriving", "leaving"):
        a, b = (energy_spectrum(q, kind, edges) for q in (light, limited))
        err = np.hypot(a.photons_error, b.photons_error)
        assert np.all(np.abs(a.photons - b.photons) < 4.5 * err + 1e-6 * a.photons.max()), kind
    for kind in ("absorbed", "arriving"):
        for e in (100.0, 1000.0):
            a, b = (deposits(q, scene, src, t, kind, e).total("photons") for q in (light, limited))
            assert abs(a[0] - b[0]) < 4.5 * math.hypot(a[1], b[1])


def test_counts_with_an_energy_limit(ring, light, limited):
    t, src, scene, _ = ring
    d, above = (deposits(limited, scene, src, t, "absorbed", e) for e in (0.0, 100.0))
    assert d.e_min == 100.0 and np.array_equal(d.photons, above.photons)
    full = deposits(light, scene, src, t).total()[0]
    assert d.power.sum() + limited.cut_power == pytest.approx(full, rel=0.01)
    assert limited.per_tag(scene)["wall"] == pytest.approx((d.power.sum(), d.photons.sum()))
    n = len(scene.parts[scene.objects[0][1]][1])
    assert limited.per_triangle(n)[1].sum() == pytest.approx(d.photons[d.object == 0].sum())
    assert deposits(limited, scene, src, t, "direct").e_min == 0      # computed at all energies
    assert energy_spectrum(limited).edges[0] == pytest.approx(100.0)
    edges = np.linspace(0, t.s[-1], 5)
    assert photon_flux(limited, scene, src, t, edges, (100,)).total[0] == pytest.approx(
        d.photons.sum())
    for f in (lambda: deposits(limited, scene, src, t, "absorbed", 10.0),
              lambda: photon_flux(limited, scene, src, t, edges),
              lambda: energy_spectrum(limited, "first", energy_edges())):
        with pytest.raises(ValueError, match="above 100 eV"):
            f()
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="e_min"):
            reflect_light(ring[3], scene, flat(0.5), n_photons=10, e_min=bad)


def test_an_energy_limit_with_single_photons_and_importance(ring):
    t, src, scene, h = ring
    mc = direct_light(src, t, scene, current=0.5, method="montecarlo", n_photons=50_000)
    r = reflect_light(mc, scene, flat(0.5), n_photons=20_000, e_min=1000.0)
    m = mc.energy >= 1000.0
    assert r.reflected_photons == pytest.approx(0.5 * mc.photons[m].sum())
    assert r.start_energy.min() >= 1000.0
    bias = 1.0 + (h.point[:, 2] > np.median(h.point[:, 2]))
    r = reflect_light(h, scene, flat(0.5), n_photons=20_000, e_min=1000.0, importance=bias)
    assert r.reflected_photons == pytest.approx(0.5 * h.above(1000.0)[1].sum(), rel=1e-6)
    assert r.start_photons.sum() == pytest.approx(r.reflected_photons, rel=0.02)
    # nothing left above the limit
    r = reflect_light(h, scene, flat(0.5), n_photons=100, e_min=1e12)
    assert r.n_photons == len(r.power) == 0 and r.cut_power > 0


def test_far_above_the_critical_energy(ring):
    # few photons are left: the absorbed part must still follow the reflectivity
    _, src, scene, h = ring
    e = 15 * src.critical_energy.max()
    a = reflect_light(h, scene, flat(0.3), n_photons=1000).first_above(e)[1].sum()
    assert a == pytest.approx(0.7 * h.above(e)[1].sum(), rel=1e-9)


def test_photon_flux(ring, light, tmp_path):
    t, src, scene, _ = ring
    edges = np.linspace(0, t.s[-1], 33)
    f = photon_flux(light, scene, src, t, edges, e_min=(0, 10, 1000))
    assert f.current == 0.5
    for i, e in enumerate(f.e_min):
        d = deposits(light, scene, src, t, e_min=e)
        _, n, err = d.profile(edges, "photons")
        assert f.per_length(e) == pytest.approx(n)
        assert f.absorbed_error[i] / np.diff(edges) == pytest.approx(err)
        assert f.absorbed[i].sum() == pytest.approx(f.total[i])
        assert f.faces.absorbed[i].sum() == pytest.approx(f.total[i])
        assert (f.per_area(e) * f.faces.area).sum() == pytest.approx(f.total[i])
        assert f.per_tag(e)["wall"] == pytest.approx(f.total[i])
    assert np.all(np.diff(f.absorbed, axis=0) <= 1e-9 * f.absorbed[0])
    assert np.all(f.arriving.sum(axis=1) > f.absorbed.sum(axis=1))
    # the area of a triangle, from its corners
    v, faces, _ = scene.parts[scene.objects[f.faces.object[0]][1]]
    a, b, c = v[faces[f.faces.triangle[0]]]
    assert f.faces.area[0] == pytest.approx(0.5 * np.linalg.norm(np.cross(b - a, c - a)))

    g = f.at_current(2.0)
    assert g.per_length(10) == pytest.approx(4 * f.per_length(10))
    assert g.dose(10, 3.0) == pytest.approx(f.dose(10, 3.0))
    assert g.dose(10, 1.0) == pytest.approx(1800 / 0.5 * 2 * f.per_length(10))
    assert f.dose(10, per="area").shape == f.faces.area.shape
    with pytest.raises(ValueError):
        f.per_length()
    with pytest.raises(ValueError):
        f.per_length(11)
    with pytest.raises(ValueError):
        photon_flux(light, scene, src, t, [1.0, 0.0])

    f.save(tmp_path / "f.npz")
    q = PhotonFlux.load(tmp_path / "f.npz")
    assert q.tags == f.tags and q.current == f.current
    assert np.array_equal(q.absorbed, f.absorbed)
    assert np.array_equal(q.faces.arriving, f.faces.arriving)
    f.write_csv(tmp_path / "f.csv")
    rows = np.loadtxt(tmp_path / "f.csv", delimiter=",", skiprows=1)
    assert rows.shape == (32, 14) and rows[:, 6] == pytest.approx(f.per_length(10))

    p = photon_flux(light.incident, scene, src, t, edges, faces=False)     # default threshold
    assert p.e_min.tolist() == [10.0] and p.faces is None
    assert p.per_length() == pytest.approx(p.per_length(count="arriving"))
    with pytest.raises(ValueError):
        p.per_area()


def test_areas_of_a_plate():
    holes = [HoleArray("circle", 0.02, 0.02, 0.01, 0.01, 2, 2, 0.002),
             HoleArray("slot", 0.06, 0.02, 0.02, 0.01, 1, 2, 0.004, 0.002),
             HoleArray("rectangle", 0.08, 0.02, 0.01, 0.01, 1, 1, 0.003, 0.002)]
    sc = Scene()
    sc.add_plate(Plate(np.zeros(3), np.eye(3), 0.1, 0.05, 0.001, holes))
    face, other, wall = sc.areas(0)
    m = sc.to_mesh(n_arc=256)
    area = 0.5 * np.linalg.norm(np.cross(m.corners[:, 1] - m.corners[:, 0],
                                         m.corners[:, 2] - m.corners[:, 0]), axis=1)
    hole = m.labels == sc.tags["screen_hole"]
    assert face == other and area[hole].sum() == pytest.approx(wall, rel=1e-3)
    up = np.isclose(np.abs(m.normals[:, 2]), 1)
    assert area[up].sum() == pytest.approx(2 * face, rel=1e-3)


def test_result_scales_with_the_current(ring):
    t, src, scene, h = ring
    one = direct_light(src, t, scene, current=1.0, h_res=8e-3)
    assert (h.current, one.current) == (0.5, 1.0)
    edges = [0.0, t.s[-1]]
    a = photon_flux(h, scene, src, t, edges).at_current(1.0)
    b = photon_flux(one, scene, src, t, edges)
    assert a.absorbed == pytest.approx(b.absorbed)
    assert replace(a, faces=None).total == pytest.approx(b.total)
