"""Rarefied gas: conductances, balance, pressure at the beam, desorption."""

import math

import numpy as np
import pytest

from ring import ring_table
from shinku.constants import K_BOLTZMANN
from shinku.kiryu.axis import on_orbit
from shinku.kiryu.desorb import dose, outgassing, photons_on, psd
from shinku.kiryu.gas import YIELDS, Yield, mean_speed
from shinku.kiryu.patches import Patches, close_ends, exchange
from shinku.kiryu.profile import beam_pressure
from shinku.kiryu.solve import Kiryu, view
from shinku.kosen.builder import WallBuilder, circle, racetrack
from shinku.kosen.direct import direct_light
from shinku.kosen.scene import Scene
from shinku.kosen.sources import build_sources

Z = ((0, 0, 0), (0, 0, 1))


def tube(length, radius=0.05, n=96):
    """A straight tube with the ends "in" and "out"; same section area as the circle."""
    sc, a = Scene(), 2 * np.pi * np.arange(n) / n
    r = radius / math.sqrt(np.sinc(2 / n))
    v = np.array([(r * np.cos(t), r * np.sin(t), z) for z in (0, length) for t in a])
    k = np.arange(n)
    q = (k + 1) % n
    sc.add_mesh(v, np.vstack([np.c_[k, q, q + n], np.c_[k, q + n, k + n]]), "wall")
    for name, b in (("in", 0), ("out", n)):
        c = np.vstack([v[b:b + n], v[b:b + n].mean(axis=0)])
        sc.add_mesh(c, np.c_[k, q, np.full(n, n)], name)
    return sc


def through(patches, n_rays=4096):
    """Part of the molecules entering a tube at one end that leaves at the other."""
    k = Kiryu(exchange(patches, n_rays))
    for end in ("in", "out"):
        k.add_pump(end, patches.select(tag=end), sticking=1.0)
    q = np.where(patches.patch_tag == patches.scene.tags["in"], 1.0, 0.0)
    q *= patches.area / (q * patches.area).sum()
    s = k.solve(q)
    assert sum(s.pumped.values()) == pytest.approx(1.0, abs=1e-12)
    return s.pumped["out"]


# transmission probability of a cylindrical tube, length / radius: Clausing's integral
# equation solved numerically (R. J. Cole, 1977)
@pytest.mark.parametrize("ratio, w", [(1, 0.67198), (5, 0.31053), (10, 0.19094)])
def test_transmission_of_a_tube(ratio, w):
    p = Patches(tube(0.05 * ratio), np.linspace(0, 0.05 * ratio, 8 * ratio + 1), 4, axis=Z)
    assert through(p) == pytest.approx(w, rel=4e-3)


@pytest.fixture(scope="module")
def pipe():
    p = Patches(tube(1.0), np.linspace(0, 1.0, 41), 4, axis=Z)
    return p, exchange(p, 2048)


def test_strips_cover_the_wall_and_points_lie_on_them(pipe):
    p, _ = pipe
    assert p.strip_area.sum() == pytest.approx(p.tri_area.sum(), rel=1e-12)
    rng = np.random.default_rng(1)
    i = rng.integers(0, len(p.strip_tri), 5000)
    x, t, bary = p.points(i, rng.random(5000), rng.random(5000))
    assert np.allclose(np.einsum("ij,ij->i", x - p.corners[t, 0], p.normal[t]), 0, atol=1e-12)
    j = p.find(p.object[t], t - p.offset[p.object[t]], bary[:, 1], bary[:, 2])
    assert np.mean(j == p.strip_patch[i]) > 0.999


def test_uniform_points_on_a_triangle():
    p = Patches(tube(1.0), np.linspace(0, 1.0, 2), 1, axis=Z)
    t = np.nonzero(p.tag[p.strip_tri] == p.scene.tags["wall"])[0][0]
    u = (np.arange(200) + 0.5) / 200
    x, y = (a.ravel() for a in np.meshgrid(u, u))
    q, tri, _ = p.points(np.full(x.size, t), x, y)
    c = p.corners[tri[0]]
    assert np.allclose(q.mean(axis=0), c.mean(axis=0), atol=1e-4)
    var = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0        # of the uniform triangle
    assert np.allclose(q.T @ q / len(q), c.T @ var @ c, atol=2e-4)


def test_a_closed_chamber_is_at_one_pressure(pipe):
    p, e = pipe
    assert e.lost == 0
    assert abs(e.G - e.G.T).max() < 1e-15
    k = Kiryu(e)
    k.add_pump("p", p.select(tag="out"), speed={"CO": 1e-9})
    q = np.zeros(len(p))
    q[3] = 1e10
    s = k.solve(q, "CO")
    want = q.sum() * K_BOLTZMANN * 293.15 / 1e-9                    # Q / S
    assert np.allclose(s.pressure, want, rtol=1e-6)
    v = view(p, [[0, 0, 0.5], [0.03, 0.02, 0.1]], 512)
    assert np.allclose(s.pressure_at(v), want, rtol=1e-6)
    assert s.throughput("p") == pytest.approx(s.throughput(), rel=1e-9)
    with pytest.warns(UserWarning, match="end on a wall"):
        view(p, [[0, 0, 2.0]], 512)
    with pytest.raises(ValueError, match="nothing pumps"):
        k.solve(q, "CH4")


def test_pressure_rise_and_the_mass_of_the_gas(pipe):
    """In the middle, the flow resistance per length is that between tubes of 10 and
    20 radii (transmission 0.19094 and 0.10926): 4.4% above that of an infinite tube."""
    p, e = pipe
    k = Kiryu(e)
    k.add_pump("p", p.select(tag="out"), speed={"H2": 0.05, "CO": 0.05})
    q = np.where(p.patch_tag == p.scene.tags["in"], p.area, 0) * 1e18
    z = np.linspace(0.3, 0.7, 9)
    v = view(p, np.c_[0 * z, 0 * z, z], 4096)
    slope = {}
    for g in ("H2", "CO"):
        s = k.solve(q, g)
        slope[g] = -np.polyfit(z, s.pressure_at(v), 1)[0]
        c = math.pi * 0.05**2 * mean_speed(g) / 4 * 0.5 / (1 / 0.10926 - 1 / 0.19094)
        assert slope[g] == pytest.approx(s.throughput() / c, rel=0.02)
        assert s.pressure[p.patch_tag == p.scene.tags["out"]] == \
            pytest.approx(s.throughput() / 0.05, rel=1e-3)
    assert slope["CO"] / slope["H2"] == pytest.approx(math.sqrt(28.010 / 2.016), rel=1e-6)


def test_direct_and_iterative_solutions_agree():
    p = Patches(tube(1.0), np.linspace(0, 1.0, 321), 8, axis=Z)     # more than 2500 patches
    e = exchange(p, 256)
    k = Kiryu(e)
    k.add_pump("p", p.select(s=(0.5, 0.6), angle=(-30, 30), tag="wall"), sticking=0.3)
    q = p.area * (p.s < 0.2)
    s = k.solve(q)
    assert len(p) > 2500
    c, _ = k.capture("CO")
    x = np.linalg.solve(np.diag(e.area) - e.G.toarray() * (1 - c), e.G @ (q / e.area))
    assert np.allclose(s.rate, x, rtol=1e-7)


def test_response_serves_every_source(pipe):
    p, ex = pipe
    k = Kiryu(ex)
    k.add_pump("p", p.select(tag="out"), speed={"CO": 0.05})
    v = view(p, [[0, 0, 0.2], [0.01, 0, 0.7]], 512)
    r = k.response(v, "CO")
    assert r.shape == (2, len(p))
    rng = np.random.default_rng(1)
    for _ in range(2):
        q = rng.random(len(p)) * (ex.area > 0) * 1e15
        assert r @ q == pytest.approx(k.solve(q, "CO").pressure_at(v), rel=1e-6)
    with pytest.raises(ValueError):
        k.response(v, "H2")


def test_pumps_are_checked(pipe):
    p, e = pipe
    k = Kiryu(e)
    with pytest.raises(ValueError, match="too small"):
        k.add_pump("p", p.select(tag="out"), speed={"H2": 10.0})
    with pytest.raises(ValueError, match="no surface"):
        k.add_pump("p", p.select(s=(5, 6)), sticking=0.1)
    k.add_pump("a", p.select(tag="out"), sticking=0.7)
    k.add_pump("b", p.select(tag="out"), sticking=0.7)
    with pytest.raises(ValueError, match="overlap"):
        k.solve(np.ones(len(p)))


@pytest.fixture(scope="module")
def chamber():
    """A pipe with a side chamber, through bends, lit by the beam."""
    t = ring_table(n=8, straight=1.0, length=1.0)
    side = racetrack(0.02, 0.01, center=(0.035, 0.0))
    small = racetrack(0.01, 0.005, center=(0.01, 0.0))              # inside the pipe
    b = WallBuilder().pipe(1.0, 4.0, circle(0.03)).side_chamber(
        "side", [(2.2, small), (2.25, side), (2.75, side), (2.8, small)])
    sc = b.build().to_scene(t)
    src, _ = build_sources(t)
    return t, src, sc, direct_light(src, t, sc, current=0.5, select=(src.s > 1) & (src.s < 3))


def test_light_to_gas_to_pressure(chamber):
    t, src, sc, light = chamber
    close_ends(sc)
    lo, hi = 1.0, 4.0
    p = Patches(sc, np.linspace(lo, hi, 101), 8)
    n = photons_on(p, light, src, t, 10.0)
    assert n.sum() == pytest.approx(light.above(10.0)[1].sum(), rel=1e-9)
    d = dose(p, n, 3600.0)
    cells = np.unique(p.cell, return_index=True)[1]
    assert (d[cells] * np.diff(p.s_edges)[p.cell[cells]]).sum() == pytest.approx(n.sum() * 3600)
    q = psd(p, n, {"CO": Yield(1e-3, 0.0)}, 10.0, light.current)
    assert q["CO"].sum() == pytest.approx(1e-3 * n.sum())
    both = psd(p, n, {"wall": YIELDS["copper"], "default": YIELDS["aluminium"]}, 10.0, 0.5)
    alone = psd(p, n, YIELDS["copper"], 10.0, 0.5)
    assert set(both) == {"H2", "CO", "CO2", "CH4"}
    assert np.allclose(both["H2"], alone["H2"])
    e = exchange(p, 1024)
    assert e.lost < 1e-6
    k = Kiryu(e)
    k.add_pump("p", p.select(s=(lo + 0.1, lo + 0.3), angle=(60, 120)), speed={"CO": 0.05})
    s = k.solve(q["CO"] + outgassing(e, 1e-9), "CO")
    assert s.pumped["p"] == pytest.approx(s.source.sum(), rel=1e-8)
    z = np.linspace(lo + 0.2, hi - 0.2, 12)
    at = s.pressure_at(view(p, on_orbit(t, z), 1024))
    wall = np.array([np.average(s.pressure[m], weights=p.area[m])
                     for m in (abs(p.s - x) < 0.05 for x in z)])
    assert np.allclose(at, wall, rtol=0.05)
    assert at[-1] > at[0]                                           # away from the pump
    b = beam_pressure(t, p, {"CO": s}, z, n_rays=1024)
    assert b.pressure["CO"] == pytest.approx(at) and b.orbit.shape == (12, 2)


def test_chambers_have_their_own_ends_and_dose():
    t = ring_table(n=8, straight=1.0, length=1.0)
    w = WallBuilder().pipe(0.1, 0.9, circle(0.03)).build()
    sc = Scene()
    w.to_scene(t, scene=sc)
    v = WallBuilder().pipe(4.2, 4.8, circle(0.03)).build()
    v.to_scene(t, scene=sc)
    ch = [[0] + close_ends(sc, objects=[0]), [1] + close_ends(sc, objects=[1])]
    p = Patches(sc, np.linspace(0, 5, 51), 4, chambers=ch)
    e = exchange(p, 512)
    assert e.lost == 0
    first = p.chamber[p.patch_object] == 0
    assert abs(e.G[first][:, ~first]).sum() == 0
    d = dose(p, np.where(first, 1.0, 0.0), 1.0)
    assert np.all(d[~first] == 0) and np.all(d[first] > 0)
    with pytest.raises(ValueError, match="every object"):
        Patches(sc, [0, 5], 4, chambers=[[0]])


def test_yield():
    y = Yield(1e-2, 0.5, 1e20, 1e-5)
    assert np.allclose(y([0, 1e20, 1e22, 1e30]), [1e-2, 1e-2, 1e-3, 1e-5])


def test_wall_map(pipe):
    pytest.importorskip("matplotlib").use("Agg")
    from shinku.kiryu.plots import plot_wall_map

    p, _ = pipe
    ax = plot_wall_map(p, p.s, unit="mbar")
    q = ax.collections[0].get_array()
    assert q.shape == (4, 40)
    want = np.tile(0.01 * (np.arange(40) + 0.5) / 40, (4, 1))
    assert np.allclose(np.asarray(q), want, rtol=1e-9)
