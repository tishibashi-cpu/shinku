"""Temperatures of heated parts, compared with exact solutions."""

import math
import warnings

import numpy as np
import pytest

from shinku.kosen.builder import (
    WallBuilder,
    check_shape,
    circle,
    cut,
    ellipse,
    inset,
    polygon,
    racetrack,
    rectangle,
)
from shinku.kosen.direct import direct_light
from shinku.kosen.heat import HeatModel, thin_shell, wall_load
from shinku.kosen.sources import build_sources
from shinku.kosen.water import conductivity, viscosity, water_film
from test_sources import _table


def test_layers_contact_and_film():
    """One-dimensional: every resistance in series is exact."""
    m = HeatModel("box", cell=1e-3)
    m.add("a", 390, (0, 2e-3), (0, 0.01), (0, 0.02)).add("b", 16, (2e-3, 7e-3), (0, 0.01), (0, 0.02))
    m.contact("a", "b", 2e4).cool(8000, 0, 7e-3, temperature=5.0).heat_area(3.0, 0, 0.0)
    r = m.solve()
    q = 3.0 / 2e-4
    top = 5 + q * (2e-3 / 390 + 1 / 2e4 + 5e-3 / 16 + 1 / 8000)
    hot = r.peak("a", surface=True)
    assert hot.T == pytest.approx(top, rel=1e-9) and hot.position[0] == 0
    assert r.peak().part == "a" and r.peak().T == pytest.approx(
        top - q * r.centers[0][0] / 390, rel=1e-9)
    c = r.centers[0]
    b = 5 + q * ((7e-3 - c) / 16 + 1 / 8000)
    assert np.allclose(r.T[c > 2e-3], b[c > 2e-3][:, None, None], rtol=1e-9)
    assert r.at([(6.9e-3, 1e-3, 1e-3), (8e-3, 0, 0)])[0] == pytest.approx(b[-1], rel=1e-9)
    assert abs(r.balance) < 1e-12 and abs(r.grid_change) < q * 1e-3 / 390
    assert r.power == {"a": pytest.approx(3.0), "b": 0}
    assert "3 W absorbed" in str(r)


def test_cylinder_wall():
    """Radial flow through a pipe wall with water outside."""
    m = HeatModel("cylinder", cell=(1e-3, 0.3, 5e-3))
    m.add("pipe", 200, (0.02, 0.03), (0, 2 * math.pi), (0, 0.1))
    m.heat_area(100, 0, 0.02).cool(5000, 0, 0.03)
    q = 100 / (2 * math.pi * 0.1)
    assert m.solve().peak(surface=True).T == pytest.approx(
        q * (math.log(1.5) / 200 + 1 / (5000 * 0.03)), rel=1e-9)


def test_heated_strip():
    """A strip on a thick plate: Fourier series, two-dimensional."""
    w, d, a, k = 0.03, 0.02, 1e-3, 320.0
    n = np.arange(1, 200001) * math.pi / w
    top = (a * d + 2 / w * np.sum(np.sin(n * a) / n**2 * np.tanh(n * d)) * 1.0 * w / 1.0) / w
    m = HeatModel("box", cell=1e-3, growth=0.1)
    m.add("plate", k, (0, w), (0, d), (0, 1e-3)).refine(0, (0, a), 2e-5).refine(1, 0, 2e-5)
    m.heat_area(5.0, 1, 0.0, a=(0, a)).cool(math.inf, 1, d)
    r = m.solve()
    q = 5.0 / (a * 1e-3)
    assert r.peak(surface=True).T == pytest.approx(q / k * top, rel=2e-3)
    assert abs(r.grid_change) < 0.01 * r.peak().T


def test_thin_shell_against_cylinder():
    """The step of a pipe, heated on a part of its edge."""
    radius, t, length, k = 0.012, 0.4e-3, 0.01, 320.0
    phi = np.linspace(-0.3, 0.3, 20001)
    p = np.exp(-0.5 * (phi / 0.1)**2)
    p *= 2.0 / p.sum()
    s = thin_shell(phi, p, radius, t, length, k)

    def edge(shift=0.0):                 # the heat, spread over the thickness
        r = radius + t * (np.arange(-3.5, 4) / 8)
        return np.stack([np.repeat(r, len(phi)), np.tile(phi + shift, 8), np.zeros(8 * len(phi))],
                        axis=1), np.tile(p, 8) / 8

    assert s.power == pytest.approx(2.0) and s.peak > 3 * s.even
    assert s.T(length).max() == pytest.approx(0, abs=1e-9)
    assert s.T().mean() == pytest.approx(s.even)
    m = HeatModel("cylinder", cell=(1e-4, 0.1, 5e-4), mirror=1)
    m.add("step", k, (radius - t / 2, radius + t / 2), (0, math.pi), (0, length))
    m.refine(1, 0, 0.01).refine(2, 0, 2e-5).cool(math.inf, 2, length)
    m.heat(*edge())
    r = m.solve(check=False)
    assert r.heat_in == pytest.approx(2.0) and r.missed == 0
    # the shell is thin compared with the heated length
    assert np.nanmax(r.T[:, 0, 0]) == pytest.approx(s.T(r.centers[2][0]).max(), rel=0.01)
    # the whole circle, starting at another angle, gives the same
    f = HeatModel("cylinder", cell=(1e-4, 0.1, 5e-4))
    f.add("step", k, (radius - t / 2, radius + t / 2), (-math.pi, math.pi), (0, length))
    f.refine(1, 0, 0.01).refine(2, 0, 2e-5).cool(math.inf, 2, length)
    f.heat(*edge(2 * math.pi))
    assert f.solve(check=False).peak().T == pytest.approx(r.peak().T, rel=1e-3)
    # heat flows across the ends of phi
    g = HeatModel("cylinder", cell=(1e-4, 0.1, 5e-4))
    g.add("step", k, (radius - t / 2, radius + t / 2), (0, 2 * math.pi), (0, length))
    g.refine(1, 0, 0.01).refine(1, 2 * math.pi, 0.01).refine(2, 0, 2e-5).cool(math.inf, 2, length)
    g.heat(*edge())
    assert g.solve(check=False).peak().T == pytest.approx(r.peak().T, rel=1e-3)


def step_model(**kw):
    """A gasket that stands 0.2 mm out between two flanges; depth along z."""
    m = HeatModel("box", cell=2e-3, **kw)
    lo = 0 if kw else -0.02
    m.add("up", 320, (-0.02, 0), (lo, 0.02), (2e-4, 0.01))
    m.add("gasket", 390, (0, 1e-3), (lo, 0.02), (0, 0.01))
    m.add("down", 320, (1e-3, 0.02), (lo, 0.02), (2e-4, 0.01))
    m.contact("up", "gasket", 3e4).contact("gasket", "down", 3e4)
    m.refine(0, (0, 1e-3), 2e-4).refine(2, (0, 2e-4), 5e-5).refine(1, 0, 5e-4)
    return m.channel(9000, (0.01, 0.015), (lo, 0.02), (4e-3, 8e-3), name="water")


def test_points_go_to_the_right_faces():
    m = step_model()
    pts = [(1e-9, 0, 1e-4), (-1e-9, 0, 5e-5), (5e-4, 0, 1e-9),      # face, face, top of the gasket
           (-1e-3, 0, 2.02e-4), (5e-3, 1e-3, 1.95e-4),               # up, down
           (1e-3 + 1e-9, 0, 1e-4),                                    # back of the gasket
           (0.5, 0, 0), (5e-3, 0, 1e-4)]                              # outside; in the vacuum
    with pytest.warns(UserWarning, match="on no free face"):
        r = m.heat(pts, 2.0 ** np.arange(8)).solve(check=False)
    assert r.power == {"up": 8, "gasket": 1 + 2 + 4 + 32, "down": 16}
    assert (r.outside, r.missed, r.heat_in) == (64, 128, 63)
    assert r.heat_out["water"] == pytest.approx(63, rel=1e-7)
    # a point a little beyond the edge of a face still finds it
    r = step_model().heat([(-3e-6, 0, -3e-6)], 1.0).solve(check=False)
    assert r.power["gasket"] == 1


def test_mirror_plane():
    pts = np.array([(5e-4, y, 0) for y in np.linspace(-3e-3, 3e-3, 601)])
    a = step_model().heat(pts, 0.01).solve(check=False)
    b = step_model(mirror=1).heat(pts, 0.01).solve(check=False)
    assert b.heat_in == pytest.approx(a.heat_in) and b.power == pytest.approx(a.power)
    assert b.heat_out["water"] == pytest.approx(6.01, rel=1e-6)
    assert b.peak("gasket").T == pytest.approx(a.peak("gasket").T, rel=1e-3)
    assert b.T.size < 0.6 * a.T.size


def test_solver_without_pyamg(monkeypatch):
    m = step_model().heat([(5e-4, 0, 0)], 1.0)
    a = m.solve(scale=0.7, check=False)
    assert np.isfinite(a.T).sum() > 5000
    monkeypatch.setitem(__import__("sys").modules, "pyamg", None)
    b = m.solve(scale=0.7, check=False)
    assert np.allclose(a.T, b.T, rtol=1e-5, equal_nan=True) and abs(b.balance) < 1e-6


def test_refused_models():
    def plate(**kw):
        return HeatModel(**kw).add("a", 1, (0, 1), (0, 1), (0, 1))
    with pytest.raises(ValueError, match="nothing is cooled"):
        plate(cell=0.5).solve()
    with pytest.raises(ValueError, match="no way for the heat from b"):
        plate(cell=0.5).add("b", 1, (2, 3), (0, 1), (0, 1)).cool(1, 0, 0).solve()
    with pytest.raises(ValueError, match="no free face to cool"):
        plate(cell=0.5).cool(1, 0, 0.4).solve()
    with pytest.raises(ValueError, match="cooled twice"):
        plate(cell=0.5).cool(1, 0, 0).cool(1, 0, 0, b=(0, 0.5)).solve()
    with pytest.raises(ValueError, match="do not exist"):
        plate(cell=0.5).cool(1, 0, 0).contact("a", "c", 1).solve()
    with pytest.raises(ValueError, match="positive half"):
        HeatModel(mirror=0).add("a", 1, (-1, 1), (0, 1), (0, 1))
    with pytest.raises(ValueError):
        HeatModel("cylinder")


def test_water():
    # values for checking programs in IAPWS SR6-08, at 298.15 K
    assert viscosity(25) == pytest.approx(889.996774e-6, rel=1e-8)
    assert conductivity(25) == pytest.approx(0.606502308, rel=1e-8)
    w = water_film(6, 0.008)
    assert w.velocity == pytest.approx(1e-4 / (math.pi * 16e-6))
    f = (1.8 * math.log10(w.reynolds) - 1.5)**-2
    pr = viscosity(30) * 4180 / conductivity(30)
    assert w.nusselt == pytest.approx(f / 8 * w.reynolds * pr
                                      / (1 + 12.7 * math.sqrt(f / 8) * (pr**(2 / 3) - 1)))
    assert w.rise_per_watt == pytest.approx(1 / (1e-4 * 995.6 * 4180))
    for size, nu in (((0.01,), 3.66), ((0.01, 0.01), 2.98), ((0.1, 1e-4), 7.54)):
        with pytest.warns(UserWarning, match="uncertain"):
            assert water_film(0.1, *size).nusselt == pytest.approx(nu, rel=5e-3)


def test_inset():
    th = np.linspace(0, 2 * math.pi, 721)
    d = 2e-4
    for shp, ref in [(circle(0.03), circle(0.03 - d)),
                     (rectangle(0.05, 0.02), rectangle(0.05 - d, 0.02 - d)),
                     (racetrack(0.05, 0.02), racetrack(0.05 - d, 0.02 - d)),
                     (racetrack(0.02, 0.05), racetrack(0.02 - d, 0.05 - d)),
                     (rectangle(0.05, 0.02, corner=0.004),
                      rectangle(0.05 - d, 0.02 - d, corner=0.004 - d))]:
        q = inset(shp, d)
        assert check_shape(q) == []
        assert np.allclose(q.radius(th), ref.radius(th), atol=1e-9)
    # a half outline with an arc and corners, an ellipse, corners that vanish
    keyhole = polygon([(0.06, -0.005), (0.06, 0.005), (0.03, 0.005), (0.03, 0.02), (-0.03, 0.02),
                       (-0.03, -0.02), (0.03, -0.02), (0.03, -0.005)])
    e = 1e-3
    want = polygon([(0.059, -0.004), (0.059, 0.004), (0.029, 0.004), (0.029, 0.019),
                    (-0.029, 0.019), (-0.029, -0.019), (0.029, -0.019), (0.029, -0.004)])
    assert np.allclose(inset(keyhole, e).radius(th), want.radius(th), atol=1e-9)
    p = inset(ellipse(0.04, 0.02), e).outline()
    t = np.linspace(0, 2 * math.pi, 20001)
    far = [np.hypot(x - 0.04 * np.cos(t), y - 0.02 * np.sin(t)).min() for x, y in p]
    assert np.allclose(far, e, atol=5e-5)
    c = inset(cut(circle(0.03), x_max=0.02), e)
    assert c.radius(np.array([0.0]))[0] == pytest.approx(0.019, abs=1e-6)
    assert c.radius(np.array([math.pi]))[0] == pytest.approx(0.029, abs=3e-5)
    bevel = polygon([(0.03, 0.0199), (0.0299, 0.02), (-0.03, 0.02), (-0.03, -0.02), (0.03, -0.02)])
    assert len(inset(bevel, 2e-3).verts) == 4
    with pytest.raises(ValueError):
        inset(circle(1e-4), d)
    with pytest.raises(ValueError, match="nothing is left"):
        inset(rectangle(0.05, 1e-4), d)


def test_light_of_a_bend_on_a_gasket():
    """From the bend to the temperature: a gasket stands h into a flat chamber
    in the straight behind a bend. The light it takes is that of the arc
    whose tangents end on it."""
    rho, angle, d, h, thick, at = 40.0, 0.05, 0.03, 2e-4, 1e-3, 1.5
    table = _table([("BEND", {"L": rho * angle, "ANGLE": angle}), ("DRIFT", {"L": 3.0})])
    # geometry: (X, Y, Z, chi1, ...) of a bend towards -x and the straight behind it
    x1, y1 = rho * math.sin(angle), rho * (1 - math.cos(angle))
    table.geometry[1, :4] = x1, y1, 0, angle
    table.geometry[2, :4] = x1 + 3 * math.cos(angle), y1 + 3 * math.sin(angle), 0, angle
    box = rectangle(d, 0.02)
    s0 = rho * angle + at
    b = WallBuilder("-y").pipe(0, rho * angle + 3, box)
    b.modify(s0, s0 + thick, lambda q: inset(q, h))
    scene = b.build().to_scene(table, s_range=(1.0, rho * angle + 3))
    src, _ = build_sources(table)

    def phi(length, x):       # angle of the tangent that is x beside the orbit after length
        f = np.linspace(0, 0.05, 200001)
        return np.interp(x, -rho * (1 - np.cos(f)) + (length + rho * np.sin(f)) * np.tan(f), f)

    per_rad = src.energy_loss() / angle                # [W/A/rad]
    face = per_rad * (phi(at, d) - phi(at, d - h))
    top = per_rad * (phi(at, d - h) - phi(at + thick, d - h))
    hits = direct_light(src, table, scene, h_res=1e-4, select=src.s > 1.0)
    load = wall_load(hits, scene)
    near = load[(load.s > s0 - 0.01) & (load.s < s0 + 0.01) & (load.x > 0)]
    # u along the beam from the front of the gasket, v = y, w into the wall from its top
    points = np.stack([near.s - s0, near.y, near.x - (d - h)], axis=1)
    m = HeatModel("box", cell=1e-3, mirror=1)
    m.add("gasket", 390, (0, thick), (0, 0.015), (0, 0.01))
    m.add("flange", 320, (thick, 0.01), (0, 0.015), (h, 0.01)).contact("gasket", "flange", 3e4)
    m.refine(0, (0, thick), 1e-4).refine(1, 0, 1e-4).refine(2, (0, h), 5e-5)
    m.cool(9000, 0, 0.01).heat(points, near.power)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = m.solve(check=False)
    assert r.missed == 0
    # on the front face, the rays are spaced by about h_res * (angle to the wall)
    assert near.power[np.abs(near.s - s0) < 1e-9].sum() == pytest.approx(face, rel=0.015)
    assert r.power["gasket"] == pytest.approx(face + top, rel=0.015)
    assert r.heat_out["cooling 1"] == pytest.approx(r.heat_in, rel=1e-6)
    assert r.peak().part == "gasket" and r.peak().T > 0


@pytest.mark.parametrize("stalls, works", [(3, True), (9, False)])
def test_equations_when_pyamg_stalls(monkeypatch, stalls, works):
    """pyamg stalls now and then, depending on its random numbers: go on from there."""
    pyamg = pytest.importorskip("pyamg")
    from shinku.kosen.heat import _linear

    a = pyamg.gallery.poisson((80, 80), format="csr")
    b = np.random.default_rng(1).random(a.shape[0])
    build, starts = pyamg.smoothed_aggregation_solver, []

    class Solver:
        def __init__(self, a):
            self.inner = build(a)

        def solve(self, b, x0, maxiter, **kw):
            starts.append(np.abs(x0).max())
            return self.inner.solve(b, x0=x0, maxiter=1 if len(starts) <= stalls else maxiter, **kw)

    monkeypatch.setattr(pyamg, "smoothed_aggregation_solver", Solver)
    if works:
        assert np.linalg.norm(a @ _linear(a, b, 1e-9) - b) < 1e-7 * np.linalg.norm(b)
        assert len(starts) == 4 and starts[0] == 0 and min(starts[1:]) > 0
    else:
        with pytest.raises(RuntimeError, match="did not converge"):
            _linear(a, b, 1e-9)
