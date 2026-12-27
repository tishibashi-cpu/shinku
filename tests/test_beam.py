"""Tests of the beam matrices and of the direct light of a beam."""

import dataclasses
import math
import os
from pathlib import Path

import numpy as np
import pytest

from shinku.kosen import sources as S
from shinku.kosen.beam import Beam
from shinku.kosen.direct import direct_light, gaussian_points
from shinku.kosen.sources import build_sources, power_per_length
from shinku.kosen.wall import Wall
from test_sources import _table

ROOT = Path(__file__).resolve().parents[1]
needs_sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SHINKU_SAD not set")


def _beam(n, sx=0.0, sxp=0.0, sy=0.0, syp=0.0):
    sig = np.zeros((n, 5, 5))
    sig[:, 0, 0], sig[:, 1, 1], sig[:, 2, 2], sig[:, 3, 3] = sx**2, sxp**2, sy**2, syp**2
    return Beam(sigma5=sig, emittances=np.zeros(3), sad_emittances=np.zeros(3), sigma_delta=0.0)


def _far_wall(x0=30.0, size=10.0):
    # plane X = x0 across the line (SAD frame with all angles 0: s = +X)
    c = np.array([[x0, -size, -size], [x0, size, -size], [x0, size, size], [x0, -size, size]])
    return Wall(c, np.array([[0, 1, 2], [0, 2, 3]]))


def test_gaussian_points():
    z = gaussian_points(0, 20000)
    assert np.abs(z.mean(axis=0)).max() < 0.01
    assert np.abs(np.cov(z.T) - np.eye(4)).max() < 0.02
    assert np.array_equal(gaussian_points(100, 5), gaussian_points(0, 105)[100:])


def test_quadrupole_light_comes_from_the_beam_size():
    k1, length, sx, sy = 0.5, 1.0, 1e-3, 5e-4
    t = _table([("QUAD", {"L": length, "K1": k1 * length})])
    t.geometry[:, 0] = t.s
    src, _ = build_sources(t)
    assert src.energy_loss() == 0.0 and len(src.s) > 0   # slices kept with g = 0
    wall = _far_wall()
    assert len(direct_light(src, t, wall)) == 0
    hits = direct_light(src, t, wall, beam=_beam(len(src.s), sx=sx, sy=sy), n_beam=64)
    # <g^2> = k1^2 <x^2 + y^2> for particles at rest in x', y'
    exact = power_per_length(t.gamma, k1**2 * (sx**2 + sy**2)) * length
    assert hits.power.sum() + hits.lost_power == pytest.approx(exact, rel=0.01)


def test_beam_divergence_widens_the_light():
    L, th = 2.0, 0.05
    t = _table([("BEND", {"L": L, "ANGLE": th}), ("DRIFT", {"L": 20.0})])
    src, _ = build_sources(t)
    sy, syp = 2e-4, 1e-4
    # flat wall 10 m behind the bend, across the exit direction
    n = np.array([math.cos(th), math.sin(th), 0.0])
    q = np.array([math.sin(th) * L / th, (1 - math.cos(th)) * L / th, 0.0]) + 10.0 * n
    a = np.cross([0, 0, 1.0], n)
    c = [q + 5.0 * (u * a + v * np.array([0, 0, 1.0])) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    wall = Wall(np.array(c), np.array([[0, 1, 2], [0, 2, 3]]))
    h0 = direct_light(src, t, wall)
    b = _beam(len(src.s), sy=sy, syp=syp)
    r = -0.6                                     # correlation of y and y'
    b.sigma5[:, 2, 3] = b.sigma5[:, 3, 2] = r * sy * syp
    h1 = direct_light(src, t, wall, beam=b, beam_nodes=7)
    # the field of a bend is uniform: power and photons change only by the
    # angle of the particles to the field (order y'^2)
    assert h1.power.sum() == pytest.approx(h0.power.sum(), rel=1e-6)
    assert h1.photons.sum() == pytest.approx(h0.photons.sum(), rel=1e-6)
    pos, _, _ = S.global_sources(src, t)
    dist = np.linalg.norm(h1.point - pos[h1.source], axis=1)
    var0 = np.average(h0.point[:, 2] ** 2, weights=h0.power)
    var1 = np.average(h1.point[:, 2] ** 2, weights=h1.power)
    w = h1.power
    added = sy**2 + 2 * np.average(dist, weights=w) * r * sy * syp \
        + np.average(dist**2, weights=w) * syp**2
    # the quadrature is exact for the second moments
    assert var1 - var0 == pytest.approx(added, rel=1e-4)
    # the lattice of beam_rays rays: the same power, moments nearly
    for m in (1, 8):
        h2 = direct_light(src, t, wall, beam=b, beam_rays=m)
        assert len(h2) == m * len(h0)
        assert h2.power.sum() == pytest.approx(h1.power.sum(), rel=1e-9)
        assert h2.photons.sum() == pytest.approx(h1.photons.sum(), rel=1e-9)
        mean = np.average(h2.point[:, 2], weights=h2.power)
        assert abs(mean) < 0.01 * math.sqrt(added)
        var2 = np.average(h2.point[:, 2] ** 2, weights=h2.power)
        assert var2 - var0 == pytest.approx(added, rel=0.02)
    with pytest.raises(ValueError):
        direct_light(src, t, wall, beam=b, beam_rays=0)


def test_beam_quadrature_on_an_edge():
    # a wall that starts 0.5 mm above the orbit plane: the light is cut at an
    # edge, where the deterministic quadrature must agree with particles
    L, th = 2.0, 0.05
    t = _table([("BEND", {"L": L, "ANGLE": th}), ("DRIFT", {"L": 20.0})])
    src, _ = build_sources(t)
    n = np.array([math.cos(th), math.sin(th), 0.0])
    q = np.array([math.sin(th) * L / th, (1 - math.cos(th)) * L / th, 0.0]) + 10.0 * n
    a, ez = np.cross([0, 0, 1.0], n), np.array([0, 0, 1.0])
    c = [q + 5.0 * u * a + v * ez for u, v in ((-1, 5e-4), (1, 5e-4), (1, 5.0), (-1, 5.0))]
    wall = Wall(np.array(c), np.array([[0, 1, 2], [0, 2, 3]]))
    sy, syp = 2e-4, 1e-4
    b = _beam(len(src.s), sy=sy, syp=syp)
    b.sigma5[:, 2, 3] = b.sigma5[:, 3, 2] = -0.6 * sy * syp
    det = direct_light(src, t, wall, beam=b).power.sum()
    assert direct_light(src, t, wall, beam=b, seed=7).power.sum() == det
    part = direct_light(src, t, wall, beam=b, beam_ratio=-1.0, n_beam=256).power.sum()
    assert det == pytest.approx(part, rel=0.005)
    full = direct_light(src, t, wall, beam=b, beam_nodes=7).power.sum()
    assert det == pytest.approx(full, rel=0.005)
    assert det > 1.2 * direct_light(src, t, wall).power.sum()


def _track(el, lab, delta, length, n=200):
    st = np.array(el.to_frame(*lab))
    for _ in range(n):
        st = S._rk4(el, st, delta, length / n)
    return np.array(el.from_frame(*st))


def _jacobian(el, src, a, c):
    """Linear map (x, x', y, y', delta) from source a to source c."""
    lab = np.array([src.x[a], src.xp[a], src.y[a], src.yp[a]])
    length = src.s[c] - src.s[a]
    jac = np.eye(5)
    for j, eps in enumerate((1e-7, 1e-8, 1e-7, 1e-8, 1e-6)):
        side = []
        for sign in (1, -1):
            v, d = lab.copy(), src.delta[a]
            if j < 4:
                v[j] += sign * eps
            else:
                d += sign * eps
            side.append(_track(el, v, d, length))
        jac[:4, j] = (side[0] - side[1]) / (2 * eps)
    return jac


@needs_sad
def test_beam_matrices_follow_the_linear_optics():
    from shinku.kosen.beam import beam_sigma
    from shinku.sad.export import export_lattice
    lat = (ROOT / "examples/test_ring/test_ring_sol.sad").read_text()
    table = export_lattice(lat, use="RING")
    src, _ = build_sources(table)
    beam = beam_sigma(lat, src, table, use="RING", emittances=(None, 1e-11, None))
    assert beam.emittances[1] == 1e-11
    assert np.allclose(beam.sigma5[:, 4, 4], beam.sigma_delta**2, rtol=1e-3)
    make = S._ElementFactory(table)
    # quadrupoles, a sextupole, a skew multipole, a drift in the solenoid
    for name in ("QF", "QDT", "SF", "MS", "DS", "MQS"):
        i = table.name.index(name)
        k = np.nonzero(src.element == i)[0]
        a, c = k[0], k[-1]
        jac = _jacobian(make(i), src, a, c)
        pred, got = jac @ beam.sigma5[a] @ jac.T, beam.sigma5[c]
        scale = np.sqrt(np.outer(np.diag(got), np.diag(got)))
        assert (np.abs(pred - got) / scale).max() < 1e-5, name


def test_displaced_rays_carry_the_light_of_the_particles_that_arrive_there():
    """In a quadrupole the particles far from the axis emit more, and they are
    the ones that arrive far from the centre: compared with random particles."""
    from shinku.kosen.direct import _beam_rays
    rng = np.random.default_rng(3)
    chol = np.diag([1e-3, 6e-5, 1e-4, 1.5e-5]) @ np.linalg.cholesky(
        np.array([[1, .9, .1, 0], [.9, 1, 0, .1], [.1, 0, 1, .5], [0, .1, .5, 1]]))
    g0 = np.array([0.02, -0.01, 0.0])
    dg = np.array([[6.0, 0, 0.5, 0], [0.3, 0, -8.0, 0], [0, 0, 0, 0]]) @ chol
    L = 2.0
    zz = rng.standard_normal((400_000, 2))
    axes = np.eye(3)[None]
    _, _, ratio = _beam_rays(np.zeros((1, 3)), np.array([[0.0, 0, 1]]), np.array([L]),
                               (chol @ chol.T)[None], axes, 1.0, zz,
                               (chol[None], g0[None], dg[None]))
    assert ratio.mean() == pytest.approx(1, abs=2e-3)
    u = rng.standard_normal((400_000, 4))
    z = u @ chol.T
    g2 = np.sum((g0 + u @ dg.T) ** 2, axis=1)
    dx = z[:, 0] + L * z[:, 1]
    # the same displacement of the quadrature rays, from E[z | D]
    V = np.array([1, L, 0, 0])
    S = chol @ chol.T
    M = np.array([[1, L, 0, 0], [0, 0, 1, L]]) @ S @ np.array([[1, L, 0, 0], [0, 0, 1, L]]).T
    w, e = np.linalg.eigh(M)
    qx = (zz @ (e * np.sqrt(w)).T)[:, 0]
    sig = math.sqrt(V @ S @ V)
    for lo, hi in ((-9, -2), (-2, 0), (0, 2), (2, 9)):
        got = ratio[(qx > lo * sig) & (qx <= hi * sig)].mean()
        ref = g2[(dx > lo * sig) & (dx <= hi * sig)].mean() / g2.mean()
        assert got == pytest.approx(ref, rel=0.01), (lo, hi)
    assert ratio[qx > 2 * sig].mean() > 1.3       # not a small effect


@needs_sad
def test_beam_without_radiation_in_the_closed_orbit():
    """radiation=False uses the closed orbit without the energy sawtooth (a small
    change in this small ring) and still finds the equilibrium emittances."""
    from shinku.kosen.beam import beam_sigma
    from shinku.sad import run_sad
    from shinku.sad.export import export_lattice
    lat = (ROOT / "examples/test_ring/test_ring.sad").read_text()
    table = export_lattice(lat, use="RING", radiation=False)
    src, _ = build_sources(table)
    k = np.nonzero(src.element == table.name.index("QF"))[0][0]
    one = dataclasses.replace(src, **{f.name: getattr(src, f.name)[k:k + 1]
                                      for f in dataclasses.fields(src)
                                      if isinstance(getattr(src, f.name), np.ndarray)})
    off = beam_sigma(lat, one, table, use="RING", radiation=False)
    on = beam_sigma(lat, one, table, use="RING")
    pos = src.element[k] + 1 + (src.s[k] - table.s[src.element[k]]) / table.param["L"][src.element[k]]
    res = run_sad(lat + f"\nFFS USE=RING;\nCELL; CALC;\n"
                  f'Print["RES bx ", Twiss["BX", {pos:.12g}]];\nend;\nSTOP;\n')
    beta = res.floats("bx")[0]
    s5 = off.sigma5[0]
    betatron = s5[0, 0] - s5[0, 4]**2 / s5[4, 4]
    assert betatron / off.emittances[0] == pytest.approx(beta, rel=5e-3)
    assert not np.array_equal(on.sigma5, off.sigma5)
    assert off.sad_emittances[0] > 0


def test_incomplete_answers_of_sad_are_refused():
    from shinku.sad.runner import SadError, SadResult

    r = SadResult.__new__(SadResult)
    r.values, r.log = {}, "SAD stopped"
    with pytest.raises(SadError, match="did not report 'gamma'"):
        r.floats("gamma")
