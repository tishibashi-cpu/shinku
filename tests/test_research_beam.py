"""Bunch, Touschek lifetime, temperatures and pressures of ``shinku.research``: known solutions,
differences and other programs."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from shinku.constants import C_LIGHT, R_E
from shinku.kagero import aperture as ap
from shinku.kagero import touschek as ts
from shinku.kagero.lifetime import Ring
from shinku.kagero.optics import Optics, ring_optics
from shinku.kiryu.patches import Patches, exchange
from shinku.kiryu.solve import Kiryu, view
from shinku.kosen.heat import HeatModel
from shinku.research.bunch import bunch_shape, damping_times, equilibrium_beam, ibs_growth, wake_strength
from shinku.research.heat import temperature_sensitivity
from shinku.research.touschek import converge, lifetime_elasticity, loss_map, with_tracked_acceptance
from shinku.research.vacuum import chamber_sensitivity
from shinku.sad.runner import run_sad, select_line
from test_kiryu import Z, tube

ROOT = Path(__file__).parents[1]
RING = ROOT / "examples" / "test_ring" / "test_ring.sad"
TUTORIAL = ROOT / "examples" / "tutorial" / "ring.sad"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def flat(bx=10.0, by=20.0, hx=2e-3, hy=1e-6, bz=8.0, gamma=7828.0, places=3):
    """The same beta functions and dispersion everywhere, with alpha = eta' = 0."""
    n = np.diag([bx**-0.5, bx**0.5, by**-0.5, by**0.5, bz**-0.5, bz**0.5])
    d = np.eye(6)
    d[0, 5] = d[4, 1] = -(hx * bx) ** 0.5
    d[2, 5] = d[4, 3] = -(hy * by) ** 0.5
    s = np.linspace(0, 80, places, endpoint=False)
    return Optics(s, np.zeros((places, 4)), np.tile(n @ d, (places, 1, 1)), 80.0, gamma)


# ---- bunch ----

def bjorken_mtingwa(bx, by, hx, hy, gamma, n, log, ex, ey, sp, sz):
    """Growth rates of the sizes in x, y and energy of Bjorken and Mtingwa, for alpha = eta' = 0."""
    hh = np.array([hx, hy]) / [ex, ey]
    lx, ly = np.zeros((3, 3)), np.zeros((3, 3))
    lx[0, 0], ly[2, 2] = bx / ex, by / ey
    lx[1, 1], ly[1, 1] = gamma**2 * hh
    lz = np.diag([0, gamma**2 / sp**2, 0.0])
    lsum = np.diag(lx + ly + lz)
    a = R_E**2 * C_LIGHT * n / (64 * np.pi**2 * gamma**4 * ex * ey * sp * sz)

    def one(part):
        q = np.diag(part)

        def f(u):
            lam = np.exp(u)
            inv = 1 / (lsum + lam)
            return lam**1.5 * np.prod(inv) ** 0.5 * (q.sum() * inv.sum() - 3 * (q * inv).sum())
        edges = [np.log(lsum.min()) - 25, *np.log(np.sort(lsum)), np.log(lsum.max()) + 25]
        return 4 * np.pi * a * log * sum(quad(f, p, q_, epsrel=1e-9, limit=400)[0]
                                         for p, q_ in zip(edges, edges[1:]))
    return np.array([one(lx), one(ly), one(lz)])


@pytest.mark.parametrize("q", [
    (10, 20, 2e-3, 1e-6, 7828, 1e10, 12, 4e-9, 4e-11, 7e-4, 6e-3),
    (5, 10, 3e-3, 1e-6, 2505, 1e10, 12, 1.2e-9, 1.2e-11, 6e-4, 6e-3)])
def test_ibs_is_that_of_bjorken_and_mtingwa(q):
    bx, by, hx, hy, gamma, n, log, ex, ey, sp, sz = q
    o = flat(bx, by, hx, hy, sz / sp, gamma)
    growth = ibs_growth(o, n, ex, ey, sz, sp, log)
    # emittances grow twice as fast as sizes
    np.testing.assert_allclose(growth, 2 * bjorken_mtingwa(*q), rtol=1e-6)
    # another bunch length than that of the modes only changes the density
    np.testing.assert_allclose(ibs_growth(o, n, ex, ey, 2 * sz, sp, log), growth / 2, rtol=1e-9)


def test_ibs_does_not_depend_on_the_axes():
    o = flat()
    c, s = np.cos(0.3), np.sin(0.3)
    turn = np.eye(6)
    turn[:2, :2] = turn[2:4, 2:4] = c * np.eye(2)
    turn[:2, 2:4], turn[2:4, :2] = s * np.eye(2), -s * np.eye(2)
    r = Optics(o.s, o.orbit, o.normal @ turn, o.circumference, o.gamma)
    v = 1e10, 4e-9, 4e-11, 6e-3, 7e-4, 12.0
    np.testing.assert_allclose(ibs_growth(r, *v), ibs_growth(o, *v), rtol=1e-9)


def test_equilibrium_beam():
    o = flat()
    tau = np.array([0.04, 0.04, 0.02])
    v = dict(e1=4e-9, e2=4e-11, sigma_z=6e-3, sigma_delta=7e-4)
    none = equilibrium_beam(o, 0, tau, **v)
    np.testing.assert_allclose(none[:4], list(v.values()), rtol=1e-12)
    r = equilibrium_beam(o, 2e11, tau, **v, log=15.0)
    assert r.e1 > 1.02 * v["e1"]
    # damping, excitation by the light and scattering balance
    for new, old, g, t in zip((r.e1, r.e2, r.sigma_delta**2), (4e-9, 4e-11, 7e-4**2), r.growth, tau):
        assert -2 / t * (new - old) + g * new == pytest.approx(0, abs=1e-5 * new / t)
    assert r.sigma_z / r.sigma_delta == pytest.approx(6e-3 / 7e-4)
    c = equilibrium_beam(o, 2e11, tau, **v, log=15.0, coupled=1.0)
    assert c.e2 / 4e-11 == pytest.approx(c.e1 / 4e-9, rel=1e-5)
    with pytest.raises(ValueError, match="coupled"):
        equilibrium_beam(o, 1e10, tau, **v, coupled=2)
    with pytest.raises(ValueError):
        equilibrium_beam(o, 1e10, -tau, **v)


@sad
def test_equilibrium_beam_against_sad():
    """The ring of the tutorials at 1 GeV, where the scattering more than doubles the emittance."""
    text = TUTORIAL.read_text().replace("MOMENTUM = 3e9", "MOMENTUM = 1e9")
    text = text.replace("VOLT=3e6", "VOLT=5e5")
    o = ring_optics(text, "RING")
    tau = damping_times(text, "RING")
    # in a ring without fields that couple, J_x + J_y + J_z = 4
    turn = o.circumference / C_LIGHT
    assert np.sum(1 / tau) == pytest.approx(4 * o.ring["energy_loss"] / 1e9 / 2 / turn, rel=0.01)
    r = run_sad(select_line(text, "RING") + (
        "CELL; RAD; RADCOD; INTRA; PBUNCH=1e10; MINCOUP=0.01; CALC6D; CALC;\n"
        'r=Emittance[];f=OpenWrite["o"];Scan[WriteString[f,ToString[#,CForm],"\\n"]&,'
        "{(Emittances/.r)[[1]],MomentumSpread/.r}];Close[f];\nend;\nSTOP;\n"), files=["o"])
    e, d = (float(v) for v in r.files["o"].split())
    q = equilibrium_beam(o, 1e10, tau, e2=0.01 * o.ring["e1"], coupled=1.0)
    assert e > 2 * o.ring["e1"]
    assert q.e1 == pytest.approx(e, rel=0.015) and q.sigma_delta == pytest.approx(d, rel=0.01)


def test_bunch_shape():
    s = 5e-3
    z = np.linspace(-8 * s, 8 * s, 641)
    dz = z[1] - z[0]
    r = bunch_shape(z, s, np.zeros(641), 1.0)
    assert (r.mean, r.rms, r.collisions) == pytest.approx((0, s, 1), abs=1e-6)
    # a resistance: the loss is proportional to the density at the same place; closed solution
    a = 3.0
    w = np.zeros(641)
    w[0] = 2 / dz
    r = bunch_shape(z, s, w, a)
    from scipy.special import erf
    y = np.exp(-0.5 * (z / s) ** 2) / (1 / np.tanh(a / 2) - erf(z / s / 2**0.5))
    np.testing.assert_allclose(r.density, y / (y.sum() * dz), atol=1e-3 * y.max() / (y.sum() * dz))
    assert r.mean > 0.1 * s                 # the bunch loses energy and moves towards the head
    # an inductance: the loss goes with the slope of the density, and
    # log(density) + b density is a parabola
    b = 0.02
    w = np.zeros(641)
    w[:2] = 2 / dz**2, -1 / dz**2
    r = bunch_shape(z, s, w, b)
    m = np.abs(z) < 2 * s
    x = z[m] - 0.5 * dz                     # slope between two points
    f = np.log(r.density[m]) + b * r.density[m] + 0.5 * (x / s) ** 2
    assert np.ptp(f) < 0.05 and b * r.density.max() > 1
    assert r.rms > 1.15 * s and abs(r.mean) < 0.1 * s and r.collisions < 0.85


def test_bunch_shape_input():
    z = np.linspace(-0.03, 0.03, 101)
    with pytest.raises(ValueError, match="even"):
        bunch_shape(z**3, 5e-3, np.zeros(101), 1.0)
    with pytest.raises(ValueError, match="wider"):
        bunch_shape(z, 0.02, np.zeros(101), 1.0)
    with pytest.raises(ValueError, match="wake"):
        bunch_shape(z, 5e-3, np.zeros(50), 1.0)


# ---- Touschek ----

BEAM = dict(e1=4e-9, e2=4e-11, sigma_z=6e-3, sigma_delta=7e-4)


def test_lifetime_elasticity():
    o = flat(places=6)
    low, high = np.linspace(0.008, 0.014, 6), 0.012
    r = lifetime_elasticity(o, 1e10, low, high, **BEAM)

    def life(low, high, **change):
        b = ts.beam(o, **{**BEAM, **change})
        w = 0.5 * o.weights() / o.circumference
        return 1 / sum(w @ ts.loss_rate(b, np.broadcast_to(d, 6), 1e10) for d in (low, high))
    assert r.lifetime == pytest.approx(life(low, high))
    up = low.copy()
    up[2] *= 1.01
    assert r.low[2] == pytest.approx(np.log(life(up, high) / r.lifetime) / np.log(1.01), rel=0.02)
    assert r.high.sum() == pytest.approx(
        np.log(life(low, 0.01212) / r.lifetime) / np.log(1.01), rel=0.02)
    assert r.beam["sigma_z"] == pytest.approx(1.0, rel=1e-6)
    assert r.beam["e2"] == pytest.approx(
        np.log(life(low, high, e2=4.04e-11) / r.lifetime) / np.log(1.01), rel=0.01)
    with pytest.raises(ValueError):
        lifetime_elasticity(o, 1e10, 0.0, high, **BEAM)


@pytest.fixture(scope="module")
def tracking():
    text = RING.read_text()
    o = ring_optics(text, "RING", extra=[99.6])
    a = ap.aperture(o, jaws=[ap.Jaws("V", 99.6, None, (-0.0035, 0.0036)),
                             ap.Jaws("H", 50.0, (-0.012, 0.012), None)], two_j=(1.0, None))
    return ts.Tracking(text, "RING", o, a, 100), ts.beam(o, **BEAM)


@sad
def test_loss_map(tracking):
    track, beam = tracking
    r = loss_map(track, beam, 1e10, places=30, kicks=30, lowest=0.001, highest=0.03)
    # the same particles are lost as without the map, and the same lifetime comes out
    k = np.zeros((2, 21, 6))
    k[:, :, 5] = np.linspace(-0.02, 0.02, 21)
    row, turn = track.first_loss([5, 60], k)
    np.testing.assert_array_equal(row < 0, track.survive([5, 60], k))
    assert np.array_equal(turn < 0, row < 0) and turn.max() <= 100 and turn[row >= 0].min() >= 1
    t, _ = ts.tracked(track, track.optics, track.aperture, beam, 1e10, 30, 0.03)
    assert r.lifetime == pytest.approx(t.lifetime, rel=0.2)
    # only the two collimators stop particles
    assert r.by_element().sum() == pytest.approx(r.rate)
    assert sorted(round(s) for _, s, _ in r.largest()) == [50, 100]
    assert 0 <= r.first_turns(1) <= r.first_turns(100) == pytest.approx(1)
    with pytest.raises(ValueError, match="smaller lowest"):
        loss_map(track, beam, 1e10, places=4, kicks=4, lowest=0.01, highest=0.03)


@sad
def test_first_loss_in_the_first_turn(tracking):
    """A kick that hits the horizontal jaws at 50 m at once, from in front and from behind them."""
    track, _ = tracking
    s = track.optics.table.s
    rows = [int(np.argmin(abs(s - 45))), int(np.argmin(abs(s - 55)))]
    k = np.zeros((2, 1, 6))
    k[:, 0, 0] = 0.1
    k[:, 0, 1] = 0.01
    row, turn = track.first_loss(rows, k)
    assert (row >= 0).all() and turn[0, 0] == 1
    assert s[row[0, 0]] == pytest.approx(49.6, abs=0.5)


@sad
def test_converge(tracking):
    track, beam = tracking
    good, h = converge(track, beam, 1e10, 0.03, levels=((10, 30), (20, 60), (30, 100)), tolerance=0.9)
    assert good and len(h) == 3 and h[-1]["turns"] == 100 and np.isnan(h[0]["change"])
    good, h = converge(track, beam, 1e10, 0.002, levels=((5, 20), (6, 20)), tolerance=0.9, stable=1)
    assert not good and h[-1]["limited"]
    with pytest.raises(ValueError, match="more places"):
        converge(track, beam, 1e10, 0.03, levels=((10, 30), (5, 30)))


def test_with_tracked_acceptance():
    o = flat(places=8)
    r = Ring(o, None, np.full(8, 0.02), theta=np.ones((8, 2)), phi=np.array([0.0, 1.0]))
    old = r.sigma("CO")[2].copy()
    t = ts.Touschek(1e-4, s=np.array([40.0, 0.0]), low=np.array([0.012, 0.01]),
                    high=np.array([0.01, 0.01]), beam=None, particles=1e10, highest=0.03)
    q = with_tracked_acceptance(r, t)
    assert q.acceptance[2] == pytest.approx(0.011) and q.touschek is t
    assert np.all(q.sigma("CO")[2] > old)
    with pytest.raises(ValueError, match="nothing was tracked"):
        with_tracked_acceptance(r)
    t.highest = 0.012
    with pytest.raises(ValueError, match="raise highest"):
        with_tracked_acceptance(r, t)


# ---- temperatures and pressures ----

def block(power=20.0, water=20.0, film=5000.0, mirror=None):
    m = HeatModel("box", cell=1e-3)
    m.add("copper", 400, (0, 0.01), (0, 0.006), (0, 0.004))
    m.add("steel", 16, (0, 0.01), (0.006, 0.009), (0, 0.004))
    m.cool(film, 0, 0.0, name="water", temperature=water)
    m.heat_area(power, 1, 0.009)
    return m


def test_temperature_sensitivity():
    at = (0.0095, 0.0085, 0.0015)
    r = temperature_sensitivity(block(), at)
    assert r.value == pytest.approx(float(r.result.at([at])[0]))
    more = temperature_sensitivity(block(22), at).value
    assert more - r.value == pytest.approx(0.1 * (r.value - 20))
    assert r.water["water"] == pytest.approx(1.0)
    slope = (temperature_sensitivity(block(film=5050), at).value
             - temperature_sensitivity(block(film=4950), at).value) / 100
    assert r.film["water"] == pytest.approx(slope, rel=1e-3)
    # the same number for the heat as deposited: heat only in the cells at the top
    top = r.power[:, -1]
    assert r.value - 20 == pytest.approx(20 * top.mean(), rel=1e-6)
    mean = temperature_sensitivity(block(), lambda q: (q.part == 0) / (q.part == 0).sum())
    assert mean.value == pytest.approx(mean.result.T[mean.result.part == 0].mean())
    with pytest.raises(ValueError, match="no material"):
        temperature_sensitivity(block(), (1, 1, 1))


def test_chamber_sensitivity():
    p = Patches(tube(1.0), np.linspace(0, 1.0, 21), 4, axis=Z)
    k = Kiryu(exchange(p, 1024))
    first = p.select(s=(0, 0.1))
    k.add_pump("A", first, sticking=0.3)
    k.add_pump("B", p.select(s=(0.8, 1.0)), sticking={"CO": 0.1})
    q = np.where(k.exchange.area > 0, 1e15 * k.exchange.area, 0)
    v = view(p, [[0, 0, 0.5], [0, 0, 0.9]], 2048)
    r = chamber_sensitivity(k, q, v)
    np.testing.assert_allclose(r.by_gas @ q, r.pressure, rtol=1e-6)

    def pressure(d):
        k.pumps[0].capture = 0.3 + d
        return k.solve(q).pressure_at(v)
    slope = (pressure(1e-3) - pressure(-1e-3)) / 2e-3
    np.testing.assert_allclose(r.by_sticking["A"], slope, rtol=1e-4)
    from shinku.kiryu.gas import mean_speed
    full = k.strip_area[first].sum() * mean_speed("CO", 293.15) / 4       # speed at sticking 1
    np.testing.assert_allclose(r.by_speed["A"] * full, slope, rtol=1e-4)


def test_wake_strength():
    o = flat(gamma=6000.0)
    o.ring["momentum_compaction"] = 1e-3
    # charge / (C eta sigma_delta^2 E / e)
    expect = 1e10 * 1.602176634e-19 / (80 * 1e-3 * 1e-3**2 * 6000 * 510998.95)
    assert wake_strength(o, 1e10, 1e-3) == pytest.approx(expect)


@sad
def test_example(tmp_path):
    pytest.importorskip("matplotlib")
    subprocess.run([sys.executable, ROOT / "examples/research/bunch.py", tmp_path], check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True)
    assert (tmp_path / "bunch.png").exists()
