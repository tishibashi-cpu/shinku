import os
from pathlib import Path

import numpy as np
import pytest

from shinku.constants import C_LIGHT, R_E
from shinku.inputfile import InputError, read_toml
from shinku.kagero import aperture as A
from shinku.kagero import cli
from shinku.kagero import touschek as T
from shinku.kagero.inputfile import complete
from shinku.kagero.lifetime import run
from shinku.kagero.optics import Optics, ring_optics
from shinku.sad.export import export_lattice, with_errors
from shinku.sad.runner import run_sad

EX = Path(__file__).parents[1] / "examples" / "lifetime"
LATTICE = (EX.parent / "test_ring" / "test_ring.sad").read_text()
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def smooth(bx=10.0, by=20.0, bz=10.0, dy=0.0, n=8):
    """Constant beta functions, vertical dispersion dy, no slope of it."""
    v = np.zeros((n, 6, 6))
    for k, b in ((0, bx), (2, by), (4, bz)):
        v[:, k, k], v[:, k + 1, k + 1] = b**0.5, b**-0.5
    shift = np.eye(6)                       # y + dy delta, z - dy py: symplectic
    shift[2, 5], shift[4, 3] = dy, -dy
    normal = np.linalg.inv(shift @ v)
    return Optics(np.arange(n) * 10.0, np.zeros((n, 4)), normal, 10.0 * n, 7828.0,
                  {"e1": 4e-9, "e2": 4e-11, "energy_spread": 7e-4})


def monte_carlo(g, b1, b2, volume, dm, n=300000):
    """Losses per particle and second of a one-particle bunch: Moller scattering in the rest frame
    of the pair, integrated over the angles above the acceptance and the relative momenta."""
    rng = np.random.default_rng(1)
    v = 0.5 / np.array([b1 + b2, b1 - b2])
    q = np.sqrt((v[:, None] * rng.standard_normal((2, n))**2).sum(0))       # momentum / m c
    e = np.hypot(1, q)
    cm = dm * e / q
    ok = cm < 1
    q, e, cm = q[ok, None], e[ok, None], cm[ok, None]
    x, w = np.polynomial.legendre.leggauss(32)
    ch = cm + (1 - cm) * (x + 1) / 2
    s2 = 1 - (1 - ch**2) * np.cos(2 * np.pi * rng.random(ch.shape))**2
    f = R_E**2 / (4 * e**2) * ((2 + 1 / q**2)**2 * (4 / s2**2 - 3 / s2) + 1 + 4 / s2)
    sigma = np.pi * (1 - cm[:, 0]) * (f @ w)
    y = sigma * 2 * (q * e)[:, 0] * C_LIGHT / g**2
    return y.sum() / n / (8 * np.pi**1.5 * volume)


@pytest.mark.parametrize("scale, delta", [(1, 0.01), (100, 0.003), (0.01, 0.01)])
def test_rate_against_monte_carlo(scale, delta):
    b = T.beam(smooth())
    b.b1, b.b2 = b.b1 * scale, b.b2 * scale
    want = monte_carlo(b.gamma, b.b1[0], b.b2[0], b.volume[0], delta)
    assert T.loss_rate(b, delta, 1.0)[0] == pytest.approx(want, rel=0.015)


def test_beam_with_and_without_dispersion():
    b = T.beam(smooth())
    sx, sy, sd = (4e-9 * 10)**0.5, (4e-11 * 20)**0.5, 7e-4
    np.testing.assert_allclose(b.sigma[0], [sx, sx / 10, sy, sy / 20, sd * 10, sd], rtol=1e-9)
    assert b.volume[0] == pytest.approx(sx * sy * sd * 10)
    k = 1 / (2 * b.gamma**2)
    assert b.b1[0] == pytest.approx(k * ((10 / sx)**2 + (20 / sy)**2))
    assert b.b2[0] == pytest.approx(k * abs((10 / sx)**2 - (20 / sy)**2))
    d = T.beam(smooth(dy=0.05))             # dispersion without slope only widens the beam
    assert d.sigma[0, 2] == pytest.approx(np.hypot(sy, 0.05 * sd))
    assert T.loss_rate(d, 0.01, 1.0)[0] < 0.7 * T.loss_rate(b, 0.01, 1.0)[0]
    long = T.beam(smooth(), sigma_z=0.014)
    assert long.sigma[0, 4] == pytest.approx(0.014) and long.sigma[0, 5] == pytest.approx(sd)
    assert T.loss_rate(long, 0.01, 1.0)[0] == pytest.approx(0.5 * T.loss_rate(b, 0.01, 1.0)[0])


def test_uniform_acceptance_and_current():
    o = smooth()
    b, n = T.beam(o), T.bunch(1.0, 100, o.circumference)
    assert n == pytest.approx(0.01 * 80 / C_LIGHT / 1.602176634e-19)
    t = T.from_linear(o, b, np.full(8, 0.01), n)
    t.particles = n
    assert t.rate == pytest.approx(T.loss_rate(b, 0.01, n)[0])
    assert t.scaled(n / 2).lifetime == pytest.approx(2 * t.lifetime)


def test_other_beam_with_the_same_acceptance():
    o = smooth()
    old, new = T.beam(o), T.beam(o, e2=2e-10, sigma_z=0.012)
    s = o.s[[1, 4, 6]]
    d = np.array([0.004, 0.008, 0.006])
    f = T.loss_rate(old, d, 1e10, [1, 4, 6]).mean()
    t = T.Touschek(f, 0.1 * f, s, d, d, None, old, 0.01, 100, 1e10)
    r = t.changed(o, new, 3e10)
    k = np.interp(o.s, s, T.loss_rate(new, d, 1.0, [1, 4, 6]), period=80).mean()
    b = np.interp(o.s, s, T.loss_rate(old, d, 1.0, [1, 4, 6]), period=80).mean()
    assert r.rate / t.rate == pytest.approx(3 * k / b, rel=1e-6)
    assert r.error / r.rate == pytest.approx(0.1) and r.particles == 3e10
    assert t.changed(o, old, 1e10).rate == pytest.approx(t.rate)
    line = T.from_linear(o, old, np.full(8, 0.01), 1e10).changed(o, new, 1e10, np.full(8, 0.01))
    assert line.rate == pytest.approx(T.loss_rate(new, 0.01, 1e10)[0])


def test_search_finds_the_first_loss():
    class Fake(T.Tracking):
        def survive(self, rows, offsets):
            d = np.abs(offsets[..., 5])
            return (d < 0.0061) | (d > 0.0095)         # an island above
    t = Fake("", "", None, None)
    f = t.search([0, 1], np.outer([0.01, -0.004], [0, 0, 0, 0, 0, 1]))
    assert f[0] * 0.01 == pytest.approx(0.0061, abs=0.01 / 160)
    assert f[1] == 1.0


@pytest.mark.parametrize("change, message", [
    ({"tracking": {}, "touschek": None}, "goes with"),
    ({"beam": {}}, "current"),
    ({"touschek": {}}, "bunches"),
    ({"tracking": {"turns": 10.5}}, "whole"),
    ({"touschek": {"bunches": 5, "scan": 1e-11}}, "scan"),
])
def test_wrong_input(change, message):
    d = read_toml(EX / "touschek.toml")
    for k, v in change.items():
        d.pop(k) if v is None else d.__setitem__(k, v)
    with pytest.raises(InputError, match=message):
        complete(d)


@sad
def test_losses_against_positions_in_the_lattice():
    """Jaws only: SAD's loss with APERT elements against the largest y at the jaws, turn by turn, in
    the lattice without them."""
    o = ring_optics(LATTICE, "RING", extra=[99.6])
    d = np.array([-.0055, -.005, -.0045, -.004, -.002, .002, .004, .0045, .005, .0055])
    a = A.aperture(o, jaws=[A.Jaws("V", 99.6, None, (-0.0035, 0.0036))], two_j=(1.0, None))
    row = int(np.argmin(np.abs(o.table.s - 9.6)))
    n = 100
    got = T.Tracking(LATTICE, "RING", o, a, n).survive(
        [row], (d[:, None] * [0, 0, 0, 0, 0, 1])[None])[0]
    k = int(np.where(np.abs(o.table.s - 99.6) < 1e-6)[0][-1]) + 1
    log = run_sad(LATTICE + f"""
FFS USE=RING;
CELL; RFSW; RAD; RADCOD; NOFLUC; CALC6D; CALC;
d={{{",".join(f"{v:.6f}" for v in d)}}}; n=Length[d];
b=Table[Twiss[#,{row + 1}],{{n}}]&/@{{"DX","DPX","DY","DPY","DZ","DDP"}}; b[[6]]=b[[6]]+d;
r=TrackParticles[{{{row + 1},Append[b,Table[1,{{n}}]]}},{k}]; lo=hi=r[[2,3]];
Do[r=TrackParticles[r,LINE["LENGTH"]]; r=TrackParticles[{{1,r[[2]]}},{k}];
  lo=MapThread[Min,{{lo,r[[2,3]]}}]; hi=MapThread[Max,{{hi,r[[2,3]]}}],{{{n}}}];
Scan[Print["RES lo",#," ",lo[[#]]]&,Range[n]]; Scan[Print["RES hi",#," ",hi[[#]]]&,Range[n]];
abort;
""")
    lo, hi = ([log.float(f"{q}{i + 1}") for i in range(len(d))] for q in ("lo", "hi"))
    want = (np.array(lo) > -0.0035) & (np.array(hi) < 0.0036)
    assert 0 < want.sum() < len(d)
    np.testing.assert_array_equal(got, want)


@sad
def test_example_with_errors(tmp_path):
    exec((EX / "make_wall.py").read_text(), {"__file__": str(tmp_path / "x.py")})
    d = read_toml(EX / "touschek.toml")
    d["lattice"].update(file=str(EX.parent / "test_ring" / "test_ring.sad"),
                        setup=str(EX / "errors.sad"))
    d["tracking"].update(turns=100, places=4, directions=2)
    r = run(complete(d), tmp_path)
    t = r.ring.touschek
    assert np.all((t.low > 0.002) & (t.low <= t.highest) & (t.high > 0.002))
    assert np.abs(r.ring.optics.orbit[:, 0]).max() > 5e-5       # the errors are there
    assert 1 / r.total == pytest.approx(r.rate + t.rate)
    assert r.ring.dynamic.a.shape == (2, 2)
    cli.write(r, tmp_path / "out")
    assert "Touschek lifetime" in (tmp_path / "out" / "report.txt").read_text()
    assert [e for e, _ in r.thicker] == [5e-10, 1e-9, 5e-9]
    assert r.thicker[0][1].lifetime < r.thicker[1][1].lifetime < r.thicker[2][1].lifetime
    for name in ("momentum.csv", "dynamic.csv", "momentum.png", "dynamic.png", "emittance.csv"):
        assert (tmp_path / "out" / name).exists()


@sad
def test_weights_of_the_orbit_search():
    """The weights for lattices with errors do not change the orbit that SAD finds."""
    rolls = 'SeedRandom[1];\nDTHETA ADD RANDOM 1e-3 Q*;\n'
    own = export_lattice(LATTICE, "RING", setup="CODCONV={1,1,1,1,1,1};" + rolls).orbit
    got = export_lattice(LATTICE, "RING", setup=rolls).orbit
    assert np.abs(got[:, 2]).max() > 1e-7
    assert np.abs(got - own).max() < 1e-9
    assert with_errors(" ") == ""
