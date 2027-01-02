"""Hamon: impedance of a round resistive wall against exact solutions."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shinku.constants import C_LIGHT
from shinku.hamon.heating import wall_heating
from shinku.hamon.impedance import frequency_range, skin_depth, surface_impedance, wall_impedance
from shinku.hamon.loss import (
    GaussianBunch,
    ProfileBunch,
    bunch_heating,
    line_power,
    loss_factor,
    wall_loss_factor,
)
from shinku.hamon.sections import Ring, Section, read_sections
from shinku.hamon.shape import wall_current
from shinku.hamon.walls import Material, read_materials, wall_sections
from shinku.kosen.wall3d import Wall3D

ROOT = Path(__file__).resolve().parents[1]
MU0 = 4e-7 * math.pi
EPS0 = 1 / (MU0 * C_LIGHT**2)
B, SIGMA = 0.020, 5.8e7


def exact(f, b, sigma, d=None, mu=1.0):
    """Round pipe, beam at the speed of light: Ez is constant over the pipe, so with exp(+i omega t)
    Hphi(b) = I / (2 pi b) + i omega eps0 b Ez / 2, and Ez = -Zs Hphi on the wall. Zs from the Bessel
    functions of the metal, with no magnetic field at its outer surface if the thickness d is given."""
    special = pytest.importorskip("scipy.special")
    i0, i1, k0, k1 = (getattr(special, x) for x in ("ive", "ive", "kve", "kve"))
    w = 2 * math.pi * f
    g = np.sqrt(1j * w * MU0 * mu * sigma)
    x = g * b
    if d is None:
        r = k0(0, x) / k1(1, x)
    else:
        y = g * (b + d)
        # E = K0 + c I0, H ~ K1 - c I1 = 0 outside; the scaled functions leave exp(-2 g d)
        c = k1(1, y) / i1(1, y) * np.exp(-y - y.real + x + x.real)
        r = (k0(0, x) + c * i0(0, x)) / (k1(1, x) - c * i1(1, x))
    zs = 1j * w * MU0 * mu / g * r
    return zs / (2 * math.pi * b) / (1 + 0.5j * w * EPS0 * b * zs)


def test_numbers_at_1_ghz():
    """Typed from a calculation by hand: 20 mm, copper."""
    assert skin_depth(1e9, SIGMA) == pytest.approx(2.089807e-6, rel=1e-6)
    assert surface_impedance(1e9, SIGMA) == pytest.approx(8.250226e-3 * (1 + 1j), rel=1e-6)
    z = wall_impedance(1e9, B, SIGMA)
    assert z == pytest.approx(0.0656532 * (1 + 1j), rel=1e-6)
    assert z.real > 0 and z.imag > 0


def test_scaling_and_arrays():
    z = wall_impedance(1e9, B, SIGMA)
    assert wall_impedance(4e9, B, SIGMA) == pytest.approx(2 * z)
    assert wall_impedance(1e9, 2 * B, SIGMA) == pytest.approx(z / 2)
    assert wall_impedance(1e9, B, 4 * SIGMA) == pytest.approx(z / 2)
    assert wall_impedance(1e9, B, SIGMA, 4.0) == pytest.approx(2 * z)
    assert skin_depth(1e9, SIGMA, 4.0) == pytest.approx(skin_depth(1e9, SIGMA) / 2)
    many = wall_impedance(np.array([0.0, 1e9, 4e9]), B, SIGMA)
    assert many == pytest.approx([0, z, 2 * z])
    assert np.shape(wall_impedance(np.ones((3, 1)), np.full(2, B), SIGMA)) == (3, 2)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_refused(bad):
    for f in (lambda: wall_impedance(1e9, bad, SIGMA), lambda: wall_impedance(1e9, B, bad),
              lambda: wall_impedance(1e9, B, SIGMA, bad), lambda: skin_depth(bad, SIGMA),
              lambda: frequency_range(bad, SIGMA, 1e-3), lambda: frequency_range(B, bad, 1e-3),
              lambda: frequency_range(B, SIGMA, bad),
              lambda: frequency_range(B, SIGMA, 1e-3, tolerance=bad)):
        with pytest.raises(ValueError):
            f()
    if bad != 0:
        with pytest.raises(ValueError):
            wall_impedance([1e9, bad], B, SIGMA)


@pytest.mark.parametrize("b, sigma, d, mu", [
    (0.020, 5.8e7, 1e-3, 1.0), (0.045, 3.5e7, 4e-3, 1.0), (0.005, 1.4e6, 0.3e-3, 1.0),
    (0.030, 5e6, 2e-3, 100.0)])
@pytest.mark.parametrize("tolerance", [0.03, 0.01, 0.001])
def test_range_against_the_exact_pipe(b, sigma, d, mu, tolerance):
    low, high = frequency_range(b, sigma, d, mu, tolerance)
    assert low < high

    def error(f):
        return np.abs(wall_impedance(f, b, sigma, mu) / exact(f, b, sigma, d, mu) - 1)

    assert error(np.geomspace(low, high, 200)).max() < 1.01 * tolerance
    # not much narrower than needed
    assert error(high) > 0.7 * tolerance
    assert error(low / 5) > 0.9 * tolerance


def test_loss_factor_is_the_integral():
    """k = 2 x integral of Re Z exp(-(omega sigma_t)^2) over the positive frequencies."""
    sz = 6e-3
    f = np.linspace(0, 6 * C_LIGHT / sz / (2 * math.pi), 400_001)
    y = wall_impedance(f, B, SIGMA).real * np.exp(-(2 * math.pi * f * sz / C_LIGHT) ** 2)
    k = 2 * np.sum((y[1:] + y[:-1]) / 2) * (f[1] - f[0])
    assert k == pytest.approx(wall_loss_factor(B, sz, 1 / SIGMA), rel=1e-6)


def test_hamon_stands_alone():
    """Kosen, Kiryu and Kagero may use it, not the other way round; Kiryu still hands on what moved."""
    code = ("import sys, pkgutil, importlib, shinku.hamon as h\n"
            "for m in pkgutil.iter_modules(h.__path__):\n"
            "    importlib.import_module('shinku.hamon.' + m.name)\n"
            "print(sorted(m for m in sys.modules if m.startswith('shinku.')))")
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert "shinku.hamon.impedance" in out
    assert not any(f"shinku.{x}" in out for x in ("kosen", "kiryu", "kagero", "research"))
    from shinku.hamon import loss
    from shinku.kiryu import thermal
    assert thermal.wall_loss_factor is loss.wall_loss_factor
    assert thermal.bunch_heating is loss.bunch_heating


def wall(name, start, end, radius=B, sigma=SIGMA, status="formula", **more):
    return Section(name, start, end, status, radius, sigma, 2e-3, **more)


def missing(name, start, end):
    return Section(name, start, end, "not evaluated", note="no drawing")


def test_a_uniform_ring_does_not_depend_on_the_cuts():
    f = np.array([1e7, 1e9, 3e10])
    want = wall_impedance(f, B, SIGMA) * 100
    for n in (1, 2, 37, 1000):
        cuts = np.sort(np.r_[0, np.random.default_rng(n).uniform(0, 100, n - 1), 100])
        ring = Ring([wall(f"p{i}", a, b) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))], 100)
        assert ring.impedance(f) == pytest.approx(want, rel=1e-12)
        c = ring.coverage()
        assert c.complete and c.formula == pytest.approx(100, rel=1e-12)


def test_sum_by_hand_with_two_materials():
    """20 mm copper at 1 GHz is 0.0656532 ohm/m (above); half the radius doubles it, a quarter of the
    conductivity doubles it again."""
    ring = Ring([wall("b", 10, 15, B / 2, SIGMA / 4), wall("a", 0, 10)], 15)
    assert [s.name for s in ring.sections] == ["a", "b"]
    parts = ring.contributions(1e9)
    assert parts == pytest.approx(np.array([10, 20]) * 0.0656532 * (1 + 1j), rel=1e-6)
    assert ring.impedance(1e9) == pytest.approx(parts.sum())
    assert ring.coverage().steps == (10, 0)         # also where the ring closes
    assert ring.contributions(np.ones((3, 4))).shape == (2, 3, 4)
    assert ring.impedance(np.ones((3, 4))).shape == (3, 4)


def test_what_is_not_evaluated_is_named():
    ring = Ring([wall("pipe", 0, 40), missing("gap", 10, 10), missing("cavity", 40, 45),
                 missing("pipe", 45, 50), wall("flat", 50, 60, status="approximation",
                                                note="half the height")], 70)
    z = ring.contributions(1e9)
    assert np.isnan(z).tolist() == [not s.evaluated for s in ring.sections]
    assert ring.impedance(1e9) == pytest.approx(50 * wall_impedance(1e9, B, SIGMA))
    c = ring.coverage()
    assert (c.formula, c.approximation, c.not_evaluated, c.not_listed) == (40, 10, 10, 10)
    assert c.devices == ("gap", "cavity", "pipe") and c.steps == () and not c.complete
    d = ring.devices(1e9)
    assert list(d)[:2] == ["pipe", "flat"] and np.isnan(d["gap"]) and np.isnan(d["cavity"])
    assert sum(x for x in d.values() if not np.isnan(x)) == pytest.approx(ring.impedance(1e9))
    text = ring.report(1e9)
    assert "sum of the evaluated parts" in text and "a part is not evaluated" in text
    assert "(approximation)" in text and "outside the range" not in text
    assert Ring([wall("pipe", 0, 70)], 70).report(1e9).startswith("ring at 1 GHz")
    # one gap without length is enough to make the sum incomplete
    assert not Ring([wall("pipe", 0, 70), missing("gap", 3, 3)], 70).coverage().complete


def test_nothing_evaluated_is_no_ring():
    ring = Ring([missing("a", 0, 5)], 5)
    assert ring.impedance(1e9) == 0 and not ring.coverage().complete
    assert "sum of the evaluated parts" in ring.report(1e9)


def test_frequencies_outside_the_range_are_marked():
    ring = Ring([wall("thin", 0, 5, sigma=1.4e6), wall("thick", 5, 10), missing("x", 10, 11)], 11)
    assert ring.outside_range([1e6, 1e9, 1e12]).tolist() == [[True, False, True], [False, False, True],
                                                             [False, False, False]]
    line = [x for x in ring.report(1e6).splitlines() if "outside the range" in x]
    assert len(line) == 1 and "thin" in line[0]


def test_sections_refused():
    for bad in (lambda: wall("", 0, 1), lambda: wall("a", 2, 1), lambda: wall("a", -1, 1),
                lambda: wall("a", 0, math.nan), lambda: wall("a", 1, 1),
                lambda: wall("a", 0, 1, radius=0),
                lambda: wall("a", 0, 1, sigma=math.inf), lambda: wall("a", 0, 1, status="known"),
                lambda: wall("a", 0, 1, status="approximation"),            # no note
                lambda: Section("a", 0, 1, "not evaluated"),
                lambda: Section("a", 0, 1, "formula", B, SIGMA)):
        with pytest.raises(ValueError):
            bad()
    for sections, length in (([], 10), ([wall("a", 0, 5), wall("b", 4, 8)], 10),
                             ([wall("a", 0, 11)], 10),
                             ([wall("a", 0, 5), missing("b", 2, 3)], 10), ([wall("a", 0, 5)], math.nan)):
        with pytest.raises(ValueError):
            Ring(sections, length)


def test_table_there_and_back(tmp_path):
    ring = Ring([wall("pipe", 0, 40, material="copper", source="invented"),
                 missing("gap, 1", 10, 10)], 40)
    ring.write(tmp_path / "a.csv", [1e8, 1e9])
    again = Ring(read_sections(tmp_path / "a.csv"), 40)
    assert again.sections == ring.sections
    last = (tmp_path / "a.csv").read_text().splitlines()[1].split(",")
    assert complex(float(last[-2]), float(last[-1])) == ring.impedance(1e9)
    for text, match in (("name,start,end,status,radus\n", "radus"), ("name,start,end\n", "status"),
                        ("name,start,end,status\na,0,x,formula\n", "line 2"),
                        ("name,start,end,status\na,0,1,formula\n", "radius")):
        (tmp_path / "b.csv").write_text(text)
        with pytest.raises(ValueError, match=match):
            read_sections(tmp_path / "b.csv")


SZ = 6e-3


def test_loss_factor_of_the_wall_and_convergence():
    def z(f):
        return wall_impedance(f, B, SIGMA)

    want = wall_loss_factor(B, SZ, 1 / SIGMA)
    # Gamma(3/4) c / (4 pi^2 b sigma_z^1.5) sqrt(Z0 / (2 sigma)), as in textbooks
    assert want == pytest.approx(math.gamma(0.75) * C_LIGHT / (4 * math.pi**2 * B * SZ**1.5)
                                 * math.sqrt(MU0 * C_LIGHT / (2 * SIGMA)), rel=1e-9)
    for tolerance in (1e-3, 1e-6, 1e-10):
        assert loss_factor(z, GaussianBunch(SZ), tolerance) == pytest.approx(want, rel=tolerance)
    parts = [loss_factor(z, GaussianBunch(SZ), low=a, high=b)
             for a, b in ((0, 1e9), (1e9, 9e9), (9e9, math.inf))]
    assert sum(parts) == pytest.approx(want, rel=1e-7) and min(parts) > 0
    assert loss_factor(z, GaussianBunch(SZ), low=1e14) == 0


def test_energy_in_a_resistance_in_the_time_domain():
    """A constant resistance takes R x integral of I^2 dt, whatever the spectrum does. An
    inductance takes nothing."""
    t = np.linspace(-9, 9, 20_001) * SZ / C_LIGHT
    current = np.exp(-0.5 * (t * C_LIGHT / SZ) ** 2) * C_LIGHT / SZ / math.sqrt(2 * math.pi)    # of 1 C
    k = loss_factor(lambda f: 50 + 0 * f, GaussianBunch(SZ))
    assert k == pytest.approx(50 * np.sum(current**2) * (t[1] - t[0]), rel=1e-9)
    assert loss_factor(lambda f: 1e-9j * f, GaussianBunch(SZ)) == 0

    # unequal bunches that overlap: R (mean of I^2 - (mean of I)^2), as the harmonic 0 is left out
    q, turn, rms = np.array([1.0, 2.0, 0.0, 0.5, 1.5]) * 1e-9, 1e-8, 0.3
    t = np.arange(4000) * turn / 4000
    i = sum(x * np.exp(-0.5 * ((t - (j / 5 + m) * turn) * C_LIGHT / rms) ** 2) for j, x in enumerate(q)
            for m in (-2, -1, 0, 1, 2)) * C_LIGHT / rms / math.sqrt(2 * math.pi)
    assert line_power(lambda f: 50 + 0 * f, GaussianBunch(rms), q, 1 / turn) == pytest.approx(
        50 * (np.mean(i**2) - np.mean(i) ** 2), rel=1e-9)


def test_profiles():
    z = np.linspace(-9, 9, 721) * SZ
    bunch = ProfileBunch(z + 1.0, 3 * np.exp(-0.5 * (z / SZ) ** 2))     # neither place nor scale matters
    f = np.linspace(0, 4e10, 50)
    assert bunch.length == pytest.approx(SZ, rel=1e-9)
    assert bunch.spectrum(f) == pytest.approx(GaussianBunch(SZ).spectrum(f), abs=1e-12)
    k = loss_factor(lambda f: wall_impedance(f, B, SIGMA), bunch)
    assert k == pytest.approx(wall_loss_factor(B, SZ, 1 / SIGMA), rel=1e-6)
    # a parabola, 3/4 (1 - z^2): integral of the square 3/5; rms length 1/sqrt(5)
    z = np.linspace(-1, 1, 2001) * 0.01
    bunch = ProfileBunch(z, 1 - (z / 0.01) ** 2, top=1e12)
    assert bunch.length == pytest.approx(0.01 / 5**0.5, rel=1e-5)
    assert loss_factor(lambda f: 1 + 0 * f, bunch) == pytest.approx(0.6 * C_LIGHT / 0.01, rel=1e-4)
    with pytest.raises(ValueError, match="top"):
        loss_factor(lambda f: 1 + 0 * f, ProfileBunch(z, 1 - (z / 0.01) ** 2, top=5e9))
    for bad in (lambda: ProfileBunch(z, 1 + 0 * z), lambda: ProfileBunch(z**3, 1 - (z / 0.01) ** 2),
                lambda: ProfileBunch(z, 0 * z), lambda: ProfileBunch(z, 1 - (z / 0.01) ** 2, top=1e15),
                lambda: GaussianBunch(0)):
        with pytest.raises(ValueError):
            bad()


def test_a_resonance_too_narrow_is_not_passed_over_in_silence():
    with pytest.raises(ArithmeticError):
        loss_factor(lambda f: 1 / (1 + ((f - 5e9) / 10.0) ** 2) + 1e-3 * (f > 5e9), GaussianBunch(SZ),
                    tolerance=1e-12)


def test_heating_balance():
    ring = Ring([wall("a", 0, 30), missing("gap", 5, 5), wall("b", 30, 90, B / 2),
                 missing("c", 90, 100)], 100)
    f0 = C_LIGHT / 100
    h = wall_heating(ring, GaussianBunch(SZ), 0.5, 50)
    k = np.array([30, np.nan, 120, np.nan]) * wall_loss_factor(B, SZ, 1 / SIGMA)
    np.testing.assert_allclose(h.loss_factors, k, rtol=1e-7)
    np.testing.assert_allclose(h.power, bunch_heating(0.5, 50, f0, k), rtol=1e-7)
    np.testing.assert_allclose(h.per_metre[[0, 2]] * [30, 60], h.power[[0, 2]])
    assert h.total == pytest.approx(h.power[0] + h.power[2])
    # charge and energy: current = sum of charges x f0; k q^2 per bunch and turn; the ring as a whole
    assert h.charges.sum() * f0 == pytest.approx(0.5)
    assert h.total == pytest.approx(f0 * np.sum(h.charges**2) * np.nansum(h.loss_factors))
    assert loss_factor(ring.impedance, GaussianBunch(SZ)) == pytest.approx(np.nansum(h.loss_factors))
    # the current alone is not enough: half of the bunches, twice the power
    assert wall_heating(ring, GaussianBunch(SZ), 0.5, 25).total == pytest.approx(2 * h.total)
    fill = np.r_[1, 3, 0, 0]
    uneven = wall_heating(ring, GaussianBunch(SZ), 0.5, fill).total
    assert uneven == pytest.approx(50 * h.total * 10 / 16)


def test_fields_of_the_other_bunches():
    """Equal bunches at a distance T: the sum over p of sqrt(p) exp(-(e p)^2), e = 2 pi sigma_t / T,
    is its integral Gamma(3/4) / 2 / e^1.5 plus zeta(-1/2) = -0.2078862, up to higher powers of e."""
    ring = Ring([wall("a", 0, 120)], 120)
    for bunches in (20, 200):
        h = wall_heating(ring, GaussianBunch(SZ), 0.1, bunches)
        e = 2 * math.pi * SZ / (120 / bunches)
        assert h.neighbours == pytest.approx(-0.2078862 * e**1.5 * 2 / math.gamma(0.75), rel=2e-3)


def test_power_outside_the_range():
    def share(length, sigma):
        ring = Ring([wall("a", 0, 10, sigma=sigma)], 10)
        return wall_heating(ring, GaussianBunch(length), 0.1, 4).outside[0]

    assert 0 <= share(SZ, SIGMA) < 1e-6             # 8 GHz, far inside 55 kHz to 133 GHz
    assert share(1e-4, SIGMA) > 0.5                 # 480 GHz, above
    assert share(0.5, 1.4e6) > share(SZ, 1.4e6)


def test_heating_cuts_table_and_errors(tmp_path):
    bunch = GaussianBunch(SZ)
    whole = wall_heating(Ring([wall("a", 0, 90)], 100), bunch, 1, 10)
    cut = wall_heating(Ring([wall("a", x, x + 10) for x in range(0, 90, 10)], 100), bunch, 1, 10)
    assert cut.total == pytest.approx(whole.total, rel=1e-12) and cut.lines == pytest.approx(whole.lines)
    none = wall_heating(Ring([missing("a", 0, 100)], 100), bunch, 1, 10)
    assert none.total == none.lines == none.neighbours == 0 and np.isnan(none.power).all()
    assert "sum of the evaluated parts" in none.report()
    whole.write(tmp_path / "h.csv")
    row = (tmp_path / "h.csv").read_text().splitlines()[1].split(",")
    assert float(row[8]) == whole.power[0]
    for current, fill in ((0, 5), (1, 0), (1, 2.5), (1, [0, 0]), (1, [1, -1]), (math.nan, 5)):
        with pytest.raises(ValueError):
            wall_heating(whole.ring, bunch, current, fill)


@pytest.mark.parametrize("name, table", [("ring", "ring_impedance"), ("heating", "ring_heating"),
                                         ("walls", "walls_heating")])
def test_ring_examples(tmp_path, name, table):
    out = subprocess.run([sys.executable, ROOT / f"examples/hamon/{name}.py", tmp_path], check=True,
                         capture_output=True, text=True).stdout
    page = (ROOT / "docs/hamon.md").read_text(encoding="utf-8")
    assert out.strip() in page                      # the page shows this output
    assert (tmp_path / f"{table}.csv").exists()


def test_example(tmp_path):
    pytest.importorskip("matplotlib")
    subprocess.run([sys.executable, ROOT / "examples/hamon/impedance.py", tmp_path], check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True)
    assert (tmp_path / "impedance.png").exists()


def circle(radius, n=720):
    a = np.arange(n) * 2 * math.pi / n
    return radius * np.stack([np.cos(a), np.sin(a)], axis=1)


@pytest.mark.parametrize("off", [0.0, 0.5, 0.8])
def test_wall_current_of_a_round_pipe(off):
    """Image charge: density (b^2 - d^2) / (2 pi b r^2); the loss grows by (b^2 + d^2) / (b^2 - d^2)."""
    w = wall_current(circle(B), beam=(off * B, 0), tolerance=1e-4)
    r2 = ((w.points - [off * B, 0]) ** 2).sum(axis=1)
    np.testing.assert_allclose(w.density, (1 - off**2) * B / (2 * math.pi * r2), rtol=2e-3)
    assert w.radius == pytest.approx(B * (1 - off**2) / (1 + off**2), rel=2e-4)
    assert w.density @ w.lengths == pytest.approx(1, abs=1e-5)
    assert w.heat @ w.lengths == pytest.approx(1)


@pytest.mark.parametrize("a, b", [(0.03, 0.03), (0.05, 0.02), (0.2, 0.02)])
def test_wall_current_of_a_rectangle(a, b):
    """Against the series; far apart sides are parallel plates, which take as much as a round pipe."""
    def both(a, b):         # integral of the square over the two sides of the length 2 a
        n = np.arange(1, 4001, 2)
        return np.sum(np.cosh(np.minimum(n * math.pi * b / (2 * a), 300)) ** -2.0) / (2 * a)

    w = wall_current([[a, b], [-a, b], [-a, -b], [a, -b]], tolerance=1e-4)
    assert w.radius == pytest.approx(1 / (2 * math.pi * (both(a, b) + both(b, a))), rel=1e-4)
    if a == 0.2:
        assert w.radius == pytest.approx(b, rel=1e-4)


def test_wall_current_next_to_an_edge():
    """A thick plate that points at the beam: the result does not depend on how the outline is cut."""
    p = 0.03 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, -0.1], [0.3, -0.1], [0.3, 0.1],
                         [1, 0.1]])
    sides = zip(p, np.roll(p, -1, axis=0))
    more = np.vstack([u + (v - u) * np.arange(7)[:, None] / 7 for u, v in sides])
    one, two = wall_current(p).radius, wall_current(more[::-1]).radius
    assert one == pytest.approx(two, rel=3e-3) and 0.2 * 0.03 < one < 0.3 * 0.03
    assert wall_current(100 * p).radius == pytest.approx(100 * one, rel=2e-3)      # no matter how large


def test_wall_current_errors():
    square = [[1, 1], [-1, 1], [-1, -1], [1, -1]]
    for outline, beam in ((square, (2, 0)), (square[:2], (0, 0)), ([[1, 2, 3]] * 4, (0, 0)),
                          (square, (0, math.nan)), (square, 0)):
        with pytest.raises(ValueError):
            wall_current(outline, beam)


WALLS = """
&place section = 0, "a", "round" /
&place section = 10, "a", "near" /
&place section = 10.001, "b", "flat" /
&place section = 20, "b", "flat" /
&place section = 22, "c", "round" /
&place section = 30, "c", "round" /
&place section = 30, "c", "away" /
&place section = 31, "c", "away" /
&place section = 40, "c", "round" /
&place section = 50.0000005, "c", "round" /
&place section = 42, "jaw", "jaw:jaw@START" /
&place section = 43, "jaw", "jaw:jaw@END" /
&shape_def name = "round" v(1) = 0, 0, 0.04 /
&shape_def name = "near" v(1) = 0, 0, 0.04005 /
&shape_def name = "flat" v(1) = 0.05, 0 v(2) = 0.05, 0.02 v(3) = 0, 0.02 /
&shape_def name = "away" r0 = 0.1, 0 v(1) = 0, 0, 0.04 /
&shape_def name = "jaw" v(1) = 0, 0, 0.01 /
"""


def test_sections_from_walls(tmp_path):
    table = tmp_path / "m.csv"
    table.write_text("start,end,name,conductivity,thickness,source,note\n0,15,copper,5.8e7,0.003,book,\n"
                     "15,48,steel,1.4e6,0.003,book,rough\n")
    wall = Wall3D.parse(WALLS)
    sections = wall_sections(wall, read_materials(table), circumference=50)
    got = [(s.start, s.end, s.name, s.status if s.evaluated else s.note, s.shape) for s in sections]
    assert got == [(0, 10, "a", "formula", "round"), (10, 10.001, "a", "step", ""),
                   (10.001, 15, "b", "formula", "flat"), (15, 20, "b", "approximation", "flat"),
                   (20, 22, "b", "the cross section changes", ""),
                   (22, 30, "c", "approximation", "round"), (30, 30, "c", "step", ""),
                   (30, 40, "c", "the beam is outside of the cross section", ""),
                   (40, 42, "c", "approximation", "round"),
                   (42, 43, "c", "another tube inside", ""), (43, 48, "c", "approximation", "round"),
                   (48, 50, "c", "no material", "")]
    assert sections[0].radius == pytest.approx(0.04, rel=1e-3)
    assert sections[2].radius == pytest.approx(wall_current([[.05, .02], [-.05, .02], [-.05, -.02],
                                                             [.05, -.02]]).radius, rel=1e-3)
    assert sections[2].source == "book" and sections[3].note == "rough"

    c = Ring(sections, 50).coverage()
    assert (c.formula, c.approximation) == pytest.approx((14.999, 20)) and c.not_listed == 0
    assert c.reasons["the cross section changes"] == (1, pytest.approx(2)) and c.reasons["step"][0] == 2
    Ring(sections, 50).write(tmp_path / "r.csv", 1e9)
    assert tuple(read_sections(tmp_path / "r.csv")) == Ring(sections, 50).sections

    # names of the nearest places; strict comparison; the beam in the other pipe
    named = wall_sections(wall, read_materials(table), places=[(45, "late"), (5, "early")],
                          circumference=50)
    assert named[0].name == "early" and named[-1].name == "late"
    assert wall_sections(wall, read_materials(table), same=1e-6)[0].note == "the cross section changes"
    other = wall_sections(wall, read_materials(table), beam=(0.1, 0))
    assert [(s.start, s.end) for s in other if s.evaluated] == [(30, 31)]

    # an orbit that goes with the pipe to the side and back, and one beside the axis
    orbit = np.array([[0, 0, 0], [30, 0, 0], [30, 0.1, 0], [31, 0.1, 0], [40, 0, 0], [50, 0, 0]])
    aside = [s for s in wall_sections(wall, read_materials(table), beam=orbit)
             if s.evaluated and s.start >= 30 and s.end <= 42]
    assert aside[0].start == 30 and aside[-1].end == 42
    assert all(s.radius == pytest.approx(0.04, rel=2e-3) for s in aside)
    orbit[:, 2] = 0.02
    first = wall_sections(wall, read_materials(table), beam=orbit)[0]
    assert first.radius == pytest.approx(0.04 * (1 - 0.25) / (1 + 0.25), rel=2e-3)
    with pytest.raises(ValueError, match="beam"):
        wall_sections(wall, [], beam=(0, 0, 0))


def test_sections_from_walls_errors(tmp_path):
    wall = Wall3D.parse(WALLS)
    with pytest.raises(ValueError, match="overlap"):
        wall_sections(wall, [Material(0, 9, "a", 1e7, 1e-3), Material(8, 20, "b", 1e7, 1e-3)])
    with pytest.raises(ValueError, match="behind"):
        wall_sections(wall, [], circumference=49)
    for bad in ((1, 1, "a", 1e7, 1e-3), (0, 1, "", 1e7, 1e-3), (0, 1, "a", 0, 1e-3),
                (0, 1, "a", 1e7, math.nan)):
        with pytest.raises(ValueError):
            Material(*bad)
    for text in ("start,end,name\n0,1,a\n", "start,end,name,colour\n0,1,a,red\n",
                 "start,end,name,conductivity,thickness\n0,1,a,1e7,x\n"):
        (tmp_path / "m.csv").write_text(text)
        with pytest.raises(ValueError, match="m.csv"):
            read_materials(tmp_path / "m.csv")


def test_heating_by_groups_and_the_largest():
    ring = Ring([wall("a", 0, 30), wall("b", 30, 90, B / 2), missing("c", 90, 95),
                 wall("a", 95, 100)], 100)
    h = wall_heating(ring, GaussianBunch(SZ), 0.5, 50)
    groups = h.groups("name")
    assert list(groups) == ["b", "a"] and groups["a"] == (35, pytest.approx(h.power[0] + h.power[3]))
    text = h.report(largest=1)
    assert "  b " in text and "  a " not in text and "not evaluated: " in text and "1 x, 5 m" in text
