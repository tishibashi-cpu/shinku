"""Hamon: impedance of a round resistive wall against exact solutions."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shinku.constants import C_LIGHT
from shinku.hamon.impedance import frequency_range, skin_depth, surface_impedance, wall_impedance
from shinku.hamon.loss import wall_loss_factor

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


def test_example(tmp_path):
    pytest.importorskip("matplotlib")
    subprocess.run([sys.executable, ROOT / "examples/hamon/impedance.py", tmp_path], check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True)
    assert (tmp_path / "impedance.png").exists()
