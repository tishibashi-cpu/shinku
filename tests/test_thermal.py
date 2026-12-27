import math

import numpy as np
import pytest

from shinku.constants import C_LIGHT
from shinku.kiryu.chamber import Chamber, circle
from shinku.kiryu.cli import InputError, run
from shinku.kiryu.model import Model
from shinku.kiryu.thermal import MU0, Outgassing, bunch_heating, fit_current, wall_loss_factor


def test_rate_against_temperature():
    q = Outgassing(2e-9, 66e3)
    assert q(293.15) == pytest.approx(2e-9)
    assert q.factor(303.15) == pytest.approx(
        math.exp(66e3 / 8.314462618 * (1 / 293.15 - 1 / 303.15)))
    assert q.factor(293.15 + q.warming(3.0)) == pytest.approx(3.0)
    assert q(np.array([290.0, 300.0])).shape == (2,)
    with pytest.raises(ValueError):
        q(-1.0)


def test_wall_loss_is_the_integral_of_the_impedance():
    b, sz, rho = 0.045, 6e-3, 1.7e-8
    w = np.linspace(0, 8 * C_LIGHT / sz, 400_001)
    z = np.sqrt(w * MU0 * rho / 2) / (2 * math.pi * b)          # skin resistance / circumference
    y = z * np.exp(-(w * sz / C_LIGHT)**2) / math.pi
    k = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(w)))
    assert wall_loss_factor(b, sz, rho) == pytest.approx(k, rel=1e-4)
    assert bunch_heating(2.0, 100, 1e5, k) == pytest.approx(4 * bunch_heating(1.0, 100, 1e5, k))


def test_fit_finds_both_parts():
    rng = np.random.default_rng(1)
    i, n = rng.uniform(0.2, 2.0, 3000), rng.choice([500, 1000, 2000], 3000)
    g = rng.integers(0, 3, 3000)
    p = 1e-8 + np.array([4e-8, 2e-8, 1e-8])[g] * i + 5e-3 * (i**2 / n)**2
    f = fit_current(i, p * rng.normal(1, 0.03, 3000), n, g)
    assert f.photon == pytest.approx([4e-8, 2e-8, 1e-8], rel=0.05)
    assert f.thermal == pytest.approx(5e-3, rel=0.03)
    assert f.base == pytest.approx(1e-8, rel=0.1)
    assert f.share(2.0, 500, 2) == pytest.approx(3.2e-7 / 3.4e-7, rel=0.03)
    q = fit_current(i, 1e-8 + 4e-8 * i)
    assert q.heat(2.0) < 1e-10
    with pytest.raises(ValueError):
        fit_current([1.0, 1.0, 1.0, 1.0], [1e-8] * 4)


def test_warm_part_in_a_model_and_in_a_file():
    c = Chamber(24)
    c.pipe("a", circle(0.1), 0.2, ends=("pump", None))
    q = Outgassing(1e-9, 66e3)

    def total(rate):
        m = Model(c, 0.03, 256).pump("p", "pump", sticking=0.5).outgassing({"a": {"H2O": rate}})
        return m.solve().wall("H2O").mean()
    assert total(q(310.0)) / total(q(293.15)) == pytest.approx(q.factor(310.0))
    d = {"model": {"size": 0.03, "rays": 256, "n_arc": 24},
         "part": [{"name": "a", "shape": 0.1, "length": 0.2, "ends": ["pump", ""]}],
         "pump": [{"tag": "pump", "sticking": 0.5}],
         "gas": [{"tag": "a", "rate": {"H2O": 1e-9}, "energy": 66, "temperature": 310.0}]}
    assert run(d)[1].wall("H2O").mean() == pytest.approx(total(q(310.0)), rel=1e-6)
    del d["gas"][0]["energy"]
    with pytest.raises(InputError, match="warm surface"):
        run(d)
