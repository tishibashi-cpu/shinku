"""``shinku.research`` (docs/research.md) and importance sampling in ``reflect_light``: known solutions,
derivatives, statistics, and wrong input."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom

import shinku
from shinku.constants import E_CHARGE, K_BOLTZMANN
from shinku.kagero.scatter import bremsstrahlung
from shinku.kiryu.gas import Yield
from shinku.kiryu.line import Line
from shinku.kosen.reflect import Surface, importance_from, reflect_light
from shinku.research.diagnostics import diagnose, ensemble, risk
from shinku.research.dynamics import critical_current, equilibrium, forecast, ion_feedback
from shinku.research.vacuum import (
    Gas,
    Observation,
    allocate,
    loss_weights,
    reconstruct,
    select_gauges,
    sensitivity,
)
from test_reflect import _box, _constant, _hits

ROOT = Path(__file__).parents[1]
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def ring(n=5):
    return Line(np.arange(n + 1), 0.5, ring=True).pump(0.2, (0, n)).source(1e-8, 1.2)


# ---- vacuum ----

TRUTH = np.array([1.2, 0.7, 1.5])


def experiment():
    """Two gases with unknown loads and a shared pump: two gauges, an RGA and the gas loss rate."""
    gases, observed = [], 0
    for j, name in enumerate(["N2", "H2"]):
        line = Line(np.arange(5), [0.2, 0.75][j], ring=True).pump(0.08, 0)
        q, s = np.zeros((4, 3)), np.zeros((4, 3))
        q[:, j] = 1e-9 * np.array([1, 2, 1, 4])
        s[2, 2] = 0.06
        h = np.vstack([np.eye(4)[[0, 2]] * [1.0, 0.45][j], np.eye(4)[1] * j,
                       loss_weights(line, bremsstrahlung(0.02, name))])
        gases.append(Gas(line, q, s, h))
        a = Line(np.arange(5), line.duct, ring=True)
        a.speed, a.gas = line.speed + s @ TRUTH, q @ TRUTH
        observed = observed + h @ a.solve()
    return Observation(gases, observed, observed * 0.02)


def test_reconstruct_finds_the_parameters_from_any_start():
    q = experiment()
    for start in (np.ones(3), [0.01, 10, 30], [10, 0.1, 0.01]):
        fit = reconstruct([q], start)
        np.testing.assert_allclose(fit.x, TRUTH, rtol=1e-5)
        both = reconstruct([q], start, prior=1.0, prior_error=0.5)
        if start[0] == 1:
            first = both.x
        np.testing.assert_allclose(both.x, first, rtol=1e-4)    # the start is not the prior
    assert fit.identifiable and fit.data_rank == 3
    np.testing.assert_allclose(fit.predictions[0], q.data, rtol=1e-5)
    assert np.all(both.std < fit.std)


def test_reconstruct_errors():
    q, rng = experiment(), np.random.default_rng(1)
    clean, x = q.data, []
    std = reconstruct([q], np.ones(3)).std
    for _ in range(200):
        q.data = clean + q.error * rng.standard_normal(4)
        x.append(reconstruct([q], np.ones(3)).x)
    np.testing.assert_allclose(np.std(x, axis=0), std, rtol=0.15)
    np.testing.assert_allclose(np.mean(x, axis=0), TRUTH, atol=4 * std.max() / 200**0.5)


def test_too_few_readings():
    q = experiment()
    for gas in q.gases:
        gas.response = gas.response[:1]
    q.data, q.error = q.data[:1], q.error[:1]
    fit = reconstruct([q], np.ones(3), prior=1.0, prior_error=1.0)
    assert fit.data_rank == 1 and not fit.identifiable
    assert np.all(np.isinf(fit.data_std)) and np.all(fit.std <= 1)
    for wrong in (dict(prior=1.0), dict(prior_error=1.0), dict(prior=1.0, prior_error=0.0)):
        with pytest.raises(ValueError):
            reconstruct([q], np.ones(3), **wrong)


def test_loss_weights():
    whole, sigma = ring(), 1e-28
    # the same pressure everywhere: sigma c n
    want = sigma * 299792458 * 1e-7 / (K_BOLTZMANN * 293.15)
    assert loss_weights(whole, sigma) @ np.full(5, 1e-7) == pytest.approx(want)
    part = Line(np.arange(6), 0.5)
    with pytest.raises(ValueError, match="circumference"):
        loss_weights(part, sigma)
    assert loss_weights(part, sigma, circumference=50).sum() == pytest.approx(want / 1e-7 / 10)


@pytest.mark.parametrize("kind", ["speed", "gas"])
def test_sensitivity_is_the_derivative(kind):
    line, w = ring(), np.arange(5.0)
    r = sensitivity(line, w)
    np.testing.assert_allclose(r.pressure, line.solve())
    step = 1e-6 if kind == "speed" else 1e-12
    for i in range(5):
        before = line.solve()
        getattr(line, kind)[i] += step
        numeric = w @ (line.solve() - before) / step
        getattr(line, kind)[i] -= step
        assert numeric == pytest.approx((r.by_gas if kind == "gas" else r.by_speed)[i], rel=1e-5)


def test_allocate_is_the_best():
    line = ring()
    speeds = allocate(line, 1.0, 0.1, [0, 1])
    assert speeds.sum() == pytest.approx(0.1) and speeds[2:].sum() == 0
    for x in np.linspace(0, 0.1, 21):
        assert (sensitivity(line, 1.0, speeds).loss
                <= sensitivity(line, 1.0, [x, 0.1 - x, 0, 0, 0]).loss * (1 + 1e-9))
    # many places: the last m^3/s helps equally wherever there is a new pump, and less elsewhere
    line = Line(np.arange(61), 0.05, ring=True).pump(0.02, (0, 60))
    line.gas[:] = 1e-9 * np.random.default_rng(1).random(60)**4
    more = allocate(line, 1.0, 0.5)
    g, used = sensitivity(line, 1.0, more).by_speed, more > 1e-6
    np.testing.assert_allclose(g[used], g[used].mean(), rtol=1e-3)
    assert np.all(g[~used] >= g[used].mean() * (1 + 1e-3)) and 0 < used.sum() < 60


def test_allocate_with_limits():
    line = ring()
    assert allocate(line, 1.0, 0.1, [0, 1, 2], limit=0.04).max() <= 0.04 * (1 + 1e-9)
    np.testing.assert_allclose(allocate(line, 1.0, 0.1, [0, 3], limit=[0.02, 0.08])[[0, 3]],
                               [0.02, 0.08])
    with pytest.raises(ValueError, match="less than the budget"):
        allocate(line, 1.0, 0.1, [0, 1], limit=0.04)
    with pytest.raises(ValueError):
        allocate(line, 1.0, 0.1, [0, 0])


def test_select_gauges():
    ids, std = select_gauges([[10, 0], [9, 0], [0, 5]], 2, 1)
    assert ids == [0, 2]
    np.testing.assert_allclose(std, 1 / np.sqrt([101, 26]))
    assert select_gauges([[10, 0], [0, 5]], 1, 1, existing=[[100, 0]])[0] == [1]


# ---- dynamics ----

@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_critical_current_without_flow_along_the_line(n):
    line = Line(np.arange(n + 1), 0.3, ring=True).pump(0.2, (0, n)).source(0.1, (0, n))
    assert critical_current(line, 0.05) == pytest.approx(4)
    assert np.isinf(critical_current(line, 0))
    r = equilibrium(line, 2, lambda x: 300 + x, ion=0.05)
    np.testing.assert_allclose(r.pressure, 1.0)
    np.testing.assert_allclose(r.temperature, 301.0)
    with pytest.raises(ValueError):
        equilibrium(line, 5, lambda x: 300, ion=0.05)


def test_critical_current_between_pumps():
    """(eta I)_crit = pi^2 c e / (sigma L^2): c conductance times length, L between the pumps."""
    length, c, eta, sigma = 8.0, 0.03, 2.0, 1.5e-22
    line = Line(np.linspace(0, length, 801), c).pump(1e5, 0).pump(1e5, length)
    want = np.pi**2 * c * E_CHARGE / (eta * sigma * length**2)
    assert critical_current(line, ion_feedback(line, eta, sigma)) == pytest.approx(want, rel=4e-3)


def test_equilibrium_solves_the_equations():
    n, rng = 8, np.random.default_rng(1)
    line = Line(np.arange(n + 1), 0.1).pump(0.05, 0.5).pump(0.1, 6.5)
    line.gas[:] = 1e-9 * rng.random(n)
    ion, q, light = 0.004 * rng.random(n), 1e-9 * rng.random(n), 2e-9 * rng.random(n)
    warm = 2e6 * rng.random((n, n))
    r = equilibrium(line, 2.0, lambda p: 296.15 + warm @ p, ion=ion, thermal=q, activation=9000.0,
                    photon_load=light, yield_slope=0.01)
    np.testing.assert_allclose(r.temperature, 296.15 + warm @ r.pressure)
    gas = (line.gas + 2 * ion * r.pressure + q * np.exp(9000 * (1 / 293.15 - 1 / r.temperature))
           + light * np.exp(0.01 * (r.temperature - 293.15)))
    np.testing.assert_allclose(line.matrix() @ r.pressure, gas, rtol=1e-6)


def test_runaway():
    line = ring()
    with pytest.raises(RuntimeError, match="runs away|no steady state"):
        equilibrium(line, 0, lambda p: 293.15 + 1e9 * p, thermal=1e-8, activation=3000,
                    yield_slope=1.0, photon_load=1e-8)
    with pytest.raises(RuntimeError, match="no steady state"):
        equilibrium(line, 0, lambda x: 320, thermal=0.01, activation=3000, steps=1)


@pytest.mark.parametrize("alpha", [0.0, 0.8, 1.0, 1.0000001, 1.7])
@pytest.mark.parametrize("before, more", [(0, 1e-6), (5, 3), (1e4, 1e-3), (0, 1e5)])
def test_forecast_mean_yield(alpha, before, more):
    line = Line([0, 1], 1.0, ring=True).pump(1, 0)
    r = forecast(line, [[more]], [1.0], 1.0, 1.0, alpha, dose=before)
    # in the logarithm of the dose, which the integral needs over many decades
    want = quad(lambda t: (1 + before + more * np.expm1(t * np.log1p(more)) / more)**-alpha
                * np.exp(t * np.log1p(more)) * np.log1p(more) / more, 0, 1, epsabs=0, epsrel=1e-10)[0]
    assert r.yields[0, 0] == pytest.approx(want, rel=1e-7)
    assert r.dose[0, 0] == pytest.approx(before + more)


def test_forecast_history():
    line = ring()
    r = forecast(line, [[1] * 5, [0] * 5, [1] * 5], 1, 1, 1, 0.8, retain=[[1], [1], [0]], weights=1,
                 speed_factor=[[1], [1], [2]])
    np.testing.assert_allclose(r.dose, 1)               # the stop keeps the dose, a new wall has none
    np.testing.assert_allclose(r.yields[0], r.yields[2])
    np.testing.assert_allclose(r.pressure[1], line.solve())
    np.testing.assert_allclose(r.loss, r.pressure.sum(axis=1))
    assert np.all(r.pressure[2] < r.pressure[0])
    # split into steps, the mean is the same
    parts = forecast(line, np.ones((10, 5)), 0.1, 1, 1, 0.8)
    np.testing.assert_allclose(parts.yields.mean(axis=0), r.yields[0])
    with pytest.raises(ValueError):
        forecast(line, np.ones((1, 5)), 1, 1, 1, 0.8, retain=1.5)


def test_forecast_getters_fill():
    """One cell: x + e^x S/G = S/G + (gas let in) / C exactly, for getters G and other pumps S."""
    line = Line([0, 1], 1.0, ring=True).pump(0.5, 0)
    g, c, n = 2.0, 3.0, 2000
    unit = 1 / (K_BOLTZMANN * 293.15)                       # eta for 1 Pa m^3/s at flux 1
    on = np.zeros((n, 1), bool)
    on[n // 2] = True
    r = forecast(line, np.ones((n, 1)), 20 / n, unit, 1, 0, getter=g, capacity=c, activated=on)
    x = r.taken[:, 0] / c
    let = np.arange(1, n // 2 + 1) * 20 / n
    np.testing.assert_allclose(x[:n // 2] + np.exp(x[:n // 2]) * 0.5 / g, 0.5 / g + let / c, rtol=1e-3)
    np.testing.assert_allclose(r.taken[n // 2:], r.taken[:n // 2], rtol=1e-9)      # fresh again
    assert r.pressure[0, 0] == pytest.approx(1 / 2.5, rel=1e-2)
    assert np.all(np.diff(r.pressure[:n // 2, 0]) > 0)
    # what is let in is pumped away or in the getters
    assert 0.5 * r.pressure[:n // 2].sum() * 20 / n + r.taken[n // 2 - 1, 0] == pytest.approx(10)


def test_forecast_getters_along_a_line():
    line = ring()
    kw = dict(flux=np.ones((3, 5)), duration=1, eta=1e20, scale=1, alpha=0.5)
    # so large a capacity that they never fill: ordinary pumps
    pumps = ring().pump(0.2, 2.5)
    where = pumps.speed - line.speed
    r = forecast(line, **kw, getter=where, capacity=1e9)
    np.testing.assert_allclose(r.pressure, forecast(pumps, **kw).pressure, rtol=1e-6)
    # full from the start: as if there were none
    r = forecast(line, **kw, getter=where, capacity=1e-3, taken=1.0)
    np.testing.assert_allclose(r.pressure, forecast(line, **kw).pressure, rtol=1e-6)
    assert forecast(line, **kw).taken is None
    for bad in (dict(getter=1), dict(capacity=1), dict(activated=True), dict(taken=1),
                dict(getter=1, capacity=0)):
        with pytest.raises(ValueError):
            forecast(line, **kw, **bad)


def test_forecast_with_a_yield_of_kiryu():
    """Far above d0 both laws are the same; photons per metre, as in ``Yield``."""
    line, y = ring(), Yield(1e-3, 0.8, 1e20)
    r = forecast(line, np.full((1, 5), 1e17), 1.0, y.eta0 * line.length, y.d0, y.alpha, dose=1e24)
    np.testing.assert_allclose(r.yields, y(1e24), rtol=1e-4)
    gas = K_BOLTZMANN * 293.15 * 1e17 * y(1e24) * line.length + line.gas
    np.testing.assert_allclose(line.matrix() @ r.pressure[0], gas, rtol=1e-4)


# ---- diagnostics ----

def test_risk():
    r = risk([[1, 3], [2, 3], [3, 4]], [2, 5])
    np.testing.assert_allclose(r["probability"], [1 / 3, 0])
    assert r["lower"][1] == 0 and r["upper"][1] == pytest.approx(1.96**2 / (3 + 1.96**2), rel=1e-3)
    with pytest.raises(ValueError):
        risk([[np.nan]], 1)


@pytest.mark.parametrize("n", [5, 30])
def test_risk_interval_holds_the_truth(n):
    """In 95 % of all cases, on the average over the true probability."""
    k = np.arange(n + 1)
    r = risk(np.arange(n)[:, None] < k, np.full(n + 1, 0.5))        # k of n above the limit
    np.testing.assert_allclose(r["probability"], k / n)
    p = np.linspace(0.005, 0.995, 100)[:, None]
    held = np.sum(binom.pmf(k, n, p) * ((r["lower"] <= p) & (p <= r["upper"])), axis=1)
    assert held.mean() == pytest.approx(0.95, abs=0.012)


def test_diagnose():
    z, d = diagnose([[1.0, 2], [0, 0], [1, 2], [1, 2]], 0, 0.1, {"a": [1, 2], "b": [2, -1]})
    np.testing.assert_array_equal(d["a"]["alert"], [False, False, False, True])
    np.testing.assert_allclose(d["a"]["amplitude"], [1, 0, 1, 1])
    assert not d["b"]["alert"].any()
    np.testing.assert_allclose(d["a"]["residual_chi2"], 0, atol=1e-23)
    with pytest.raises(ValueError):
        diagnose(z, z, 0, {"x": [1, 2]})


def test_diagnose_without_a_cause_and_with_gaps():
    x = np.random.default_rng(3).standard_normal((50000, 12))
    x[:, 5] = np.nan
    x[7] = np.nan
    z, d = diagnose(x, 0, 1, {"a": np.arange(12.0), "only 5": np.eye(12)[5]}, threshold=2,
                    persistence=1)
    assert d["a"]["score"].std() == pytest.approx(1, abs=0.02)
    assert d["a"]["alert"].mean() == pytest.approx(0.02275, abs=0.003)
    assert np.isnan(z[7]).all() and d["a"]["score"][7] == 0
    assert not d["only 5"]["alert"].any()


@sad
def test_ensemble():
    lattice = shinku.Lattice(ROOT / "examples/tutorial/ring.sad", "RING")
    groups = [dict(elements=["QF"], dx=1e-4, dy=1e-4, k1=0.0, roll=0.0)]

    def orbit(r, rng):
        return np.abs(r.table.orbit[:, [0, 2]]).max(axis=0)

    r = ensemble(lattice, groups, [3, 4], orbit, 1e-6)
    assert r["seeds"] == [3, 4] and r["samples"].shape == (2, 2) and not r["unstable"]
    assert np.all(r["samples"] > 1e-5) and r["samples"][0, 0] != r["samples"][1, 0]

    # commands instead of groups; quadrupoles 80 % too strong leave no stable ring
    def text(seed):
        return "DK ADD UNIFORM 0.8 Q*;" if seed == 1 else ""

    r = ensemble(lattice, text, [0, 1], orbit, 1e-6, skip_unstable=True)
    assert r["seeds"] == [0] and list(r["unstable"]) == [1]
    with pytest.raises(RuntimeError, match="seed 1"):
        ensemble(lattice, text, [1], orbit, 1e-6)


# ---- importance sampling ----

def two_rays():
    """In a box, one ray to each side."""
    wall = _box(10.0, 1.0, 1.0)
    return wall, _hits(wall, [[0.1, 0.5, 0.5]] * 2, [[1.0, -0.5, 0], [1.0, 0.5, 0]])


def test_importance():
    wall, h = two_rays()
    h.energy = np.full(2, 1e3)
    h.photons = h.power / (1e3 * E_CHARGE)

    def run(w):
        return reflect_light(h, wall, Surface(_constant(0.5)), n_photons=2000, importance=w,
                             max_reflections=1, roulette=0.0)

    a, b = run(None), run([9, 1])
    np.testing.assert_array_equal(a.power, run([3, 3]).power)
    assert (b.ray == 0).sum() == 1800
    assert a.power.sum() == pytest.approx(b.power.sum())
    np.testing.assert_allclose(np.bincount(b.ray[b.history], weights=b.power), [0.25, 0.25])
    for wrong in ([0, 1], [1], [1, np.nan], [1, 1e-11]):
        with pytest.raises(ValueError):
            run(wrong)


def test_importance_with_a_spectrum():
    wall, h = two_rays()
    h.power[1] *= 0.25
    h.photons[1] *= 0.25
    r = reflect_light(h, wall, Surface(_constant(0.5)), n_photons=30000, importance=[1, 4],
                      max_reflections=1, batch=8000)
    assert np.mean(r.ray == 1) == pytest.approx(0.5, abs=0.002)
    for weight, expected in [(r.power, h.power), (r.photons, h.photons)]:
        np.testing.assert_allclose(np.bincount(r.ray[r.history], weights=weight), expected * 0.25,
                                   rtol=0.04)


def test_importance_from_a_pilot():
    """The weak ray alone lights the target: nearly all photons should start there."""
    wall, h = two_rays()
    h.power[1] *= 1e-2
    h.energy = np.full(2, 1e3)                  # single photons: no table of a spectrum
    h.photons = h.power / (1e3 * E_CHARGE)
    # after one reflection, scattered by the rough wall, only light of ray 1 is on the side y = 0
    options = dict(max_reflections=1, roulette=0.0)
    surface = Surface(_constant(0.5), sigma=1e-6, corr=1e-4)

    def run(seed, w=None):
        r = reflect_light(h, wall, surface, n_photons=2000, seed=seed, importance=w, **options)
        return r, r.point[:, 1] < 0.5

    pilot, target = run(100)
    for weight in ("power", "photons"):
        w = importance_from(pilot, target, [0, 1], weight, floor=0.01)
        np.testing.assert_allclose(w, [0.01, 1])
    np.testing.assert_allclose(importance_from(pilot, target, [0, 0]), 1)
    noise, mean = [], []
    for w in (None, w):
        v = [r.power[t & (r.point[:, 0] < 3.1)].sum() for r, t in (run(k, w) for k in range(30))]
        mean.append(np.mean(v))
        noise.append(np.std(v))
    assert noise[1] < 0.3 * noise[0]
    assert mean[0] == pytest.approx(mean[1], abs=4 * np.hypot(*noise) / 30**0.5) and mean[1] > 0
    with pytest.raises(ValueError, match="no light of the pilot"):
        importance_from(pilot, np.zeros(len(target), bool), [0, 1])
    with pytest.raises(ValueError, match="groups"):
        importance_from(pilot, target, [0])


def test_reconstruct_with_only_unknown_pumps_and_a_ratio():
    line = Line(np.linspace(0, 4, 9), 0.5)
    source, pump = np.zeros((8, 2)), np.zeros((8, 2))
    source[:, 0], pump[[1, 6], 1] = 1e-9, 1.0
    truth = Line(line.edges, 0.5).pump(0.2, line.s[1]).pump(0.2, line.s[6])
    truth.gas = 3 * source[:, 0]
    p = truth.solve()
    r = reconstruct([Observation([Gas(line, source, pump, np.eye(8))], p, 0.01 * p)], [1.0, 1.0])
    assert r.x == pytest.approx([3, 0.2], rel=1e-6)
    assert np.sqrt(np.diag(r.covariance)) == pytest.approx(r.std, rel=1e-6)
    # the ratio of gas and speed is known better than either of them
    d = np.array([1 / 3, -1 / 0.2])
    assert np.sqrt(d @ r.covariance @ d) < 0.5 * min(r.std / r.x)
    one = Gas(line, source, pump, np.eye(8)[:1])
    flat = reconstruct([Observation([one], p[:1], 0.01 * p[:1])], [3.0, 0.2])
    assert np.isnan(flat.covariance).all()
    with pytest.raises(ValueError, match="nothing pumps"):
        reconstruct([Observation([Gas(line, source, 0 * pump, np.eye(8))], p, p)], [1.0, 1.0])


# ---- examples ----

@pytest.mark.parametrize("name", ["gauges", "feedback", "temperatures", "derivatives", "impedance"])
def test_examples_without_sad(name, tmp_path):
    pytest.importorskip("matplotlib")
    subprocess.run([sys.executable, ROOT / f"examples/research/{name}.py", tmp_path], check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True)
    assert (tmp_path / f"{name}.png").exists()


def test_superkekb_examples_with_measurements(tmp_path):
    pytest.importorskip("matplotlib")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    for name in ("conditioning", "rga"):
        r = subprocess.run([sys.executable, ROOT / f"examples/superkekb/{name}.py", tmp_path],
                           check=True, env=env, capture_output=True, text=True)
        assert {"conditioning": "2026ab, all days", "rga": "4 of 6"}[name] in r.stdout
    assert (tmp_path / "superkekb_conditioning.png").exists()
    assert (tmp_path / "superkekb_bellows.png").exists()
