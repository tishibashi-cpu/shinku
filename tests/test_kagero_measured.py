"""Loss rates and their separation, on invented records."""
import numpy as np
import pytest

from shinku.kagero.measured import decay_points, fit, gas_factor, loss_rates, matched_ratio, separate


def test_rates_between_injections():
    """Top-up: 12 s of decay, 5 s of filling."""
    tau, dt = 600.0, 1.0
    c, x = [], 100.0
    for k in range(400):
        x = x * np.exp(-dt / tau) if k % 17 < 12 else x + 0.5
        c.append(x)
    r = loss_rates(np.arange(400.0), c)
    assert len(r["rate"]) > 20
    assert np.allclose(r["rate"], 1 / tau, rtol=1e-6)


def test_rates_of_a_decay_with_noise_and_a_dump():
    t = np.arange(900.0)
    c = 50 * np.exp(-t / 3000) + np.random.default_rng(1).normal(0, 1e-3, 900)
    c[700:] = 0
    r = loss_rates(t, c, minimum=1.0, noise=0.01)
    assert r["points"].sum() > 650 and r["current"].min() > 1
    assert np.average(r["rate"], weights=r["points"]) == pytest.approx(1 / 3000, rel=0.02)
    assert len(loss_rates(t, np.zeros(900))["rate"]) == 0
    with pytest.raises(ValueError):
        loss_rates([0, 0, 1], [3, 2, 1])


def test_separation_and_factor():
    ey = np.array([25, 50, 100, 25, 50, 100.])
    s = ["narrow"] * 3 + ["wide"] * 3
    gas = np.array([1.0] * 3 + [0.6] * 3)
    noise = np.array([1, -2, 1, -1, 2, -1]) * 1e-3
    fit = separate(12 / np.sqrt(ey) + 1.5 * gas + 0.4 + noise, ey, s)
    assert fit.touschek == pytest.approx(12, rel=0.01)
    d, e = fit.difference("narrow", "wide")
    assert abs(d - 0.6) < 4 * e and e < 0.01 and fit.error("wide") > 0
    f, other = gas_factor((fit.rest["narrow"], fit.rest["wide"]), (1.0, 0.6))
    assert f == pytest.approx(1.5, rel=0.02) and other == pytest.approx(0.4, abs=0.03)
    with pytest.raises(ValueError):
        separate([1, 2, 3, 4], [25, 25, 25, 25])
    with pytest.raises(ValueError):
        gas_factor((2, 1), (1, 1))


def test_decay_points():
    """One value a minute: injection, a second beam, a gap and a missing value."""
    t = 60.0 * np.arange(60)
    c = 100 * np.exp(-t / 3000)
    c[20:] *= 1.05                              # injection between 19 and 20
    c[30] = np.nan
    t[45:] += 600                               # a gap after 44; the lifetime there is wrong
    other = np.zeros(60)
    other[50:] = 5
    p = decay_points(t, c, other=other, other_maximum=1)
    out = {0, 19, 20, 29, 30, 31, 44, 45, *range(49, 60)}
    assert set(p["index"]) == set(range(60)) - out
    assert np.allclose(p["rate"], 1 / 3000)
    assert len(decay_points(t, c, shortest=4000)["rate"]) == 0
    assert decay_points(t, c, minimum=80)["current"].min() > 80
    with pytest.raises(ValueError):
        decay_points([0, 1, 1], [3, 2, 1])


def test_fit_of_two_terms():
    rng = np.random.default_rng(1)
    g, q = rng.uniform(1e-6, 3e-6, 400), rng.uniform(2e-4, 6e-4, 400)
    r = 1.4 * g + 2.0 * q
    f = fit(r, g, q)
    assert (f.gas, f.touschek, f.r2) == pytest.approx((1.4, 2.0, 1.0))
    noisy = [fit(r + 1e-5 * rng.standard_normal(400), g, q) for _ in range(100)]
    pull = [(v.touschek - 2.0) / v.errors[1] for v in noisy]
    assert abs(np.mean(pull)) < 0.35 and 0.75 < np.std(pull) < 1.3
    with pytest.raises(ValueError, match="proportional"):
        fit(r, g, 3 * g)
    with pytest.raises(ValueError, match="zero"):
        fit(r, g, 0 * g)


def test_matched_ratio():
    """Loss 1.2 times higher at the same conditions, but measured at other currents."""
    g = np.random.default_rng(2)
    before, now = ({"current": g.uniform(a, b, n), "bunch": g.uniform(0.2, 0.6, n)}
                   for a, b, n in ((100, 1000, 3000), (300, 1500, 90)))

    def loss(c):
        return 1e-5 * c["current"] + 0.2 * c["bunch"]

    decay = np.repeat(np.arange(9), 10)
    m = matched_ratio(1.2 * loss(now), now, loss(before), before,
                      {"current": 0.1, "bunch": 0.05}, decay)
    assert m.ratio == pytest.approx(1.2, rel=0.02) and m.low <= m.ratio <= m.high
    assert m.used < 90 and len(m.groups) == 9      # nothing to compare with above 1100
    with pytest.raises(ValueError, match="no point"):
        matched_ratio([1.0], {"current": [1e5]}, loss(before), before, {"current": 0.1})
    with pytest.raises(ValueError, match="within"):
        matched_ratio([1.0], {}, [1.0], {}, {})
