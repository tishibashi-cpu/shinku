"""Along a ``shinku.kiryu.line.Line``: gas that depends on the pressure itself, through ions and the
temperature of the wall, and cleaning of the wall place by place (docs/research.md)."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, eigs, splu

from .._check import array as _array
from ..constants import E_CHARGE, K_BOLTZMANN
from .vacuum import _matrix


class Equilibrium(NamedTuple):
    """Result of ``equilibrium``."""

    pressure: np.ndarray      # per cell [Pa]
    temperature: np.ndarray   # per cell [K]
    steps: int                # iterations


class Forecast(NamedTuple):
    """Result of ``forecast``; arrays are intervals x cells."""

    dose: np.ndarray          # at the end of each interval
    yields: np.ndarray        # mean yield of the interval, in the unit of eta
    pressure: np.ndarray      # at that yield [Pa]
    loss: np.ndarray | None   # weights @ pressure per interval, or None
    taken: np.ndarray | None = None   # gas in the getters at the end of each interval [Pa m³]


def ion_feedback(line, eta, sigma):
    """Gas that ions free from the wall, per pressure and beam current [m³/s/A], for each cell:
    eta sigma L / e. eta: molecules per ion that hits the wall; sigma: cross section for
    ionization by the beam [m²]; one or one per cell."""
    shape = line.s.shape
    return _array(eta, shape) * _array(sigma, shape) * line.length / E_CHARGE


def critical_current(line, ion):
    """Beam current [A] at which the pressure has no limit, when the wall gives off
    I * ion * p. ion: [m³/s/A] per cell (``ion_feedback``). inf without ions."""
    b = _array(ion, line.s.shape)
    lu = splu(_matrix(line))
    if not b.any():
        return np.inf
    if len(b) <= 3:
        rho = np.max(np.linalg.eigvals(lu.solve(np.diag(b))).real)
    else:
        op = LinearOperator((b.size, b.size), matvec=lambda x: lu.solve(b * x), dtype=float)
        rho = eigs(op, k=1, which="LR", return_eigenvectors=False, v0=np.ones_like(b))[0].real
    if rho <= 0 or not np.isfinite(rho):
        raise ArithmeticError("cannot determine feedback limit")
    return 1 / rho


def equilibrium(
    line,
    current,
    heat,
    *,
    ion=0.0,
    thermal=0.0,
    activation=0.0,
    reference=293.15,
    photon_load=0.0,
    yield_slope=0.0,
    relax=0.5,
    rtol=1e-8,
    steps=300,
) -> Equilibrium:
    """Pressure and wall temperature that belong together, steady state, one gas.

    current: [A], for the ions only; the other arguments must belong to the same current. heat: a
    function that takes the pressures [Pa] and returns the temperatures of the wall [K]. The gas
    [Pa m³/s per cell] is the fixed one of the line, plus

    ``current * ion * p``  from ions; ion as in ``critical_current``
    ``thermal * exp(activation * (1/reference - 1/T))``  thermal outgassing, given at the
        temperature reference [K]; activation: energy / k [K]
    ``photon_load * exp(yield_slope * (T - reference))``  from light; yield_slope [1/K]

    relax, rtol, steps: of the iteration, which starts from the wall at reference. Raises ValueError
    above the critical current, and RuntimeError when no solution is found: a runaway, or a relax
    that is too large. That a solution exists does not show that it is stable.
    """
    i = float(_array(current, positive=False))
    if not 0 < relax <= 1 or not 0 < rtol < 1:
        raise ValueError("invalid relaxation or tolerance")
    if i >= critical_current(line, ion):
        raise ValueError("linear feedback limit reached")
    shape = line.s.shape
    b = _array(ion, shape)
    lu = splu((_matrix(line) - diags(i * b)).tocsc())
    base = _array(reference, shape, True)
    q = _array(thermal, shape)
    photons = _array(photon_load, shape)
    beta = _array(activation, shape)
    slope = _array(yield_slope, shape)
    p = lu.solve(line.gas + q + photons)
    for step in range(1, steps + 1):
        t = _array(heat(p.copy()), shape, True)
        with np.errstate(over="ignore", invalid="ignore"):
            load = (
                line.gas + q * np.exp(beta * (1 / base - 1 / t)) + photons * np.exp(slope * (t - base))
            )
        if not np.isfinite(load).all():
            raise RuntimeError(f"the pressure runs away with the temperature ({t.max():.4g} K)")
        target = _array(lu.solve(load))
        if np.allclose(target, p, rtol=rtol, atol=0):
            return Equilibrium(p, t, step)
        p = p + relax * (target - p)
    raise RuntimeError(f"no steady state found in {steps} steps ({t.max():.4g} K at the end)")


def forecast(
    line,
    flux,
    duration,
    eta,
    scale,
    alpha,
    *,
    dose=0.0,
    retain=1.0,
    speed_factor=1.0,
    temperature=293.15,
    weights=None,
    getter=None,
    capacity=None,
    taken=0.0,
    activated=False,
) -> Forecast:
    """Pressure over a history of operation, with the dose of every cell counted by itself.

    The yield falls as eta (1 + dose/scale)^-alpha. flux: intervals x cells, constant in each
    interval; duration [s]. Photons per metre of chamber, as ``shinku.kiryu.gas.Yield`` has them:
    flux [1/s/m], dose and scale (d0) [1/m], eta = eta0 * line.length [m]. Per area: flux
    [1/s/m²], dose and scale [1/m²], eta in molecules per photon times the lit area [m²].

    dose: before the start. At the start of an interval the dose is multiplied by retain (0: a new
    chamber; 1: nothing happened) and the speeds of the line by speed_factor, which holds for this
    interval only; both intervals x cells, or (intervals, 1). temperature: at which molecules are
    turned into Pa m³ [K]. weights: as in ``sensitivity``, for the loss.

    getter: speed of fresh getters [m³/s], besides the pumps of the line. It falls as
    exp(-taken/capacity) with the gas they have taken up [Pa m³]; taken: before the start. Where
    activated (intervals x cells, or (intervals, 1)) is true, they are fresh again at the start of the
    interval. The gas set free by the heating is not included. speed_factor leaves getters alone.

    The yield is the exact mean over each interval, and the pressure the steady one for it; a pump-down
    is not included. While getters fill, the pressure is held constant within an interval, so
    take intervals in which their speed changes little. The gas of the line stays as it is."""
    f = _array(flux)
    if f.ndim != 2 or not len(f) or f.shape[1] != len(line.s):
        raise ValueError("flux must be intervals by cells")
    dt = _array(duration, (len(f),), True)
    d = _array(dose, line.s.shape)
    a = _array(alpha, line.s.shape)
    d0 = _array(scale, line.s.shape, True)
    y = _array(eta, line.s.shape)
    t = _array(temperature, f.shape, True)
    keep = _array(retain, f.shape)
    speed = _array(speed_factor, f.shape)
    if np.any(keep > 1):
        raise ValueError("retain must be from 0 to 1")
    if (getter is None) != (capacity is None):
        raise ValueError("getter and capacity go together")
    if getter is None:
        if np.any(activated) or np.any(taken):
            raise ValueError("activated and taken need getter")
        fresh = np.zeros(line.s.shape)
    else:
        fresh = _array(getter, line.s.shape)
        full = _array(capacity, line.s.shape, True)
        filled = _array(taken, line.s.shape) / full
        renew = np.broadcast_to(np.asarray(activated, bool), f.shape)
        amount = np.empty_like(f)
    matrix = _matrix(line)
    doses, yields, pressures = (np.empty_like(f) for _ in range(3))
    for j, phi in enumerate(f):
        d = d * keep[j]
        delta = phi * dt[j]
        u = delta / (d + d0)
        v = (1 - a) * np.log1p(u)
        mean = np.divide(np.expm1(v), v, out=np.ones_like(v), where=v != 0)
        mean *= np.divide(np.log1p(u), u, out=np.ones_like(u), where=u != 0)
        yields[j] = y * (1 + d / d0) ** (-a) * mean
        doses[j] = d = _array(d + delta)
        if not np.any(line.speed * speed[j] + fresh > 0):
            raise ValueError("no active pump in interval")
        base = matrix + diags(line.speed * (speed[j] - 1))
        gas = line.gas + K_BOLTZMANN * t[j] * phi * yields[j]
        if getter is None:
            pressures[j] = _array(splu(base.tocsc()).solve(gas))
            continue
        filled = np.where(renew[j], 0.0, filled)
        pressures[j], filled = _fill(base, gas, fresh, filled, full, dt[j])
        amount[j] = filled * full
    loss = None if weights is None else np.sum(pressures * _array(weights, f.shape), axis=1)
    return Forecast(doses, yields, pressures, loss, None if getter is None else amount)


def _fill(base, gas, fresh, filled, full, dt):
    """Pressure, and taken/capacity at the end, of an interval with getters that fill. At constant p,
    dx/dt = S exp(-x) p / C gives x1 = x0 + ln(1 + S exp(-x0) p dt / C), and the getters take
    C (x1 - x0) / dt. The balance is concave in p, so Newton's method from 0 rises to the solution."""
    speed = fresh * np.exp(-filled)
    p = np.zeros_like(gas)
    for _ in range(100):
        u = speed * p * dt / full
        left = gas - base @ p - full * np.log1p(u) / dt
        step = splu((base + diags(speed / (1 + u))).tocsc()).solve(left)
        p = np.maximum(p + step, 0)
        if np.all(np.abs(step) <= 1e-12 * np.max(p)):
            return _array(p), filled + np.log1p(speed * p * dt / full)
    raise ValueError("the filling of the getters did not converge")
