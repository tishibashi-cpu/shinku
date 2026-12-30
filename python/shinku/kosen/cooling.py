"""Cooling circuits: how the water divides between parallel branches, how warm it
gets along a beam pipe, and which flow a measured temperature corresponds to.

    mask = Section.rectangle(4e-3, 10e-3)
    hose = Section.round(10e-3)
    outer = [Piece(pipe, 4.0), Piece(mask, 0.2, loss=3.0), Piece(hose, 2.0, loss=4.0)]
    inner = [Piece(pipe, 4.0), Piece(hose, 2.0, loss=4.0)]
    flows, drop = split_flow(12.0, [outer, inner])           # [L/min], [Pa]
    water = WaterLine(flows[0], load.s, load.power)          # heated on its way
    model.channel(water_film(...).h, ..., temperature=water.at(s))

Lengths are in m, flows in L/min, pressures in Pa, temperatures in K above the
inlet. The friction factor is 64 / Re up to Re = 2300 and Haaland's formula (J.
Fluids Eng. 105, 89 (1983)) from Re = 4000. A linear blend between them
approximates the uncertain transition region and keeps pressure drop continuous.
Loss coefficients of bends, fittings and
of the entrance and exit are an input, and usually the least known one: vary
them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .water import DENSITY, HEAT_CAPACITY, viscosity

LPM = 1 / 60000.0                                    # L/min in m^3/s


def heat_capacity_rate(flow_lpm: float) -> float:
    """Power that warms the flow by 1 K [W/K]."""
    return DENSITY * HEAT_CAPACITY * LPM * flow_lpm


# ---- pressure drop --------------------------------------------------------------

@dataclass(frozen=True)
class Section:
    """Cross section of a channel: area [m^2] and wetted perimeter [m]."""
    area: float
    perimeter: float

    def __post_init__(self):
        if not (self.area > 0 and self.perimeter > 0):
            raise ValueError("area and perimeter must be positive")

    @classmethod
    def round(cls, diameter) -> "Section":
        """A round channel [m]."""
        return cls(math.pi * diameter**2 / 4, math.pi * diameter)

    @classmethod
    def rectangle(cls, width, height) -> "Section":
        """A rectangular channel [m]."""
        return cls(width * height, 2 * (width + height))

    @property
    def diameter(self) -> float:
        """Hydraulic diameter [m]."""
        return 4 * self.area / self.perimeter


@dataclass(frozen=True)
class Piece:
    """A part of a circuit: its length [m], the sum of its loss coefficients
    (bends, fittings; relative to the velocity in this section) and the
    roughness of its wall [m]."""
    section: Section
    length: float = 0.0
    loss: float = 0.0
    roughness: float = 2e-6

    def __post_init__(self):
        if self.length < 0 or self.loss < 0 or self.length + self.loss <= 0:
            raise ValueError("a piece needs a length or a loss, and neither can be negative")


def pressure_drop(flow_lpm: float, pieces: Piece | Sequence[Piece], celsius: float = 30.0) -> float:
    """Pressure drop [Pa] over pieces in series."""
    if flow_lpm < 0:
        raise ValueError("the flow must not be negative")
    if flow_lpm == 0:
        return 0.0
    total = 0.0
    for q in [pieces] if isinstance(pieces, Piece) else pieces:
        d = q.section.diameter
        v = flow_lpm * LPM / q.section.area
        re = DENSITY * v * d / viscosity(celsius)
        f = 64 / re
        if re > 2300:
            turbulent = (-1.8 * math.log10((q.roughness / d / 3.7) ** 1.11 + 6.9 / re)) ** -2
            f += min(1.0, (re - 2300) / 1700) * (turbulent - f)
        total += 0.5 * DENSITY * v**2 * (f * q.length / d + q.loss)
    return total


def split_flow(total_lpm: float, branches: Sequence[Sequence[Piece]],
               celsius: float = 30.0) -> tuple[np.ndarray, float]:
    """Flow in each of several parallel branches [L/min] and their common
    pressure drop [Pa], from the flow of all together."""
    if not total_lpm > 0 or not branches:
        raise ValueError("a positive flow and at least one branch are needed")

    def flow(branch, drop):
        return _bisect(lambda q: pressure_drop(q, branch, celsius) - drop, 0.0, total_lpm)

    high = max(pressure_drop(total_lpm, b, celsius) for b in branches)
    drop = _bisect(lambda p: sum(flow(b, p) for b in branches) - total_lpm, 0.0, high)
    q = np.array([flow(b, drop) for b in branches])
    q *= total_lpm / q.sum()
    for flow_lpm, branch in zip(q, branches):
        actual = pressure_drop(flow_lpm, branch, celsius)
        if not math.isclose(actual, drop, rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f"inconsistent branch pressure drop: {actual} vs {drop} Pa")
    return q, drop


def _bisect(f, lo, hi):
    """Root of a rising function; the end of the range if it is beyond it."""
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


# ---- temperature of the water -------------------------------------------------------

class WaterLine:
    """Temperature of water that takes up all the heat along its way.

    s, power: where the heat enters [m] and how much [W], in any order, such as
    ``load.s`` and ``load.power`` of ``wall_load``. inlet: temperature at the
    start. reverse: the water flows towards smaller s."""

    def __init__(self, flow_lpm, s, power, inlet=0.0, reverse=False):
        if not flow_lpm > 0:
            raise ValueError("the flow must be positive")
        s, p = (np.asarray(v, dtype=float).ravel() for v in np.broadcast_arrays(s, power))
        x = -s if reverse else s
        i = np.argsort(x, kind="stable")
        self._x, self._sum = x[i], np.concatenate([[0.0], np.cumsum(p[i])])
        self._sign = -1 if reverse else 1
        self.inlet, self.rate = float(inlet), heat_capacity_rate(flow_lpm)

    def at(self, s):
        """Temperature at s, with all the heat that entered before it."""
        k = np.searchsorted(self._x, self._sign * np.asarray(s, dtype=float), side="right")
        t = self.inlet + self._sum[k] / self.rate
        return float(t) if np.ndim(s) == 0 else t

    @property
    def outlet(self) -> float:
        """Temperature at the outlet."""
        return self.inlet + float(self._sum[-1]) / self.rate


def coupled_water(flows_lpm, z, heat, exchange, inlet=0.0) -> np.ndarray:
    """Water temperatures [K] in parallel channels of a pipe that exchange heat through
    its wall or lose it to the air.

    z: n + 1 borders of the steps along the flow [m]. heat: power per length that goes
    to each channel with all water at 0 [W/m], shape (channels, n). exchange: power per
    length that goes to channel i for 1 K in the water of channel j [W/m/K]; the
    diagonal is negative. Heat and exchange follow from ``HeatModel`` for a short piece of
    the cross section. Returns the temperatures at the borders, (channels, n + 1)."""
    from scipy.linalg import expm

    z, heat = np.asarray(z, dtype=float), np.atleast_2d(np.asarray(heat, dtype=float))
    rate = heat_capacity_rate(1.0) * np.atleast_1d(np.asarray(flows_lpm, dtype=float))
    m = np.atleast_2d(np.asarray(exchange, dtype=float))
    n = len(rate)
    if heat.shape != (n, len(z) - 1) or m.shape != (n, n):
        raise ValueError("heat needs the shape (channels, steps) and exchange (channels, channels)")
    if np.any(np.diff(z) <= 0) or np.any(rate <= 0):
        raise ValueError("z must rise and the flows must be positive")
    t = np.empty((n, len(z)))
    t[:, 0] = inlet
    a = np.zeros((n + 1, n + 1))
    a[:n, :n] = m / rate[:, None]
    for i, dz in enumerate(np.diff(z)):              # exact for constant heat in a step
        a[:n, n] = heat[:, i] / rate
        t[:, i + 1] = (expm(a * dz) @ np.append(t[:, i], 1.0))[:n]
    return t


def flow_for_temperature(temperature: Callable[[float], float], measured: float,
                         low: float, high: float) -> float:
    """Flow [L/min] between low and high at which temperature(flow), which falls with
    the flow, equals the measured value. nan if it does not in this range. It
    contains all other errors of the calculation, too: a guide, not a measurement."""
    if not 0 < low < high:
        raise ValueError("a range with 0 < low < high is needed")
    if not temperature(high) <= measured <= temperature(low):
        return math.nan
    lo, hi = math.log(low), math.log(high)
    while hi - lo > 1e-4:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if temperature(math.exp(mid)) > measured else (lo, mid)
    return math.exp(0.5 * (lo + hi))
