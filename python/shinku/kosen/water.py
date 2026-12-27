"""Cooling water: heat transfer between the wall of a channel and the water.

Viscosity and thermal conductivity of liquid water at 0.1 MPa are the
equations of IAPWS SR6-08(2011). The heat transfer coefficient is that of a
long smooth channel, V. Gnielinski, chapter G1 of the VDI Heat Atlas (2010):
turbulent flow above Re = 1e4 (equations 26 and 27, up to Re = 1e6), and below
it a straight line in Re to the value of laminar flow at Re = 2300 (equations
29 and 30). Laminar flow is that with a constant wall temperature: 3.66 for a
round channel, and the polynomial of Shah and London (Laminar Flow Forced
Convection in Ducts, 1978) for a rectangular one. It is uncertain in a short
channel, and so is all flow near the transition; there is a warning below
Re = 3000.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

# rho [kg/m^3] and cp [J/kg/K] vary by 1.7 % and 0.3 % from 10 to 60 C: values at 30 C
DENSITY, HEAT_CAPACITY = 995.6, 4180.0
TURBULENT = 1e4          # Reynolds number from which the flow is fully turbulent


def viscosity(celsius: float) -> float:
    """Dynamic viscosity of liquid water [Pa s]."""
    t = (celsius + 273.15) / 300.0
    return 1e-6 * (280.68 * t**-1.9 + 511.45 * t**-7.7 + 61.131 * t**-19.6 + 0.45903 * t**-40)


def conductivity(celsius: float) -> float:
    """Thermal conductivity of liquid water [W/m/K]."""
    t = (celsius + 273.15) / 300.0
    return 1.6630 * t**-1.15 - 1.7781 * t**-3.4 + 1.1567 * t**-6.0 - 0.432115 * t**-7.6


@dataclass
class WaterFilm:
    """Heat transfer from a channel wall to the water."""

    h: float                 # heat transfer coefficient [W/m^2/K]
    velocity: float          # [m/s]
    reynolds: float
    nusselt: float
    diameter: float          # hydraulic diameter [m]
    rise_per_watt: float     # rise of the water temperature from inlet to outlet [K/W]


def water_film(flow_lpm: float, width: float, height: float | None = None,
               celsius: float = 30.0) -> WaterFilm:
    """Water in a channel of width x height [m], or a round one of diameter
    `width`. flow_lpm: flow in this channel [L/min]. celsius: temperature of
    the water."""
    if not (flow_lpm > 0 and width > 0 and (height is None or height > 0)):
        raise ValueError("flow and channel sizes must be positive")
    if not 0 < celsius < 100:
        raise ValueError("the water must be between 0 and 100 C")
    nu = 3.66
    if height is None:
        area, d = math.pi * width**2 / 4, width
    else:
        area, d = width * height, 2 * width * height / (width + height)
        a = min(width, height) / max(width, height)
        nu = 7.541 * (1 - 2.610 * a + 4.970 * a**2 - 5.119 * a**3 + 2.702 * a**4 - 0.548 * a**5)
    return _film(flow_lpm, area, d, nu, celsius)


def section_film(flow_lpm: float, area: float, perimeter: float,
                 celsius: float = 30.0) -> WaterFilm:
    """Water in a channel of any cross section, for example with fins, from
    its area [m^2] and wetted perimeter [m] (hydraulic diameter 4 A / P).
    Laminar flow is treated as in a round channel, which is only a rough value."""
    if not (flow_lpm > 0 and area > 0 and perimeter > 0):
        raise ValueError("flow, area and perimeter must be positive")
    if perimeter < 2 * math.sqrt(math.pi * area) * (1 - 1e-9):
        raise ValueError("the perimeter is shorter than that of a circle of this area")
    if not 0 < celsius < 100:
        raise ValueError("the water must be between 0 and 100 C")
    return _film(flow_lpm, area, 4 * area / perimeter, 3.66, celsius)


def _turbulent(re, pr):
    """Nusselt number of turbulent flow in a long channel."""
    f = (1.8 * math.log10(re) - 1.5) ** -2 / 8
    return f * re * pr / (1 + 12.7 * math.sqrt(f) * (pr ** (2 / 3) - 1))


def _film(flow_lpm, area, d, nu, celsius):
    """nu: Nusselt number of laminar flow."""
    mu, k = viscosity(celsius), conductivity(celsius)
    pr = mu * HEAT_CAPACITY / k
    flow = flow_lpm / 60000.0
    v = flow / area
    re = DENSITY * v * d / mu
    if re >= 2300:
        part = min((re - 2300) / (TURBULENT - 2300), 1.0)
        nu = (1 - part) * nu + part * _turbulent(max(re, TURBULENT), pr)
    if re < 3000:
        warnings.warn(f"Re = {re:.0f}: laminar flow or the transition to it, where the heat "
                      "transfer to the water is uncertain", stacklevel=3)
    return WaterFilm(nu * k / d, v, re, nu, d, 1 / (flow * DENSITY * HEAT_CAPACITY))
