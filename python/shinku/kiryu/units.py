"""Units of vacuum technology. Kiryu computes in SI units, pressures in Pa; other units
appear only where they are asked for.

    convert(5e-9, "mbar")               # 5e-07 [Pa]
    convert(5e-7, "Pa", "Torr")
    convert(300, "l/s")                 # 0.3 [m^3/s]
    convert(1e17, "molecules/s")        # 4.05e-04 [Pa m^3/s] at 20 deg C

Command: ``shinku-kiryu convert 5e-9 mbar [Torr] [--temperature 293.15]``
"""

from __future__ import annotations

import numpy as np

from ..constants import K_BOLTZMANN

ATM, TORR, INCH, CELSIUS = 101325.0, 101325.0 / 760, 0.0254, 273.15
_MOLECULES = {"molecules/m3", "molecules/cm3", "molecules/s", "molecules/(s m2)",
              "molecules/(s cm2)"}      # amounts of gas: multiplied by k T
# kind: (SI unit, {unit: value of one in the SI unit})
KINDS = {
    "pressure": ("Pa", {
        "Pa": 1.0, "hPa": 100.0, "kPa": 1e3, "MPa": 1e6, "nPa": 1e-9, "uPa": 1e-6, "mPa": 1e-3,
        "mbar": 100.0, "bar": 1e5, "Torr": TORR, "mTorr": 1e-3 * TORR, "atm": ATM,
        "molecules/m3": 1.0, "molecules/cm3": 1e6}),
    "pumping speed or conductance": ("m3/s", {
        "m3/s": 1.0, "l/s": 1e-3, "m3/h": 1 / 3600, "l/min": 1e-3 / 60,
        "cfm": (12 * INCH)**3 / 60}),
    "gas flow": ("Pa m3/s", {
        "Pa m3/s": 1.0, "Pa l/s": 1e-3, "mbar l/s": 0.1, "Torr l/s": 1e-3 * TORR,
        "sccm": ATM * 1e-6 / 60 / CELSIUS, "molecules/s": 1.0}),
    "outgassing per area": ("Pa m3/(s m2)", {
        "Pa m3/(s m2)": 1.0, "Pa m/s": 1.0, "Pa l/(s m2)": 1e-3, "Pa l/(s cm2)": 10.0,
        "mbar l/(s cm2)": 1e3, "Torr l/(s cm2)": 10 * TORR,
        "molecules/(s m2)": 1.0, "molecules/(s cm2)": 1e4}),
}


def _key(unit):
    return "".join(str(unit).split()).replace("^", "").replace("*", "").replace("L", "l").replace(
        "µ", "u").replace("μ", "u")


_FIND = {_key(u): (kind, u) for kind, (_, units) in KINDS.items() for u in units}
_FIND[_key("Torr").lower()] = _FIND["Torr"]


def _find(unit):
    if _key(unit) not in _FIND:
        raise ValueError(f"unknown unit {unit!r}; known: "
                         + "; ".join(", ".join(units) for _, units in KINDS.values()))
    return _FIND[_key(unit)]


def si_unit(unit) -> str:
    """The SI unit for the same quantity: "Pa" for "mbar"."""
    return KINDS[_find(unit)[0]][0]


def convert(value, unit, to=None, temperature: float = 293.15):
    """A number or array from one unit to another (default: SI, so Pa for a pressure).
    temperature [K]: only between amounts of gas (molecules, sccm) and pressure times
    volume. sccm refers to 0 deg C and 1 atm."""
    kind, unit = _find(unit)
    other, to = _find(to or KINDS[kind][0])
    if kind != other:
        raise ValueError(f"{unit} is a {kind}, {to} a {other}")
    if temperature <= 0:
        raise ValueError("temperature [K] must be positive")

    def factor(u):
        f = KINDS[kind][1][u]
        return f * (K_BOLTZMANN * temperature if u in _MOLECULES
                    else temperature if u == "sccm" else 1.0)

    if unit == to:
        return value
    return (np.asarray(value, dtype=float) if np.ndim(value) else value) * (factor(unit) / factor(to))
