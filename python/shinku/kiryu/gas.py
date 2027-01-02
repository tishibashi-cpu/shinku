"""Gas species, and the yield of photon-stimulated desorption against dose."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..constants import AVOGADRO, K_BOLTZMANN

R_GAS = 8.314462618         # [J/(mol K)]
MOLAR_MASS = {"H2": 2.016, "CH4": 16.043, "H2O": 18.015, "N2": 28.014, "CO": 28.010,
              "Ar": 39.948, "CO2": 44.009}      # [g/mol]


def molar_mass(gas) -> float:
    """Molar mass [g/mol] of a gas by name (a number is returned as it is)."""
    if isinstance(gas, str):
        if gas not in MOLAR_MASS:
            raise KeyError(f"unknown gas {gas!r}: give its molar mass in g/mol")
        return MOLAR_MASS[gas]
    return float(gas)


def mean_speed(gas, temperature: float = 293.15) -> float:
    """Mean speed sqrt(8 k T / (pi m)) of the molecules [m/s]; an array for an array of
    temperatures [K]."""
    m = molar_mass(gas) * 1e-3 / AVOGADRO
    v = np.sqrt(8 * K_BOLTZMANN * np.asarray(temperature, dtype=float) / (math.pi * m))
    return float(v) if v.ndim == 0 else v


@dataclass(frozen=True)
class Yield:
    """Molecules per photon at the dose D [photons/m]: eta0 up to D0, then
    eta0 (D / D0)^-alpha, not less than floor."""

    eta0: float
    alpha: float
    d0: float = 1e20
    floor: float = 0.0

    def __call__(self, dose):
        d = np.maximum(np.asarray(dose, dtype=float) / self.d0, 1.0)
        return np.maximum(self.eta0 * d**-self.alpha, self.floor)


@dataclass(frozen=True)
class PowerLaw:
    """A gas load that falls as time^-power, relative to its value at the time ``at`` [s]:
    a law for ``Model.outgassing``. A power near 1 is usual for water from metal that was
    not baked. Before the time ``hold`` [s] the load stays constant."""

    power: float = 1.0
    at: float = 3600.0
    hold: float = 60.0

    def __post_init__(self):
        if not (self.at > 0 and self.hold > 0 and np.isfinite(self.power)):
            raise ValueError("PowerLaw: times above 0 s")

    def __call__(self, time):
        return (np.maximum(time, self.hold) / self.at) ** -self.power


def table(history):
    """Temperatures against time as two arrays (times [s], temperatures [K]), from pairs
    ((time, temperature), ...) or one number. Between the pairs the temperature changes evenly,
    outside them it stays."""
    h = np.asarray([(0.0, history)] if np.ndim(history) == 0 else history, dtype=float)
    if h.ndim != 2 or h.shape[1] != 2 or np.any(np.diff(h[:, 0]) <= 0) or not np.all(h[:, 1] > 0):
        raise ValueError("temperatures: pairs (time [s], temperature [K]) with increasing times")
    return h[:, 0], h[:, 1]


def bake(temperature, start, duration, ramp=2 * 3600.0, room=293.15):
    """Temperature against time of a bakeout, for ``pump_down(temperature=...)`` and ``Diffusion``:
    warming up from ``start`` [s] during ``ramp`` [s], at ``temperature`` [K] for ``duration`` [s],
    cooling down during ``ramp``."""
    t = start + np.cumsum([0.0, ramp, duration, ramp])
    return tuple((float(a), float(b)) for a, b in zip(t, (room, temperature, temperature, room)))


@dataclass(frozen=True)
class Diffusion:
    """Gas that diffuses out of a wall in which it was evenly dissolved, such as hydrogen in
    steel: a law for ``Model.outgassing``, relative to the value at the time ``at`` [s] without
    bakeout. It falls as time^-1/2, then exponentially when the wall runs empty. thickness [m]:
    of the wall if the gas leaves only on the vacuum side, half of it if it leaves on both.
    diffusivity [m^2/s] at the temperature ``reference`` [K]; energy [J/mol]: it grows as
    exp(-energy / R T). temperature: the history of the wall, as from ``bake`` (default: at the
    reference all the time). age [s]: time that the wall has lost gas at the reference before the
    time 0. Constant before ``hold`` [s] if the age is 0."""

    thickness: float
    diffusivity: float
    at: float = 3600.0
    hold: float = 60.0
    energy: float = 0.0
    temperature: object = None
    reference: float = 293.15
    age: float = 0.0

    def __post_init__(self):
        if not min(self.thickness, self.diffusivity, self.at, self.hold, self.reference) > 0 \
                or self.age < 0:
            raise ValueError("Diffusion: all values above 0")
        if self.temperature is not None:
            table(self.temperature)

    def _speedup(self, time):
        """Diffusivity over that at the reference."""
        if self.temperature is None:
            return np.ones_like(time)
        return np.exp(-self.energy / R_GAS * (1 / np.interp(time, *table(self.temperature))
                                              - 1 / self.reference))

    def _worked(self, time):
        """Integral of ``_speedup`` from 0 to the times [s]."""
        if self.temperature is None:
            return time
        knots = table(self.temperature)[0]
        x, w = np.polynomial.legendre.leggauss(24)
        out = np.zeros_like(time)
        for a, b in zip(np.r_[-np.inf, knots], np.r_[knots, np.inf]):
            lo, hi = np.clip(0.0, a, b), np.clip(time, max(a, 0.0), max(b, 0.0))
            half = np.maximum(hi - lo, 0.0) / 2
            out = out + half * np.sum(w * self._speedup((lo + half)[..., None] + half[..., None] * x),
                                      axis=-1)
        return out

    def rate(self, time, content):
        """Gas load [Pa m^3/(s m^2)] of a wall that held ``content`` [Pa m^3 per m^3]. For steel
        1 ppm of hydrogen by weight is about 1e4 Pa m^3 per m^3."""
        time = np.asarray(time, dtype=float)
        x = self.diffusivity * np.maximum(self.age + self._worked(time), self.hold) \
            / self.thickness**2
        n = np.arange(12).reshape(-1, *[1] * x.ndim)
        early = (1 + 2 * np.sum((-1.0) ** (n + 1) * np.exp(-(n + 1) ** 2 / x), axis=0)) \
            / np.sqrt(np.pi * x)
        late = 2 * np.sum(np.exp(-((n + 0.5) * np.pi) ** 2 * x), axis=0)
        return content * self.diffusivity * self._speedup(time) / self.thickness \
            * np.where(x < 0.3, early, late)

    def __call__(self, time):
        return self.rate(time, 1.0) / replace(self, temperature=None).rate(self.at, 1.0)


@dataclass(frozen=True)
class Adsorption:
    """Molecules that stick to a wall and are freed again, such as water on metal, for
    ``Model.adsorption``. The wall has ``density`` places per area [1/m^2], a rough or oxidized
    surface more than the 1e19 of a flat layer, with binding energies spread evenly over the range
    ``energy`` [J/mol]. A molecule that hits a free place stays with the probability ``sticking``; one
    that is bound with the energy E leaves at the rate frequency exp(-E / R T). In equilibrium this is
    the isotherm of Temkin. While pumping, the gas load falls as density R T / (energy range x time).

    The default gives 3e-7 Pa m^3/(s m^2) after 10 h at 20 deg C, the value of P. Chiggiato
    (arXiv:2006.07124) for water from stainless steel that was not baked."""

    density: float = 6.6e19
    energy: tuple = (65e3, 125e3)
    sticking: float = 0.1
    frequency: float = 1e13
    bins: int = 0               # of the energy; 0: one per kJ/mol

    def __post_init__(self):
        lo, hi = np.broadcast_to(np.asarray(self.energy, dtype=float), 2)
        if not (self.density > 0 and 0 < lo <= hi and 0 < self.sticking <= 1
                and self.frequency > 0 and self.bins >= 0):
            raise ValueError("Adsorption: density, energies and frequency above 0, sticking up to 1")

    def energies(self):
        """Middle of the bins of the binding energy [J/mol]."""
        lo, hi = np.broadcast_to(np.asarray(self.energy, dtype=float), 2)
        n = self.bins or max(int(np.ceil((hi - lo) / 1e3)), 1)
        return lo + (hi - lo) * (np.arange(n) + 0.5) / n

    def freed(self, temperature):
        """Rate [1/s] at which a bound molecule leaves, (..., bins), at temperatures [K]."""
        t = np.asarray(temperature, dtype=float)[..., None]
        return self.frequency * np.exp(-self.energies() / (R_GAS * t))


# Straight lines in log scale through measured yields, read from the figures of a
# talk by M. Ady, J. Carter and R. Kersevan (3rd FCC-ee MDI meeting, 2019), who drew
# them through the data of C. L. Foerster et al. (extruded aluminium; extruded OFHC
# copper) and of Y. Tanimoto and K. Kanazawa (gold on tantalum). Good to about 20%
# as a reading of the lines; real chambers differ by more.
YIELDS = {
    "aluminium": {"H2": Yield(5.0e-2, 0.84), "CO": Yield(5.3e-3, 0.815),
                  "CO2": Yield(9.0e-3, 0.87), "CH4": Yield(2.9e-4, 0.85)},
    "copper": {"H2": Yield(3.9e-3, 0.65), "CO": Yield(9.0e-4, 0.80),
               "CO2": Yield(8.5e-4, 0.62), "CH4": Yield(1.05e-4, 0.89)},
    "gold": {"H2": Yield(4.8e-3, 0.535), "CO": Yield(3.1e-3, 0.655),
             "CO2": Yield(2.1e-3, 0.685), "CH4": Yield(8.0e-4, 0.57)},
}
