"""Gas species, and the yield of photon-stimulated desorption against dose."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..constants import AVOGADRO, K_BOLTZMANN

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


@dataclass(frozen=True)
class Diffusion:
    """Gas that diffuses out of a wall in which it was evenly dissolved, such as hydrogen in
    steel, relative to its value at the time ``at`` [s]: a law for ``Model.outgassing``. It
    falls as time^-1/2, then exponentially when the wall runs empty. thickness [m]: of the
    wall if the gas leaves only on the vacuum side, half of it if it leaves on both.
    diffusivity [m^2/s] at the temperature of the wall. Constant before ``hold`` [s]."""

    thickness: float
    diffusivity: float
    at: float = 3600.0
    hold: float = 60.0

    def __post_init__(self):
        if not min(self.thickness, self.diffusivity, self.at, self.hold) > 0:
            raise ValueError("Diffusion: all values above 0")

    def rate(self, time, content):
        """Gas load [Pa m^3/(s m^2)] of a wall that held ``content`` [Pa m^3 per m^3]."""
        x = self.diffusivity * np.maximum(np.asarray(time, dtype=float), self.hold) \
            / self.thickness**2
        n = np.arange(12).reshape(-1, *[1] * x.ndim)
        early = (1 + 2 * np.sum((-1.0) ** (n + 1) * np.exp(-(n + 1) ** 2 / x), axis=0)) \
            / np.sqrt(np.pi * x)
        late = 2 * np.sum(np.exp(-((n + 0.5) * np.pi) ** 2 * x), axis=0)
        return content * self.diffusivity / self.thickness * np.where(x < 0.3, early, late)

    def __call__(self, time):
        return self.rate(time, 1.0) / self.rate(self.at, 1.0)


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
