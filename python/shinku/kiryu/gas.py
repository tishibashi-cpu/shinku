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
