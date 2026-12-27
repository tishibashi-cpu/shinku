"""Cross sections for the loss of an electron or positron on the atoms of the gas.

* nuclei: elastic scattering by more than an angle that depends on its direction,
  dsigma/dOmega = 4 Z^2 r_e^2 / gamma^2 / (theta^2 + chi^2)^2 with the screening angle chi;
* electrons: the same with Z in place of Z^2. The electrons of the atom are then free, which
  holds for the angles that matter here (energy transfer p^2 theta^2 / 2 m of keV and more);
* bremsstrahlung with an energy loss above a fraction d, complete screening, including the
  electrons (Tsai's formula as given by the Particle Data Group).

Without screening and with a limit only for y, ``coulomb`` is 2 pi r_e^2 Z^2 beta_y / (gamma^2 2 J_y),
the usual formula. Nuclear size (angles of some mrad at GeV energies) is neglected.
"""

from __future__ import annotations

import math
import re

import numpy as np

from ..constants import ALPHA, C_LIGHT, K_BOLTZMANN, R_E
from .aperture import Aperture
from .optics import Optics

Z = {"H": 1, "He": 2, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10, "S": 16, "Ar": 18, "Kr": 36, "Xe": 54}
PROCESSES = ("nuclei", "electrons", "bremsstrahlung")
_LRAD = {1: (5.31, 6.144), 2: (4.79, 5.621), 3: (4.74, 5.805), 4: (4.71, 5.924)}


def atoms(gas: str) -> dict:
    """{Z: number of atoms} of a molecule, e.g. "CO2"."""
    out = {}
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", gas)
    if not parts or "".join(a + n for a, n in parts) != gas or any(a not in Z for a, _ in parts):
        raise ValueError(f"unknown gas {gas!r}")
    for a, n in parts:
        out[Z[a]] = out.get(Z[a], 0) + int(n or 1)
    return out


def screening(z, gamma) -> float:
    """Moliere's screening angle [rad]."""
    return z**(1 / 3) * ALPHA / (0.885 * gamma) * math.sqrt(1.13 + 3.76 * (ALPHA * z)**2)


def angles(o: Optics, a: Aperture, n=180):
    """(phi, theta (places, n)): smallest angle in the direction phi, 0 along x, that leads to a
    loss. Opposite directions are equal, so phi covers half a turn."""
    phi = np.pi * (np.arange(n) + 0.5) / n
    g = o.normal[:, :4, 1, None] * np.cos(phi) + o.normal[:, :4, 3, None] * np.sin(phi)
    return phi, a.amplitude(np.hypot(g[:, 0], g[:, 1]), np.hypot(g[:, 2], g[:, 3]))


def coulomb(theta, gas, gamma):
    """(nuclei, electrons): cross sections [m^2] per molecule for smallest angles theta
    (..., n) on equal steps of phi over half a turn (or a full one)."""
    out = [0.0, 0.0]
    for z, n in atoms(gas).items():
        # integral of theta dtheta / (theta^2 + chi^2)^2 from theta to infinity, over phi
        s = 2 * np.pi * np.mean(0.5 / (np.square(theta) + screening(z, gamma)**2), axis=-1)
        out[0] = out[0] + n * z * z * s
        out[1] = out[1] + n * z * s
    f = 4 * R_E**2 / gamma**2
    return f * out[0], f * out[1]


def bremsstrahlung(d, gas):
    """Cross section [m^2] per molecule for an energy loss above the fraction d."""
    d = np.clip(np.asarray(d, dtype=float), 1e-9, 1.0)
    out = 0.0
    for z, n in atoms(gas).items():
        a, b = _LRAD.get(z, (math.log(184.15 * z**(-1 / 3)), math.log(1194 * z**(-2 / 3))))
        q = (ALPHA * z)**2
        f = q * (1 / (1 + q) + 0.20206 - 0.0369 * q + 0.0083 * q**2 - 0.002 * q**3)
        log = np.log(1 / d)
        out = out + n * 4 * ALPHA * R_E**2 * (
            (4 / 3 * log - 4 / 3 * (1 - d) + 0.5 * (1 - d * d)) * (z * z * (a - f) + z * b)
            + (z * z + z) / 9 * (log - 1 + d))
    return out


def rate(sigma, pressure, temperature=293.15):
    """Losses per particle and second where the gas has this partial pressure [Pa]."""
    return C_LIGHT * sigma * pressure / (K_BOLTZMANN * temperature)
