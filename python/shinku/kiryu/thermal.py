"""Thermal desorption: gas that the wall gives off faster as the beam heats it.

Next to photon-stimulated desorption, which follows the beam current, a wall gets warmer by
wall currents and higher-order modes, about as I^2 / (number of bunches). See Y. Suetsugu
et al., Phys. Rev. Accel. Beams 26, 013201 (2023), section III B."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..constants import C_LIGHT

R_GAS = 8.314462618         # [J/(mol K)]
MU0 = 4e-7 * math.pi


@dataclass(frozen=True)
class Outgassing:
    """Outgassing with first-order desorption from a wall whose coverage does not change:
    rate at the temperature reference [K], times exp(-energy / R (1/T - 1/reference)).

    rate: in any unit, [Pa m^3/(s m^2)] for ``Model.outgassing`` and ``outgassing``.
    energy: [J/mol]; 50e3 to 100e3 for water on metals. Valid for the first hours at a new
    temperature: a wall kept warm runs out of gas."""

    rate: float
    energy: float
    reference: float = 293.15

    def factor(self, temperature):
        """Rate at this temperature [K] over the one at the reference; arrays are fine."""
        t = np.asarray(temperature, dtype=float)
        if np.any(t <= 0):
            raise ValueError("temperatures are in K")
        return np.exp(-self.energy / R_GAS * (1 / t - 1 / self.reference))

    def __call__(self, temperature):
        return self.rate * self.factor(temperature)

    def warming(self, factor):
        """Temperature rise above the reference [K] that multiplies the rate by a factor."""
        t = 1 / (1 / self.reference - R_GAS * np.log(factor) / self.energy)
        return t - self.reference


def bunch_heating(current, bunches, frequency, loss_factor):
    """Power [W] (per metre with a loss factor per metre) that equal bunches leave in a
    chamber: loss_factor [V/C] x charge of a bunch x current. frequency: of revolution [Hz]."""
    return loss_factor * np.asarray(current, dtype=float)**2 / (bunches * frequency)


def wall_loss_factor(radius, bunch_length, resistivity=1.7e-8):
    """Loss factor per metre [V/(C m)] of the wall currents in a round pipe [m], for a
    Gaussian bunch of rms length bunch_length [m], normal skin effect. Without coatings,
    roughness, steps, gaps and higher-order modes, which can be much more."""
    st = bunch_length / C_LIGHT
    return (math.sqrt(MU0 * resistivity / 2) * math.gamma(0.75) / 2 * st**-1.5
            / (2 * math.pi**2 * radius))


@dataclass
class CurrentFit:
    """P = base + photon I + thermal (I^2 / bunches)^power."""

    base: float             # [Pa]
    photon: np.ndarray      # [Pa/A], one value per group
    thermal: float          # [Pa / A^(2 power)] (times bunches^power)
    power: float
    spread: float           # rms of the relative deviations, outliers damped

    def heat(self, current, bunches=1.0):
        """The part that follows the heating [Pa]."""
        return self.thermal * (np.asarray(current, dtype=float)**2 / bunches)**self.power

    def pressure(self, current, bunches=1.0, group=0):
        """Pressure at a beam current and number of bunches, with the photon term of a group."""
        return self.base + self.photon[group] * np.asarray(current) + self.heat(current, bunches)

    def share(self, current, bunches=1.0, group=0):
        """Part of the pressure rise that follows the heating."""
        h = self.heat(current, bunches)
        return h / (h + self.photon[group] * np.asarray(current))


def fit_current(current, pressure, bunches=1.0, group=None, power=2.0) -> CurrentFit:
    """Split measured pressures into a base, a part in proportion to the current (photons)
    and one in proportion to (I^2 / bunches)^power (heating). No part is negative.

    Give steady points only. group: a number per point; the photon part has its own value in
    each group, for a wall that cleans up between them. Leave out gauges at their lower
    limit: a clipped reading bends the curve in the same way as heating does."""
    from scipy.optimize import nnls
    x, y = np.asarray(current, dtype=float), np.asarray(pressure, dtype=float)
    n = np.broadcast_to(np.asarray(bunches, dtype=float), x.shape)
    g = np.zeros(len(x), dtype=int) if group is None else np.unique(group, return_inverse=True)[1]
    if np.any(~np.isfinite(x) | ~np.isfinite(y) | (y <= 0)):
        raise ValueError("currents and pressures must be finite, pressures positive")
    a = np.zeros((len(x), g.max() + 3))
    a[:, 0], a[np.arange(len(x)), 1 + g], a[:, -1] = 1, x, (x**2 / n)**power
    if len(x) < a.shape[1] or np.ptp(x) <= 0:
        raise ValueError("too few points for this fit")
    top = a.max(axis=0)
    a, w = a / np.where(top > 0, top, 1), 1 / y
    for _ in range(8):
        p = nnls(a * w[:, None], y * w, maxiter=100 * a.shape[1])[0]
        e = np.abs(a @ p / y - 1)
        lim = max(3 * 1.4826 * np.median(e), 1e-9)
        w = np.where(e > lim, lim / np.maximum(e, 1e-300), 1) / y
    p = p / np.where(top > 0, top, 1)
    e = np.minimum(e, lim)
    return CurrentFit(float(p[0]), p[1:-1], float(p[-1]), power, float(np.sqrt(np.mean(e**2))))
