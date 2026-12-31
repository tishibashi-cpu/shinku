"""Energy that bunches lose in a chamber, and the power that follows (docs/hamon.md)."""

import math

import numpy as np

from ..constants import C_LIGHT, MU0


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
