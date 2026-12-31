"""Impedance of the beam pipe: so far the resistance of a round, thick, smooth wall
(docs/research.md).

Time goes as exp(+i omega t), so the wall is inductive with a positive imaginary part. For
exp(-i omega t), and for negative frequencies, take the complex conjugate. The real part is positive
where the beam loses energy."""

import math

import numpy as np

from ..constants import C_LIGHT
from ..kiryu.thermal import MU0
from .vacuum import _array


def skin_depth(frequency, conductivity, permeability=1.0):
    """Depth [m] at which the current in the wall has fallen to 1/e. frequency [Hz], above 0.
    conductivity [S/m]. permeability: relative to the vacuum. Arrays are fine."""
    f, sigma, mu = (_array(x, positive=True) for x in (frequency, conductivity, permeability))
    return 1 / np.sqrt(math.pi * f * MU0 * mu * sigma)


def surface_impedance(frequency, conductivity, permeability=1.0):
    """Electric over magnetic field along the surface of a thick metal [ohm], complex, with the
    normal skin effect: (1 + i) sqrt(omega mu / (2 sigma)). Arguments as for ``skin_depth``, but the
    frequency may be 0, where this is 0."""
    f = _array(frequency)
    sigma, mu = _array(conductivity, positive=True), _array(permeability, positive=True)
    return (1 + 1j) * np.sqrt(math.pi * f * MU0 * mu / sigma)


def wall_impedance(frequency, radius, conductivity, permeability=1.0):
    """Longitudinal impedance per length [ohm/m], complex, of a round beam pipe for a beam on its axis
    at the speed of light: ``surface_impedance`` / (2 pi radius). radius: inner [m].

    For a wall much thicker than the skin depth, and not for coatings, rough walls or other shapes.
    ``frequency_range`` gives the frequencies for which this holds. At 0 the result is 0, the limit
    of the formula, so that integrals can start there; it is not the resistance of the pipe for
    a direct current."""
    b = _array(radius, positive=True)
    return surface_impedance(frequency, conductivity, permeability) / (2 * math.pi * b)


def frequency_range(radius, conductivity, thickness, permeability=1.0, tolerance=0.01):
    """Lowest and highest frequency [Hz] at which ``wall_impedance`` is right within ``tolerance``
    (relative, at most 0.1). thickness: of the wall [m].

    Lower limit: the wall must be thick, and its radius large, against the skin depth. Upper limit:
    the field in the pipe must not change the current in the wall. The range is empty when the first
    number is larger than the second. Not included: at high frequencies the skin depth comes near
    the mean free path of the electrons (0.04 µm in copper at room temperature), and the impedance is
    larger than calculated here (anomalous skin effect)."""
    b, sigma, d, mu = (float(_array(x, positive=True))
                       for x in (radius, conductivity, thickness, permeability))
    if not 0 < tolerance <= 0.1:
        raise ValueError("tolerance must be above 0 and at most 0.1")
    # relative errors: 2 exp(-2 d / delta), delta / (sqrt(8) b), omega eps0 b |Zs| / 2; the first two
    # come together at low frequencies and get half of the tolerance each
    delta = min(2 * d / math.log(4 / tolerance), 2**0.5 * b * tolerance)
    low = 1 / (math.pi * MU0 * mu * sigma * delta**2)
    slope = abs(complex(surface_impedance(1.0, sigma, mu)))
    eps0 = 1 / (MU0 * C_LIGHT**2)
    return low, (tolerance / (math.pi * eps0 * b * slope)) ** (2 / 3)
