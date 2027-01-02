"""Energy that bunches lose in a chamber, and the power that follows (docs/hamon.md)."""

import math

import numpy as np

from .._check import array as _array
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


class GaussianBunch:
    """Bunch with a Gaussian density along its length. length: rms [m]."""

    def __init__(self, length):
        self.length = float(_array(length, positive=True))
        self.top = 6 * C_LIGHT / (2 * math.pi * self.length)        # highest frequency that counts [Hz]

    def spectrum(self, frequency):
        """Square of the Fourier transform of the density, 1 at 0: exp(-(omega sigma / c)^2)."""
        return np.exp(-(2 * math.pi * np.asarray(frequency, dtype=float) * self.length / C_LIGHT) ** 2)


class ProfileBunch:
    """Bunch with any density along its length, e.g. that of ``shinku.research.bunch.bunch_shape``.

    z: positions in even steps [m]. density: there, in any unit, 0 at both ends. top: highest
    frequency [Hz] to take into account; by default c / (4 x step), which the steps still resolve."""

    def __init__(self, z, density, top=None):
        z, rho = np.asarray(z, dtype=float), _array(density)
        step = z[1] - z[0] if z.ndim == 1 and len(z) > 2 else 0.0
        if not step > 0 or not np.allclose(np.diff(z), step, rtol=1e-6, atol=0) or rho.shape != z.shape:
            raise ValueError("z must rise in even steps, with one density each")
        if not rho.any() or max(rho[0], rho[-1]) > 1e-3 * rho.max():
            raise ValueError("the density must fall to 0 at both ends")
        resolved = C_LIGHT / (4 * step)
        self.top = resolved if top is None else float(_array(top, positive=True))
        if self.top > resolved * (1 + 1e-9):
            raise ValueError(f"the steps of z resolve only {resolved:.3g} Hz")
        self.weights = rho / rho.sum()
        self.z = z - self.weights @ z
        self.length = math.sqrt(self.weights @ self.z**2)           # rms [m]

    def spectrum(self, frequency):
        """Square of the Fourier transform of the density, 1 at 0."""
        f = np.asarray(frequency, dtype=float)
        out = np.empty(f.size)
        for i in range(0, f.size, 4096):
            phase = 2 * math.pi / C_LIGHT * f.ravel()[i:i + 4096, None] * self.z
            out[i:i + 4096] = (np.cos(phase) @ self.weights) ** 2 + (np.sin(phase) @ self.weights) ** 2
        return out.reshape(f.shape)


def _integral(function, low, high, tolerance):
    """Integral over the frequency by Gauss's rule in ever more pieces, until two results agree within
    tolerance times the integral of the absolute value. In sqrt(f), which makes a wall smooth at 0."""
    if high <= low:
        return 0.0
    x, w = np.polynomial.legendre.leggauss(16)
    last = None
    for pieces in 2 ** np.arange(2, 14):
        edges = np.linspace(math.sqrt(low), math.sqrt(high), pieces + 1)
        half = 0.5 * np.diff(edges)[:, None]
        u = (edges[:-1, None] + half * (1 + x)).ravel()
        y = function(u**2) * 2 * u * (half * w).ravel()
        value, size = y.sum(), np.abs(y).sum()
        if last is not None and abs(value - last) <= tolerance * size:
            return float(value)
        last = value
    raise ArithmeticError("the integral over the frequency does not converge: narrow resonances?")


def loss_factor(impedance, bunch, tolerance=1e-8, low=0.0, high=math.inf):
    """Loss factor [V/C] of one bunch: 2 x integral of Re Z x spectrum over the positive frequencies. The
    bunch loses loss factor x charge^2 [J] in one passage.

    impedance: function of an array of frequencies [Hz] that gives Z [ohm], e.g. ``Ring.impedance``;
    per metre [ohm/m] the result is in V/C per metre. bunch: ``GaussianBunch`` or ``ProfileBunch``. low
    and high: take only this range of frequencies [Hz].

    The number of points doubles until the result stays within tolerance (relative). For a smooth
    impedance: a resonance that is much narrower than the spectrum can be missed. Stops with an
    error if frequencies above ``bunch.top`` still matter (more than 0.1 % in the last tenth)."""
    if not 0 <= low <= high:
        raise ValueError("needs 0 <= low <= high")

    def density(f):
        return 2 * np.real(impedance(f)) * bunch.spectrum(f)

    k = _integral(density, low, min(high, bunch.top), tolerance)
    if high >= bunch.top > low:
        tail = _integral(density, max(low, 0.9 * bunch.top), bunch.top, 1e-3)
        if abs(tail) > 1e-3 * abs(k):
            raise ValueError("the spectrum of the bunch reaches beyond its highest frequency (top)")
    return k


def line_power(impedance, bunch, charges, frequency):
    """Power [W] that the beam loses, with the fields that other bunches and earlier turns have left:
    the sum over the harmonics of the revolution.

    impedance: of the whole ring, as in ``loss_factor``. bunch: the same shape for all. charges [C]: of
    each bucket, in even steps around the ring, 0 for an empty one. frequency: of revolution [Hz].
    The harmonic 0 is left out. Bunches alone, loss factor x sum of charge^2 x frequency, give the same
    if the impedance is smooth from one harmonic of the bunches to the next."""
    fill = np.abs(np.fft.fft(_array(charges))) ** 2     # repeats after as many harmonics as buckets
    power, count = 0.0, math.ceil(bunch.top / frequency)
    for a in range(1, count + 1, 100_000):
        n = np.arange(a, min(a + 100_000, count + 1))
        f = n * frequency
        power += float(np.sum(np.real(impedance(f)) * fill[n % len(fill)] * bunch.spectrum(f)))
    return 2 * frequency**2 * power
