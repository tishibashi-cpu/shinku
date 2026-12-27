"""Measured temperatures and flows of beam pipes, prepared for the comparison with a
calculation: rise per ampere with steady beam, a check whether a flow meter follows
the beam, and the error of a thermometer on a surface.

All series are arrays with the same constant step in time (nan: no data).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def steady(current, window: int, tolerance: float) -> np.ndarray:
    """True where the current changed by less than `tolerance` over the last
    `window` samples. The window must be longer than the pipe needs to reach
    its temperature."""
    x = np.asarray(current, dtype=float)
    ok = np.zeros(len(x), dtype=bool)
    if window < 1:
        raise ValueError("the window must have at least one sample")
    if len(x) >= window:
        w = np.lib.stride_tricks.sliding_window_view(x, window)
        ok[window - 1:] = w.max(axis=1) - w.min(axis=1) < tolerance      # false with nan
    return ok


@dataclass
class Rise:
    """Temperature rise of a thermometer with a steady beam."""

    per_ampere: float        # median of (T - baseline) / current [K/A]
    spread: float            # its standard deviation over the samples [K/A]
    baseline: float          # median temperature without beam
    samples: int


def rise_per_ampere(current, temperature, window: int, above: float, tolerance: float,
                    no_beam: float) -> Rise:
    """Temperature rise per ampere with steady beam. above: only currents higher than this
    [A]; no_beam: below this current there is no beam. The samples are not
    independent: the spread is not the error of the median."""
    i, t = np.asarray(current, dtype=float), np.asarray(temperature, dtype=float)
    ok = steady(i, window, tolerance) & np.isfinite(t)
    off, on = ok & (i < no_beam), ok & (i > above)
    if not off.any() or not on.any():
        raise ValueError("no steady samples with beam, or none without")
    base = float(np.median(t[off]))
    r = (t[on] - base) / i[on]
    return Rise(float(np.median(r)), float(np.std(r)), base, int(on.sum()))


def follows_beam(reading, current, window: int, above: float, tolerance: float,
                 no_beam: float) -> float:
    """Relative change of the reading of a flow meter from no beam to steady beam
    above a current. The flow of cooling water should not depend on the
    beam: a change beyond the noise points to the meter, or to a control loop."""
    i, q = np.asarray(current, dtype=float), np.asarray(reading, dtype=float)
    ok = steady(i, window, tolerance) & np.isfinite(q)
    off, on = ok & (i < no_beam), ok & (i > above)
    if not off.any() or not on.any():
        raise ValueError("no steady samples with beam, or none without")
    return float(np.median(q[on]) / np.median(q[off]) - 1)


def surface_sensor(h_contact: float, contact_area: float, h_air: float, air_area: float,
                   lead: float = 0.0) -> float:
    """Reading of a thermometer that touches a surface on one side and air on the others:
    (T_sensor - T_air) / (T_surface - T_air), for a sensor of one temperature.
    h_contact, h_air [W/m^2/K]; areas [m^2]; lead: heat conducted away by the
    leads per kelvin [W/K]. The value is 1 for a perfect contact."""
    if min(h_contact, contact_area) <= 0 or min(h_air, air_area, lead) < 0:
        raise ValueError("contact must be positive, losses not negative")
    g = h_contact * contact_area
    return g / (g + h_air * air_area + lead)
