"""Pressure along a long line in one dimension: beam pipes, transfer lines, manifolds.

    d/ds (c dp/ds) = S' p - q'

with the conductance times length c [m^4/s] of the duct (``conductance.duct``), pumps
S' along it [m^3/(s m)] and gas q' [Pa m^3/(s m)], or lumps of both at a place. Good where
cells are longer than the duct is wide; the 3D solution of ``Kiryu`` gives the rest.
Both ends are closed unless a pump sits there; a ring (``ring=True``) has no ends.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_array, diags
from scipy.sparse.linalg import splu, spsolve


def _checked(value, name):
    if not np.all(np.isfinite(value) & (np.asarray(value) >= 0)):
        raise ValueError(f"{name} must be finite and not negative")
    return value


class Line:
    """edges: borders of the cells [m]; duct: conductance times length [m^4/s], one
    number or one per cell. Speeds and gas are for one gas, or for N2 equivalent. ring: the
    line is closed, its last cell next to the first."""

    def __init__(self, edges, duct, ring=False):
        self.edges = np.asarray(edges, dtype=float)
        if self.edges.ndim != 1 or len(self.edges) < 2 or not np.isfinite(self.edges).all():
            raise ValueError("edges must be two or more finite numbers")
        if np.any(np.diff(self.edges) <= 0):
            raise ValueError("edges must increase")
        self.ring = ring                            # the last cell touches the first
        self.length = np.diff(self.edges)
        self.s = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.duct = np.broadcast_to(np.asarray(duct, dtype=float), self.s.shape).copy()
        self.speed = np.zeros(len(self.s))          # [m^3/s] per cell
        self.gas = np.zeros(len(self.s))            # [Pa m^3/s] per cell
        self.sides = {}                             # name -> cell, conductance, gas, speed

    def _put(self, value, s):
        if np.ndim(s) == 0:
            if not self.edges[0] <= s <= self.edges[-1]:
                raise ValueError("outside the line")
            if self.ring and s == self.edges[-1]:
                s = self.edges[0]
            out = np.zeros(len(self.s))
            out[min(np.searchsorted(self.edges, s, side="right") - 1, len(out) - 1)] = value
            return out
        if not s[0] <= s[1]:
            raise ValueError(f"a range must go up: {tuple(s)}")
        cut = np.minimum(self.edges[1:], s[1]) - np.maximum(self.edges[:-1], s[0])
        return value * np.maximum(cut, 0.0)

    def pump(self, speed, s):
        """At a place s: speed [m^3/s]; over a range (s0, s1): speed per metre."""
        self.speed += self._put(_checked(speed, "speed"), s)
        return self

    def source(self, rate, s):
        """Gas at a place [Pa m^3/s], or per metre over a range."""
        self.gas += self._put(_checked(rate, "gas"), s)
        return self

    def outgassing(self, rate, width, s=None):
        """Thermal outgassing of the wall: rate per area [Pa m^3/(s m^2)] times the width of the
        wall, the length around its inside [m]. Each is one number or one per cell; s: only over
        this range. A warmer wall: ``rate=Outgassing(...)(temperature)``."""
        q = _checked(np.asarray(rate, dtype=float) * _checked(width, "width"), "rate")
        self.gas += q * (self.length if s is None else self._put(1.0, s))
        return self

    def side(self, name, s, conductance, gas=0.0, speed=0.0):
        """A closed space beside the line at a place s, behind a conductance [m^3/s]: the space
        behind a movable part, a bellows, a gauge port. gas: what its own surfaces give off
        [Pa m^3/s]; speed: a pump inside [m^3/s]. ``side_pressures`` gives the pressure in it.

        In the steady state a space with neither gas nor pump changes nothing: it has the
        pressure of the line. Without a pump all of its gas goes into the line."""
        c, q, u = float(conductance), float(gas), float(speed)
        if name in self.sides:
            raise ValueError(f"there is already a side space {name!r}")
        if np.ndim(s) != 0:
            raise ValueError("a side space is at one place")
        if not (np.isfinite(c) and c > 0):
            raise ValueError("conductance must be finite and above 0")
        _checked(q, "gas"), _checked(u, "speed")
        at = self._put(1.0, s)
        self.gas += at * q * c / (c + u)
        self.speed += at * u * c / (c + u)
        self.sides[name] = int(np.argmax(at)), c, q, u
        return self

    def side_pressures(self, pressure):
        """{name: pressure in the side space [Pa]} for the pressures from ``solve``."""
        return {k: float((q + c * pressure[i]) / (c + u))
                for k, (i, c, q, u) in self.sides.items()}

    def solve(self):
        """Pressure in the middle of the cells [Pa]. For a difference of two states, whose gas can be
        negative, solve with ``matrix()``."""
        _checked(self.gas, "gas")
        return spsolve(self.matrix(), self.gas)

    def solve_many(self, gas):
        """Pressures [Pa] for columns of loads [Pa m^3/s], shape (cells, cases).

        Factor once per call. Pump speeds, duct and ring must be shared by
        all columns. Include any side gas contributions in every load.
        This does not read or overwrite self.gas.
        """
        loads = np.asarray(gas, dtype=float)
        if loads.ndim != 2 or loads.shape[0] != len(self.s) or not loads.shape[1]:
            raise ValueError("gas must have shape (cells, cases) with at least one case")
        _checked(loads, "gas")
        return splu(self.matrix()).solve(np.asfortranarray(loads))

    def matrix(self):
        """Return the cell balance matrix in CSC format [m^3/s]."""
        _checked(self.speed, "speed")
        if not np.all(_checked(self.duct, "duct") > 0):
            raise ValueError("duct must be above 0")
        if not np.any(self.speed > 0):
            raise ValueError("nothing pumps: there is no steady state")
        half = self.length / (2 * self.duct)
        c = 1 / (half[1:] + half[:-1])
        a = diags([np.r_[c, 0] + np.r_[0, c] + self.speed, -c, -c], [0, 1, -1])
        if self.ring:
            e, k = 1 / (half[0] + half[-1]), len(self.s) - 1
            a = a + coo_array(([e, e, -e, -e], ([0, k, 0, k], [0, k, k, 0])), shape=a.shape)
        return a.tocsc()
