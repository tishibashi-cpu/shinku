"""Points on the beam."""

from __future__ import annotations

import numpy as np

from ..kosen.wall import reference_frame, unrolled_table


def orbit_offset(table, s, orbit=True):
    """x, y of the closed orbit (n, 2) at the positions s [m]; zero for the reference
    orbit."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    if not orbit:
        return np.zeros((len(s), 2))
    if s.min() < 0:
        table = unrolled_table(table)
    return np.column_stack([np.interp(s, table.s, table.orbit[:, k]) for k in (0, 2)])


def on_orbit(table, s, orbit=True):
    """Points (n, 3) at the positions s [m] in the frame of the scene: on the
    closed orbit of the element table (interpolated between elements), or on the
    reference orbit. s may be negative in a ring, as for the wall."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    x = orbit_offset(table, s, orbit).T
    if s.min() < 0:
        table = unrolled_table(table)
    out = np.empty((len(s), 3))
    for i, q in enumerate(s):
        r, ex, ey, _ = reference_frame(table, q)
        out[i] = r + x[0][i] * ex + x[1][i] * ey
    return out
