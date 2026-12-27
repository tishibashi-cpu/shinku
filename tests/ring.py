"""An invented ring without SAD: a closed polygon of bends and straights."""

import math

from shinku.kosen.wall import element_frame
from test_sources import _table


def ring_table(n=8, straight=1.0, length=1.0):
    """n equal bends in the global frame (closed orbit on the axis)."""
    t = _table([("DRIFT", {"L": straight}),
                ("BEND", {"L": length, "ANGLE": 2 * math.pi / n})] * n)
    for i in range(len(t) - 1):
        r, _, _, es = element_frame(t, i, t.s[i + 1])
        t.geometry[i + 1, :3] = r
        # SAD's frame has s along (cos chi1, sin chi1, 0) for chi2 = 0
        t.geometry[i + 1, 3] = math.atan2(es[1], es[0])
    return t
