"""Calculated losses of the invented ring against a (made-up) current record:  python compare.py

1. The record of one value a minute: points of undisturbed decay with only this ring filled.
2. The calculation at these points, with optics, aperture and tracking done once.
3. measured = a x gas + b x Touschek: what the calculation lacks, and in which part.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kagero.inputfile import read_input
from shinku.kagero.lifetime import ring, run
from shinku.kagero.measured import decay_points, fit

here = Path(__file__).parent
d = read_input(here / "touschek.toml")
d["tracking"].update(turns=200, places=8, directions=0)     # few, for a quick example
prepared = ring(d, here, lambda t: print(t, file=sys.stderr))


def losses(current, pressure, emittance_y):
    """(gas, Touschek) [1/s] at a current [A], a mean pressure [Pa] and an emittance [m]."""
    d["beam"]["current"] = current
    d["touschek"]["emittance_y"] = emittance_y
    d["pressure"][0]["value"] = pressure
    r = run(d, here, prepared=prepared)
    return r.rate, r.ring.touschek.rate


def pressure(current):
    return 5e-8 + 3e-7 * current


# The "measurement": gas losses 1.3 times and Touschek losses 1.6 times the calculated ones.
rng = np.random.default_rng(1)
t, c, other, ey = [], [], [], []
x = 0.8
for k in range(240):
    e = (1.0e-9, 3.0e-9)[k // 40 % 2]               # the beam is made thicker now and then
    g, q = losses(x, pressure(x), e)
    x = 0.8 if k % 60 == 59 else x * np.exp(-60 * (1.3 * g + 1.6 * q))
    t.append(60.0 * k)
    c.append(x * (1 + 1e-5 * rng.standard_normal()))
    other.append(0.5 if k > 200 else 0.0)           # then the other beam is filled too
    ey.append(e)

p = decay_points(t, c, minimum=0.1, other=other, other_maximum=0.01)
calc = np.array([losses(x, pressure(x), ey[i]) for i, x in zip(p["index"], p["current"])])
f = fit(p["rate"], *calc.T)
print(f"{len(p['rate'])} of {len(t)} points used")
print(f"measured / calculated losses, median: {np.median(p['rate'] / calc.sum(1)):.2f}")
print(f"gas x {f.gas:.2f} +- {f.errors[0]:.2f}, Touschek x {f.touschek:.2f} +- {f.errors[1]:.2f}, "
      f"R2 {f.r2:.3f}, correlation of the two parts {f.correlation:.2f}")
