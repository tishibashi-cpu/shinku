"""Pressure that grows by itself: ions and a warm wall (docs/research.md). A second, no SAD.

    python3 examples/research/feedback.py [folder of the figure]

Invented: a round beam pipe of 60 mm with a pump every 8 m, and CO. At the critical current the ions
free more gas than the pumps take. Between pumps of large speed it is known from a formula.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.constants import E_CHARGE
from shinku.kiryu.chamber import circle
from shinku.kiryu.conductance import duct
from shinku.kiryu.line import Line
from shinku.kosen.plots import MUTED, SERIES, new_axes, style
from shinku.research.dynamics import critical_current, equilibrium, ion_feedback

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

SIGMA = 1.5e-22                     # ionization of CO by the beam [m^2]; typical at some GeV
ETA = 3.0                           # molecules for each ion, a wall that is not clean
SPACING = 8.0                       # from pump to pump [m]
pipe = duct(circle(0.060), "CO")    # conductance times length [m^4/s]


def section(speed):
    """Half of a pump at each end: one period of a long line."""
    line = Line(np.linspace(0, SPACING, 401), pipe)
    return line.pump(speed / 2, 0.0).pump(speed / 2, SPACING).source(5e-10, (0, SPACING))


formula = np.pi**2 * pipe * E_CHARGE / (ETA * SIGMA * SPACING**2)
print(f"duct {pipe:.4f} m^4/s; pumps of any speed: critical current {formula:.2f} A (formula)")
for speed in (1e4, 0.2, 0.1, 0.05):
    line = section(speed)
    ic = critical_current(line, ion_feedback(line, ETA, SIGMA))
    print(f"pump {speed:8g} m^3/s: {ic:.3f} A")

# the wall warms with the square of the current, as from image currents, most in the middle
line = section(0.1)
ion = ion_feedback(line, ETA, SIGMA)
limit = critical_current(line, ion)
shape = np.sin(np.pi * line.s / SPACING)
current = np.linspace(0, 0.97 * limit, 60)
cases = {"no feedback": {}, "ions": dict(ion=ion),
         "ions and warm wall": dict(ion=ion, thermal=2e-10 * line.length, activation=9000.0)}
ax = new_axes(size=(8.0, 3.8))
print("\nmean pressure [Pa]          " + "".join(f"{x:>10.2f} A" for x in current[[0, 20, 40, 59]]))
for (name, extra), color in zip(cases.items(), (MUTED, SERIES[0], SERIES[1])):
    p = []
    for i in current:
        rise = 25 * (i / limit)**2 * shape                  # [K]
        p.append(equilibrium(line, i, lambda p: 293.15 + rise,
                             photon_load=3e-9 * line.length * i, **extra).pressure.mean())
    print(f"{name:28}" + "".join(f"{p[k]:12.2e}" for k in (0, 20, 40, 59)))
    ax.plot(current, p, color=color, lw=1.6, label=name)
ax.axvline(limit, color=MUTED, lw=1, ls="--")
ax.annotate("critical current", (limit, 0), (-4, 6), xycoords=("data", "axes fraction"),
            textcoords="offset points", ha="right", color=MUTED)
ax.set_yscale("log")
ax.legend(frameon=False)
style(ax, "beam current [A]", "mean pressure of CO [Pa]").figure.savefig(out / "feedback.png", dpi=130)
