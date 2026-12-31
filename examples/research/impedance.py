"""Longitudinal impedance of round beam pipes from the resistance of the wall (docs/research.md).
A second, no SAD.

    python3 examples/research/impedance.py [folder of the figure]

Invented: a thick smooth wall of 2 mm; the conductivities are usual values at room temperature.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kosen.plots import SERIES, new_axes, style
from shinku.research.impedance import frequency_range, skin_depth, wall_impedance

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

RADIUS = 0.020                      # [m]
WALL = 2e-3                         # [m]
METALS = {"copper": 5.8e7, "aluminium": 3.5e7, "stainless steel": 1.4e6}      # [S/m]

print(f"round beam pipe, inner radius {1e3 * RADIUS:g} mm, at 1 GHz")
print("                 skin depth [um]   Re Z/L = Im Z/L [ohm/m]   1 % range [GHz]")
ax = new_axes(size=(6.4, 3.8))
for (name, sigma), color in zip(METALS.items(), SERIES):
    z = wall_impedance(1e9, RADIUS, sigma)
    low, high = frequency_range(RADIUS, sigma, WALL)
    print(f"{name:16} {1e6 * skin_depth(1e9, sigma):12.3f} {z.real:22.5f} "
          f"{1e-9 * low:16.2g} to {1e-9 * high:.0f}")
    f = np.geomspace(low, high, 100)
    ax.loglog(1e-9 * f, wall_impedance(f, RADIUS, sigma).real, color=color, lw=1.6, label=name)
ax.legend(frameon=False)
style(ax, "frequency [GHz]", "Re Z/L = Im Z/L [Ω/m]").figure.savefig(out / "impedance.png", dpi=130)
