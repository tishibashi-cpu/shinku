"""Molecules leave a long tube as a beam: directions behind tubes of different length.
(docs/textbook.md) About a minute, no SAD.

    python3 examples/chamber/beaming.py [folder of the figure] [molecules per case]

Sources of molecular beams, gas inlets and the view of a gauge into a tube all depend on this.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.conductance import beam, tube_intensity
from shinku.kosen.plots import INK, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000

D = 0.010                               # of the tubes [m]; only length / diameter matters
LENGTH = [0.5, 2, 10]                   # in diameters
edges = np.array([0, 3, 6, 9, 12, 16, 20, 25, 30, 40, 50, 60, 70, 80, 90])
found = {q: beam(Chamber(n_arc=180).pipe("tube", D, q * D, ends=("in", "out")), "in", "out", n=N)
         for q in LENGTH}

print("part of the gas leaving that goes within an angle of the axis")
print("  length / diameter   gets through      within 10 deg     within 30 deg")
print(f"  {'thin opening':17}   {1:.4f}          {np.sin(np.radians(10)) ** 2:.4f}"
      f"            {np.sin(np.radians(30)) ** 2:.4f}")
for q, b in found.items():
    print(f"  {q:<17g}   {b.transmission:.4f}   "
          + "".join("{:8.4f} +- {:.4f}".format(*b.share(a)) for a in (10, 30)))
print("intensity (molecules per solid angle, 1: on the axis of a thin opening)")
for q, b in found.items():
    a, j, e = b.intensity(edges)
    print(f"  {q:g} d: " + ", ".join(
        f"{a[k]:.0f} deg {j[k]:.3f} +- {e[k]:.3f} (formula {tube_intensity(a[k], q, 1):.3f})"
        for k in (0, 5, 9)))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.3), constrained_layout=True)
x = np.linspace(0, 89.9, 400)
ax.plot(x, np.cos(np.radians(x)), color=INK, lw=1.4, ls="--", label="thin opening: cosine")
bx.plot(x, np.sin(np.radians(x)) ** 2, color=INK, lw=1.4, ls="--", label="thin opening")
for (q, b), color in zip(found.items(), SERIES):
    a, j, e = b.intensity(edges)
    ax.plot(x, tube_intensity(x, q, 1), color=color, lw=1.4)
    ax.errorbar(a, j, e, fmt="o", ms=4, color=color, label=f"tube of {q:g} d")
    bx.plot(x, [b.share(v)[0] for v in x], color=color, lw=1.6, label=f"tube of {q:g} d")
ax.set(xlim=(0, 90), ylim=(0, 1.05), xlabel="angle to the axis [deg]",
       ylabel="molecules per solid angle", title="Same gas entering (lines: Clausing's formula)")
bx.set(xlim=(0, 90), ylim=(0, 1.02), xlabel="angle to the axis [deg]",
       ylabel="part of the leaving gas within the angle", title="Same gas leaving")
for a, place in ((ax, "upper right"), (bx, "lower right")):
    a.legend(loc=place, frameon=False)
    style(a)
fig.savefig(out / "beaming.png", dpi=160)
