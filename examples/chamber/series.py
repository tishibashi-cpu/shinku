"""Conductances in series: when 1 / C = 1 / C1 + 1 / C2 fails, and what a bend costs.
(docs/textbook.md) One to two minutes, no SAD.

    python3 examples/chamber/series.py [folder of the figure] [molecules per case]

The formula counts the resistance of the inlet once for every piece. That is right if a large
vessel lies between the pieces, but not if they are joined directly.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.conductance import conductance, tube_transmission
from shinku.kosen.plots import MUTED, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000

D = 0.040                               # of the tubes [m]


def through(ch):
    """Part of the molecules that gets through, and its standard error."""
    r = conductance(ch, "in", "out", ["N2"], n=N)
    return r.transmission, r.transmission * r.error["N2"] / r.value["N2"]


def tube(length):
    return tube_transmission(length, 1.0)               # length in diameters


# 1. a tube cut into two halves, on paper
print("two tubes of length L / 2 joined to one of length L: part that gets through")
print("  L / d   followed            formula   1/C1 + 1/C2      with one inlet")
length = np.array([0.5, 1, 2, 5, 10, 20])
followed = []
for q in length:
    ch = Chamber(n_arc=96).pipe("a", D, q / 2 * D, ends=("in", None))
    followed.append(through(ch.pipe("b", D, q / 2 * D, after="a", ends=(None, "out"))))
    w, half = tube(q), tube(q / 2)
    plain, once = half / 2, 1 / (2 / half - 1)
    print(f"  {q:5.1f}   {followed[-1][0]:.4f} +- {followed[-1][1]:.4f}   {w:.4f}   "
          f"{plain:.4f} ({100 * (plain / w - 1):+5.1f}%)  {once:.4f} ({100 * (once / w - 1):+5.1f}%)")
followed = np.array(followed)

# 2. the same two tubes with a vessel between them
print("two tubes of 2 d with a vessel (width and length in d) between them")
half = tube(2)
print(f"  1/C1 + 1/C2: {half / 2:.4f}, joined directly: {tube(4):.4f}")
vessels = []
for size in (2, 4, 8):
    ch = Chamber(n_arc=96).pipe("a", D, 2 * D, ends=("in", None))
    ch.pipe("vessel", size * D, size * D, after="a")
    vessels.append(through(ch.pipe("b", D, 2 * D, after="vessel", ends=(None, "out"))))
    print(f"  vessel {size} d: {vessels[-1][0]:.4f} +- {vessels[-1][1]:.4f}")

# 3. a bend of 90 deg between two straight pieces of one diameter
print("bend of 90 deg between two pieces of 1 d")
for radius in (0.6, 1.0, 1.5):
    ch = Chamber(n_arc=96).pipe("a", D, D, ends=("in", None))
    ch.bend("bend", D, radius * D, 90, after="a")
    w, e = through(ch.pipe("b", D, D, after="bend", ends=(None, "out")))
    axis = 2 + radius * np.pi / 2
    same = brentq(lambda q: tube(q) - w, 0.1, 50)
    print(f"  radius {radius:.1f} d: {w:.4f} +- {e:.4f}, straight tube as long as the axis "
          f"({axis:.2f} d) {tube(axis):.4f}; as a straight tube of {same:.2f} d")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.2), constrained_layout=True)
x = np.geomspace(0.4, 25, 100)
w, h = np.array([tube(q) for q in x]), np.array([tube(q / 2) for q in x])
ref = np.array([tube(q) for q in length])
ax.axhline(1, color=MUTED, lw=1, ls="--")
ax.plot(x, h / 2 / w, color=SERIES[1], lw=1.6, label="$1/C = 1/C_1 + 1/C_2$")
ax.plot(x, 1 / (2 / h - 1) / w, color=SERIES[2], lw=1.6, label="with the inlet counted once")
ax.errorbar(length, followed[:, 0] / ref, followed[:, 1] / ref, fmt="o", ms=5, color=SERIES[0],
            label="molecules followed")
ax.set(xscale="log", ylim=(0.5, 1.1), xlabel="length of the whole tube / diameter",
       ylabel="conductance / that of one tube", title="Two halves joined directly")
ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
ax.legend(loc="lower right", frameon=False)
v = np.array(vessels)
bx.axhline(half / 2, color=SERIES[1], lw=1.6)
bx.text(3.45, half / 2 - 0.004, "$1/C = 1/C_1 + 1/C_2$", ha="right", va="top")
bx.axhline(tube(4), color=SERIES[2], lw=1.6)
bx.text(3.45, tube(4) + 0.002, "one tube of 4 d", ha="right", va="bottom")
bx.errorbar([1, 2, 3], v[:, 0], v[:, 1], fmt="o", ms=6, color=SERIES[0])
bx.set(xlim=(0.5, 3.5), ylim=(0.15, 0.25), xlabel="vessel between the tubes, width and length / $d$",
       ylabel="conductance / $(A\\,v/4)$", title="Two tubes of 2 d with a vessel between")
bx.set_xticks([1, 2, 3], ["2", "4", "8"])
for a in (ax, bx):
    style(a)
fig.savefig(out / "series.png", dpi=160)
