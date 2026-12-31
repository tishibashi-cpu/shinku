"""How holes in a surface raise its pumping: the sticking of a cavity, seen from its mouth.
(docs/textbook.md) About a minute, no SAD.

    python3 examples/chamber/cavity.py [folder of the figure] [molecules per case]

A molecule that is not kept at the first hit gets more chances before it finds the way out.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.conductance import speed_at
from shinku.kosen.plots import SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40_000

D = 0.010                               # of the holes [m]; only depth / diameter matters
STICKING = [0.001, 0.01, 0.1, 0.7]      # of the flat surface
DEPTH = np.array([0.25, 0.5, 1, 2, 4, 8, 16])           # in diameters
SHARE = 0.6                             # of a plate that is holes


def cavity(s, depth):
    """Part of the molecules entering a hole that stays in it, and its standard error."""
    ch = Chamber(n_arc=96).pipe("wall", D, depth * D, ends=("mouth", "wall"))
    r = speed_at(ch, "mouth", pumps={"wall": s}, gases=["H2"], n=N)
    return r.pumped["H2"], r.pumped["H2"] * r.error["H2"] / r.speed["H2"]


def mixed(s, depth):
    """If every part of the wall saw the mouth equally well. The wall has 1 + 4 depth / D
    times the area of the mouth."""
    return s / (s + (1 - s) / (1 + 4 * depth))


def deep(s):
    """Very deep hole, small s: gas that diffuses inwards while the wall takes it away."""
    x = 4 * np.sqrt(s / 3)
    return x / (1 + x)


found = {s: np.array([cavity(s, q) for q in DEPTH]) for s in STICKING}
print("sticking of a hole, seen from its mouth")
print("  flat  " + "".join(f"{'%g d' % q:>9}" for q in DEPTH) + "   very deep   depth d / sqrt(3 s)")
for s in STICKING:
    print(f"  {s:5g} " + "".join(f"{w:9.4f}" for w in found[s][:, 0])
          + f"   {deep(s):9.4f}   {1 / np.sqrt(3 * s):.1f} d")
    print("     +- " + "".join(f"{e:9.4f}" for e in found[s][:, 1]))
print(f"plate with holes 4 d deep on {100 * SHARE:.0f}% of its area, against a flat plate")
gain = [(SHARE * found[s][DEPTH == 4][0, 0] + (1 - SHARE) * s) / s for s in STICKING]
for s, g in zip(STICKING, gain):
    print(f"  sticking {s:5g} -> {g * s:.4f}, {g:.1f} times")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.2), width_ratios=[1.35, 1],
                             constrained_layout=True)
x = np.geomspace(0.2, 20, 100)
for s, color in zip(STICKING, SERIES):
    ax.plot(x, mixed(s, x), color=color, lw=1.1, ls="--")
    ax.errorbar(DEPTH, *found[s].T, fmt="o-", ms=5, lw=1.4, color=color)
    ax.text(21, found[s][-1, 0], f"s = {s:g}", va="center")
ax.plot([], [], "o-", color="#666666", label="molecules followed")
ax.plot([], [], "--", color="#666666", label="well-mixed cavity")
ax.set(xscale="log", yscale="log", xlim=(0.2, 48), ylim=(1.5e-3, 1.3),
       xlabel="depth / diameter of the hole", ylabel="sticking seen from the mouth",
       title="Hole whose wall has the sticking s")
ax.set_xticks([0.25, 1, 4, 16], ["0.25", "1", "4", "16"])
ax.legend(loc="lower right", frameon=False)
bars = bx.bar(range(len(STICKING)), gain, width=0.55, color=SERIES[: len(STICKING)])
bx.bar_label(bars, [f"{g:.1f}" for g in gain], padding=3)
bx.set_xticks(range(len(STICKING)), [f"{s:g}" for s in STICKING])
bx.set(ylim=(0, 1.1 * max(gain)), xlabel="sticking s of the flat surface",
       ylabel="pumping / that of a flat plate",
       title=f"Plate, holes 4 d deep on {100 * SHARE:.0f}% of it")
for a in (ax, bx):
    style(a)
fig.savefig(out / "cavity.png", dpi=160)
