"""Conductance of an orifice against theory, and why the plate is thin around the hole.
(docs/chambers.md) About a minute, no SAD.

    python3 examples/chamber/orifice.py [folder of the figure] [molecules per case]

Molecules enter the hole with the cosine distribution and are followed from wall to wall until
they leave on the other side or come back. In a wall without thickness all of them get through:
C = A v / 4. Invented: a hole of 10 mm in a plate of 10 mm.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.conductance import aperture, conductance, tube_transmission
from shinku.kosen.plots import INK, MUTED, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)

HOLE, PLATE = 0.010, 0.010                      # diameter, thickness [m]
AREA = np.pi * HOLE**2 / 4
GASES = ["H2", "N2", "CO2"]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400_000          # molecules per case


def orifice(land, plate=None, angle=None, recess=None):
    """A hole whose straight part, the land, is ``land`` long. Behind it, up to the thickness
    ``plate``, it opens as a cone at ``angle`` [deg] from the axis, or as a wide ``recess`` [m]."""
    ch = Chamber(n_arc=180)
    if plate is None:
        return ch.pipe("land", HOLE, land, ends=("in", "out"))
    first, last = HOLE, recess
    if angle is None:
        first = recess
    else:
        last = HOLE + 2 * (plate - land) * np.tan(np.radians(angle))
    if land == 0:
        return ch.pipe("back", first, plate, to=last, ends=("in", "out"))
    ch.pipe("land", HOLE, land, ends=("in", None))
    return ch.pipe("back", first, plate - land, to=last, after="land", ends=(None, "out"))


def through(chamber, inlet="in", outlet="out"):
    return conductance(chamber, inlet, outlet, GASES, n=N)


def part(r):
    """Transmission and its standard error."""
    return r.transmission, r.transmission * r.error["N2"] / r.value["N2"]


# 1. a thin orifice against C = A v / 4
r = through(orifice(0.0, PLATE, angle=60))
print("edge without thickness, cone of 60 deg behind it: C [l/s]")
for g in GASES:
    c = aperture(AREA, g)
    print(f"  {g:4s} calculated {1e3 * r.value[g]:.3f} +- {1e3 * r.error[g]:.3f}, "
          f"A v / 4 = {1e3 * c:.3f}, ratio {r.value[g] / c:.4f}")

# 2. a straight hole: the thickness costs conductance
print("straight hole: part of the molecules that gets through")
ratio = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])     # thickness / diameter
straight = np.array([part(through(orifice(q * HOLE))) for q in ratio])
for q, (w, e) in zip(ratio, straight):
    print(f"  thickness / diameter {q:5.3f}: {w:.4f} +- {e:.4f}, "
          f"Berman {tube_transmission(q, 1.0):.4f}")

# 3. the plate stays thick, only the edge of the hole is thin
cases = [("straight hole", dict(land=PLATE)),
         ("cone 30 deg, land 0.1 mm", dict(land=1e-4, plate=PLATE, angle=30)),
         ("cone 45 deg, land 0.1 mm", dict(land=1e-4, plate=PLATE, angle=45)),
         ("cone 60 deg, land 0.1 mm", dict(land=1e-4, plate=PLATE, angle=60)),
         ("cone 60 deg, land 1 mm", dict(land=1e-3, plate=PLATE, angle=60)),
         ("recess 30 mm, land 0.1 mm", dict(land=1e-4, plate=PLATE, recess=0.030))]
print("plate of 10 mm: part that gets through")
found = []
for name, k in cases:
    found.append(part(through(orifice(**k))))
    print(f"  {name:26s} {found[-1][0]:.4f} +- {found[-1][1]:.4f}")

# 4. the cone may be on either side: the conductance is the same both ways
ch = orifice(1e-4, PLATE, angle=45)
a, b = through(ch), through(ch, "out", "in")
print(f"cone 45 deg, N2: C = {1e3 * a.value['N2']:.3f} +- {1e3 * a.error['N2']:.3f} l/s, "
      f"backwards {1e3 * b.value['N2']:.3f} +- {1e3 * b.error['N2']:.3f} l/s")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.2), width_ratios=[1, 1.05],
                             constrained_layout=True)
x = np.geomspace(0.004, 2.5, 200)
ax.axhline(1, color=MUTED, lw=1, ls="--")
ax.text(2.4, 1.015, "no thickness: $C = A\\,v/4$", ha="right", color=MUTED)
ax.plot(x, [tube_transmission(q, 1.0) for q in x], color=SERIES[1], lw=1.6,
        label="Berman's formula")
ax.errorbar(ratio, straight[:, 0], straight[:, 1], fmt="o", ms=5, color=SERIES[0],
            label="molecules followed")
ax.set(xscale="log", ylim=(0.3, 1.08), xlabel="thickness / diameter of the hole",
       ylabel="conductance / $(A\\,v/4)$", title="Straight hole")
ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
ax.legend(loc="lower left", frameon=False)
style(ax)
for i, ((name, k), (w, _)) in enumerate(zip(cases, found)):
    y, r0, t = -26 * i, 1e3 * HOLE / 2, 1e3 * k["land"]
    end = 1e3 * PLATE
    r1 = 1e3 * k["recess"] / 2 if "recess" in k else r0 + (end - t) * np.tan(
        np.radians(k.get("angle", 0)))
    r2 = r1 if "recess" in k else r0
    for sign in (-1, 1):
        u = sign * np.array([32, r0, r0, r2, r1, 32])
        bx.fill(u, y - np.array([0, 0, t, t, end, end]), color="#c3c9cf", ec=INK, lw=0.7)
    bx.annotate("", (0, y - 9), (0, y + 5), arrowprops=dict(arrowstyle="->", color=SERIES[0]))
    bx.text(37, y - 1, name, va="center", color=INK)
    bx.text(37, y - 9, f"{w:.3f}", va="center", color=INK, weight="bold")
bx.set(xlim=(-34, 100), ylim=(-26 * len(cases) + 12, 8), aspect="equal",
       title="Plate of 10 mm, hole of 10 mm: conductance / $(A\\,v/4)$")
bx.axis("off")
fig.savefig(out / "orifice.png", dpi=160)
