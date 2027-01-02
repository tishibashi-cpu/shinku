"""Two vessels at different temperatures joined by a tube: the pressures are not equal.
(docs/textbook.md) Some seconds, no SAD.

    python3 examples/chamber/transpiration.py [folder of the figure] [rays per cell]

In molecular flow the net flow stops when as many molecules go one way as the other, which is not at
equal pressure: p1 / p2 = sqrt(T1 / T2) (thermal transpiration). A gauge at room temperature on a
cold vessel therefore reads too much.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.model import Model
from shinku.kosen.plots import MUTED, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
RAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

WARM, COLD = 293.15, 77.0               # [K]
D, d, L = 0.10, 0.03, 0.12              # width and length of the vessels, tube [m]
PIECES = 6                              # of the tube
CASES = {"step in the middle": [WARM] * 3 + [COLD] * 3,
         "even fall": list(WARM + (COLD - WARM) * (np.arange(PIECES) + 0.5) / PIECES)}


def solve(tube):
    """The warm vessel holds the only source and the only pump, so there is no net flow through
    the tube, whose pieces have the temperatures ``tube``."""
    ch = Chamber().pipe("warm", D, D, ends=("pump", None))
    before = "warm"
    for k in range(PIECES):
        ch.pipe(f"tube {k}", d, L / PIECES, after=before)
        before = f"tube {k}"
    ch.pipe("cold", D, D, after=before)
    m = Model(ch, size=d / 4, n_rays=RAYS, temperature=WARM)
    m.wall_temperature({"cold": COLD, **{f"tube {k}": t for k, t in enumerate(tube)}})
    m.pump("pump", "pump", speed={"N2": 1e-4}).leak("gas", {"N2": 1e-7}, tag="pump")
    return m.solve()


def on_the_wall(r, name):
    """Mean pressure on the wall of a vessel."""
    p, area = r.model.patches, r.model.exchange.area
    k = (p.patch_tag == p.scene.tags[name]) & (area > 0)
    return np.average(r.wall("N2")[k], weights=area[k])


z = np.linspace(0.002, 2 * D + L - 0.002, 120)
axis = np.column_stack([np.zeros((len(z), 2)), z])
found = {name: solve(t) for name, t in CASES.items()}
inside = {name: r.on_curve(axis) for name, r in found.items()}
warm, cold = z < 0.8 * D, z > 1.2 * D + L
print(f"vessels at {WARM:g} K and {COLD:g} K")
for name, q in inside.items():
    p, n = q.pressure["N2"], q.density["N2"]
    wall = on_the_wall(found[name], "cold") / on_the_wall(found[name], "warm")
    print(f"  {name:20s} pressure cold / warm on the wall {wall:.4f}, on the axis "
          f"{p[cold].mean() / p[warm].mean():.4f} (theory {np.sqrt(COLD / WARM):.4f}); density on "
          f"the axis {n[cold].mean() / n[warm].mean():.3f} (theory {np.sqrt(WARM / COLD):.3f})")
print("a gauge at 293 K on a cold vessel")
for t in (77.0, 20.0, 4.5):
    print(f"  vessel at {t:g} K: pressure {np.sqrt(t / WARM):.3f} of the reading, "
          f"density {np.sqrt(WARM / t):.2f} times that of the gas in the gauge")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), constrained_layout=True)
theory = (np.sqrt(COLD / WARM), np.sqrt(WARM / COLD))
for a, what, t in zip(axes, ("pressure", "density"), theory):
    a.axvspan(1e3 * D, 1e3 * (D + L), color="#eef0f2", lw=0)
    for (name, q), color in zip(inside.items(), SERIES):
        y = getattr(q, what)["N2"]
        a.plot(1e3 * z, y / y[warm].mean(), color=color, lw=1.6, label=f"tube: {name}")
    a.axhline(t, color=MUTED, lw=1, ls="--")
    a.set(xlim=(0, 1e3 * (2 * D + L)), ylim=(0, 1.12) if what == "pressure" else (0, 2.2),
          xlabel="position on the axis [mm]", ylabel=f"{what} / that in the warm vessel",
          title=what.capitalize())
    top = a.get_ylim()[1]
    for x, text in ((D / 2, f"{WARM:.0f} K"), (D + L / 2, "tube"), (1.5 * D + L, f"{COLD:.0f} K")):
        a.text(1e3 * x, 0.04 * top, text, ha="center", color=MUTED)
    style(a)
axes[0].text(4, theory[0] + 0.02, "$\\sqrt{T_2/T_1}$", color=MUTED)
axes[1].text(4, theory[1] + 0.04, "$\\sqrt{T_1/T_2}$", color=MUTED)
axes[0].legend(loc="center left", bbox_to_anchor=(0, 0.3), frameon=False)
fig.savefig(out / "transpiration.png", dpi=160)
