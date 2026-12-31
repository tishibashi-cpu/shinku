"""Measuring a pumping speed: where the gauge belongs, and why the gas enters away from the pump.
(docs/textbook.md) About half a minute, no SAD.

    python3 examples/chamber/test_dome.py [folder of the figure] [rays per cell]

The pump takes a known part of the molecules that arrive, so its speed is known: S = H A v / 4 for
gas that arrives evenly from all directions, as from a large vessel. Here gas is let into a dome of
diameter D on the pump, and the speed is taken as in a measurement: gas flow / pressure at the gauge.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.gas import mean_speed
from shinku.kiryu.model import Model
from shinku.kosen.plots import INK, MUTED, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
RAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

D = 0.10                                # of the dome and of the pump [m]
HEIGHT, INLET = 1.5 * D, 1.0 * D        # of the dome; of the end of the gas inlet
PARTS = [0.1, 0.3, 1.0]                 # H: part of the arriving molecules that the pump keeps
SEEDS = [1, 2, 3, 4]
edges = np.linspace(0, HEIGHT, 16)      # bands of the wall, D / 10 high
z = (edges[:-1] + edges[1:]) / 2 / D
WAYS = ["gas to the ceiling", "narrow beam into the pump"]


def measured(seed):
    """Measured / true speed, {(way, H): one value per band of the wall}."""
    ch = Chamber(n_arc=48).pipe("wall", D, HEIGHT, ends=("pump", "ceiling"))
    # the end of the inlet: a small body whose upper face gives off the gas
    ch.pipe("inlet", 0.08 * D, 0.05 * D, start=(0, 0, INLET - 0.05 * D), ends=("inlet", "tip"),
            solid=True)
    m = Model(ch, size=D / 10, n_rays=RAYS, seed=seed)
    p, area = m.patches, m.exchange.area
    wall = p.patch_tag == p.scene.tags["wall"]
    band = np.digitize(p.center[:, 2], edges) - 1
    found = {}
    for h in PARTS:
        m.kiryu.pumps.clear()
        m.pump("pump", "pump", sticking=h)
        true = h * m.area("pump") * mean_speed("N2") / 4
        # A beam arrives at the pump first: H stays, the rest starts from there.
        for way, tag, flow in ((WAYS[0], "tip", 1.0), (WAYS[1], "pump", 1.0 - h)):
            if flow == 0:
                continue                # everything is pumped at once: no pressure at all
            m.sources.clear()
            m.leak("gas", {"N2": flow}, tag=tag)
            q = m.solve().wall("N2")
            found[way, h] = np.array([area[wall & (band == k)].sum() / (area * q)[
                wall & (band == k)].sum() for k in range(len(z))]) / true
    return found


runs = [measured(s) for s in SEEDS]
mean = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
error = {k: np.std([r[k] for r in runs], axis=0, ddof=1) / len(runs) ** 0.5 for k in runs[0]}

print("measured / true speed, gauge on the side wall at the height z")
print("  z / D " + "".join(f"{'H = %g' % h:>18}" for h in PARTS))
print(WAYS[0])
for zz in (0.1, 0.5, 1.0, 1.4):
    row = [f"{np.interp(zz, z, mean[WAYS[0], h]):.3f} +- {np.interp(zz, z, error[WAYS[0], h]):.3f}"
           for h in PARTS]
    print(f"  {zz:5.2f} " + "".join(f"{q:>18}" for q in row))
print(WAYS[1])
for h in PARTS[:2]:
    q = mean[WAYS[1], h]
    print(f"  H = {h:g}: {q.min():.3f} to {q.max():.3f} at all heights, 1 / (1 - H) = {1 / (1 - h):.3f}")

fig, (dx, ax) = plt.subplots(1, 2, figsize=(8.6, 4.6), width_ratios=[0.75, 1.2],
                             constrained_layout=True)
dx.plot([-0.5, -0.5, 0.5, 0.5], [0, 1.5, 1.5, 0], color=INK, lw=1.4)
dx.fill([-0.5, 0.5, 0.5, -0.5], [0, 0, -0.13, -0.13], color="#c3c9cf")
dx.text(0, -0.065, "pump", ha="center", va="center", color=INK)
dx.plot([0.5, 0, 0], [0.85, 0.85, 1.0], color=MUTED, lw=3)
dx.annotate("", (0, 1.32), (0, 1.02), arrowprops=dict(arrowstyle="->", color=SERIES[0]))
dx.text(0.05, 1.17, "gas", color=INK)
dx.plot([-0.5, -0.72], [0.5, 0.5], color=INK, lw=3)
dx.text(-0.78, 0.5, "gauge\nat $D/2$", ha="right", va="center", color=INK)
dx.annotate("", (0.62, 1.5), (0.62, 0), arrowprops=dict(arrowstyle="<->", color=MUTED))
dx.text(0.66, 0.75, "1.5 $D$", color=MUTED, va="center")
dx.set(xlim=(-1.35, 1.05), ylim=(-0.2, 1.6), aspect="equal", title="Test dome")
dx.axis("off")
ax.axvline(1, color=MUTED, lw=1, ls="--")
ax.axhline(0.5, color=MUTED, lw=1, ls=":")
for h, color in zip(PARTS, SERIES):
    ax.errorbar(mean[WAYS[0], h], z, xerr=error[WAYS[0], h], fmt="o-", ms=4, lw=1.3, color=color,
                label=f"H = {h:g}")
    if (WAYS[1], h) in mean:
        ax.plot(mean[WAYS[1], h], z, ls="-.", lw=1.3, color=color,
                label=f"H = {h:g}, narrow beam into the pump")
ax.text(1.98, 0.52, "gauge at $D/2$", ha="right", color=MUTED)
ax.set(xlim=(0.4, 2.0), ylim=(0, 1.5), xlabel="measured speed / true speed",
       ylabel="height of the gauge / $D$", title="Part H of the arriving gas is pumped")
ax.legend(loc="upper right", facecolor="white", edgecolor="none", framealpha=1)
style(ax)
fig.savefig(out / "test_dome.png", dpi=160)
