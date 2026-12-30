"""How far does the light on a mask change with the errors of the magnets? (docs/research.md)
About a minute for 20 sets of errors.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/research/magnet_errors.py [folder of the figure]

The ring and the chamber of the tutorial. The closed orbit is not corrected. A corrected ring
needs its own errors, see docs/errors.md; ``ensemble`` also takes the files of shinku-errors.
"""

import sys
from pathlib import Path

import numpy as np

import shinku
from shinku.kosen.plots import SERIES, new_axes, style
from shinku.kosen.wall3d import Wall3D
from shinku.research.diagnostics import ensemble

tutorial = Path(__file__).parents[1] / "tutorial"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

ring = shinku.Lattice(tutorial / "ring.sad", "RING")
wall = Wall3D.read(tutorial / "wall.wall3d")
MASK = (21.70, 22.12)                                       # [m]; the light lands on its slope
COOLED = 0.5                                                # [mm] up and down from the middle


def measure(lattice, rng):
    """Power on the mask [W], and how far its middle is from the plane of the ring [mm]."""
    d = lattice.light(wall, MASK, current=0.5, upstream=12, size="none", h_res=5e-3).deposits
    return [d.power.sum(), 1e3 * abs(np.average(d.y, weights=d.power))]


without = measure(ring, None)
errors = [dict(elements=["QF", "QD"], dx=50e-6, dy=50e-6, roll=0.0, k1=1e-3)]
limit = [1.05 * without[0], COOLED]                         # 5 % more power; off the cooled part
r = ensemble(ring, errors, range(1, 21), measure, limit)

rows = ("power [W]", "off the middle [mm]")
print(f"{'':22}{'no errors':>10}{'5 %':>10}{'50 %':>10}{'95 %':>10}{'limit':>10}   above the limit")
for k, name in enumerate(rows):
    q = r["quantiles"][:, k]
    print(f"{name:22}{without[k]:10.4g}" + "".join(f"{v:10.4g}" for v in q) + f"{limit[k]:10.4g}   "
          f"{r['probability'][k]:.0%}, 95 % interval {r['lower'][k]:.0%} to {r['upper'][k]:.0%}")

ax = new_axes(size=(8.0, 3.2))
v = np.sort(r["samples"][:, 1])
ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=SERIES[0], lw=1.8,
        label="20 sets of errors")
ax.axvline(limit[1], color=SERIES[1], lw=1.2, ls="--", label="cooled part")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
style(ax, "distance of the light from the middle of the mask [mm]", "share of the sets below")
ax.figure.savefig(out / "magnet_errors.png", dpi=130)
