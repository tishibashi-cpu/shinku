"""What does one sensor, or one gauge, depend on? One more solution instead of many
(docs/research.md). A few seconds, no SAD.

    python3 examples/research/derivatives.py [folder of the figure]

Invented: a copper mask with a sensor on its back, and a round beam pipe with two pumps.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kiryu.patches import Patches, exchange
from shinku.kiryu.solve import Kiryu, view
from shinku.kosen.heat import HeatModel
from shinku.kosen.plots import SERIES, style
from shinku.kosen.scene import Scene
from shinku.research.heat import temperature_sensitivity
from shinku.research.vacuum import chamber_sensitivity

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

# 1. the mask: 60 x 20 x 16 mm, light on its top, water behind one half, the sensor behind the other
SENSOR = (0.0505, 0.0005, 0.0085)


def mask(place, h=12000.0, watts=300.0):
    """Light on a strip, 6 mm long, around x = place."""
    m = HeatModel("box", cell=1e-3)
    m.add("copper", 391, (0, 0.06), (0, 0.02), (0, 0.016))
    m.cool(h, 1, 0.0, a=(0.0, 0.030), name="water", temperature=25.0)
    m.heat_area(watts, 1, 0.02, a=(place - 0.003, place + 0.003))
    return m


r = temperature_sensitivity(mask(0.020), SENSOR)
weight = r.power[:, -1].mean(axis=1)                        # light on the top face [K/W]
x = r.result.centers[0]
print(f"sensor {r.value:.1f} C with 300 W at x = 20 mm")
print(f"10 % less heat transfer to the water: {-0.1 * 12000 * r.film['water']:+.2f} K")
print("light at x   from the weights   calculated again")
again = []
for place in (0.008, 0.020, 0.035, 0.050):
    m = np.abs(x - place) < 0.003
    full = float(mask(place).solve().at([SENSOR])[0])
    again.append((place, (full - 25) / 300))
    print(f"{1e3 * place:7.0f} mm {25 + 300 * weight[m].mean():14.2f} C {full:14.2f} C")

# 2. the beam pipe: 2 m long, radius 45 mm, gas from every part, pumps at 0.4 and 1.6 m, a gauge at 1 m
a = 2 * np.pi * np.arange(48) / 48
ring = np.c_[0.045 * np.cos(a), 0.045 * np.sin(a)]
k = np.arange(48)
q = (k + 1) % 48
scene = Scene()
scene.add_mesh(np.vstack([np.c_[ring, 0 * a], np.c_[ring, 0 * a + 2.0]]),
               np.vstack([np.c_[k, q, q + 48], np.c_[k, q + 48, k + 48]]), "wall")
for name, z in (("start", 0.0), ("end", 2.0)):
    scene.add_mesh(np.vstack([np.c_[ring, 0 * a + z], [[0, 0, z]]]), np.c_[k, q, 0 * k + 48], name)
patches = Patches(scene, np.linspace(0, 2.0, 41), 4, axis=((0, 0, 0), (0, 0, 1)))
flow = exchange(patches, 1024)


def pipe(first=0.10, second=0.10):
    """Two pumping sections 0.1 m long; speeds at their surface for CO [m3/s]."""
    m = Kiryu(flow)
    m.add_pump("near 0.4 m", patches.select(s=(0.35, 0.45)), speed={"CO": first})
    m.add_pump("near 1.6 m", patches.select(s=(1.55, 1.65)), speed={"CO": second})
    return m


# twice as much gas in the first half
gas = 1e14 * flow.area * np.where(patches.piece < 20, 2.0, 1.0)
gauge = view(patches, [[0, 0, 1.0]], 4096)
c = chamber_sensitivity(pipe(), gas, gauge)
print(f"\ngauge {c.pressure[0]:.2e} Pa")
more = [pipe(*v).solve(gas).pressure_at(gauge)[0] for v in ((0.11, 0.10), (0.10, 0.11))]
for (name, d), p in zip(c.by_speed.items(), more):
    print(f"10 % more speed {name}: {0.01 * d[0] / c.pressure[0]:+.2%} from the derivative, "
          f"{p / c.pressure[0] - 1:+.2%} calculated again")

import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4), layout="constrained")
ax[0].plot(1e3 * x, weight, color=SERIES[0], label="from one solution")
ax[0].plot(*zip(*[(1e3 * u, v) for u, v in again]), "o", color=SERIES[1],
           label="light there, calculated again")
ax[0].axvspan(0, 30, ymax=0.04, color=SERIES[2], lw=0)
ax[0].annotate("water below", (2, 0.045), xycoords=("data", "axes fraction"), fontsize=8)
style(ax[0], "x of the light [mm]", "sensor [K/W]")
part = np.array([np.average(c.by_gas[0][patches.piece == i], weights=flow.area[patches.piece == i])
                 for i in range(40)])
ax[1].step(np.linspace(0.025, 1.975, 40), part / part.max(), color=SERIES[0], where="mid")
for u in (0.4, 1.6):
    ax[1].axvspan(u - 0.05, u + 0.05, color=SERIES[2], alpha=0.4, lw=0)
    ax[1].annotate("pump", (u, 0.95), xycoords=("data", "axes fraction"), ha="center", fontsize=8)
style(ax[1], "z of the gas source [m]", "effect on the gauge at 1 m\nrelative to the largest")
ax[0].legend(frameon=False, fontsize=8)
for b in ax:
    b.set_ylim(0, 1.2 * b.get_ylim()[1])
fig.savefig(out / "derivatives.png", dpi=130)
