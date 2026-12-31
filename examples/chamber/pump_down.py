"""Pumping a vessel down: what limits the pressure when, and how long a tube takes to empty.
(docs/textbook.md) About half a minute, no SAD.

    python3 examples/chamber/pump_down.py [folder of the figure] [rays per cell]

The gas in the volume is gone after seconds. Then the pressure follows the gas from the walls: water,
falling as 1/t, hydrogen from inside the steel, as 1/sqrt(t), and in the end a constant leak.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.gas import Diffusion, PowerLaw, mean_speed
from shinku.kiryu.model import Model
from shinku.kiryu.pumpdown import pump_down, volume
from shinku.kosen.plots import INK, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
RAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

# a vessel of 21 l with a pump of 50 l/s; assumed gas loads, one hour after the start of the pump
D, S = 0.30, 0.05                       # diameter and length [m], speed [m^3/s]
WATER, HYDROGEN, LEAK = 5e-6, 1e-7, 3e-10       # [Pa m^3/(s m^2)], the same, [Pa m^3/s]
vessel = Chamber().pipe("vessel", D, D, ends=("pump", "vessel"))
m = Model(vessel, size=0.05, n_rays=RAYS)
m.pump("pump", "pump", speed={g: S for g in ("N2", "H2O", "H2")})
m.outgassing({"vessel": {"H2O": WATER}}, name="water", law=PowerLaw(1.0))
# a wall of 2 mm that gives off hydrogen on both sides
m.outgassing({"vessel": {"H2": HYDROGEN}}, name="hydrogen", law=Diffusion(1e-3, 5e-16))
m.leak("leak", {"N2": LEAK}, tag="vessel")
t = np.geomspace(0.02, 3e8, 220)
h = pump_down(m, t, start={"N2": 0.01})
p = h.mean()

V = volume(m)
print(f"vessel of {1e3 * V:.1f} l, pump of {1e3 * S:g} l/s: V/S = {V / S:.2f} s")
k = (t > 1) & (t < 5)
slope = np.polyfit(t[k], np.log(p["N2"][k]), 1)[0]
print(f"  the gas of the volume falls by 1/e in {-1 / slope:.3f} s")
print("  time            pressure [Pa]   largest part        share")
for q in (10, 3600, 36e3, 30 * 86400, 1e8):
    i = np.argmin(abs(t - q))
    g = max(h.leaving, key=lambda x: p[x][i])
    share = 100 * p[g][i] / p["total"][i]
    print(f"  {t[i]:<12.3g}s   {p['total'][i]:.2e}        {g:8}         {share:.0f}%")

# a long tube, closed at one end, pumped at the other
r, L = 0.01, 0.4
tube = Model(Chamber().pipe("tube", 2 * r, L, ends=("pump", "far")), size=r / 2, n_rays=RAYS)
tube.pump("pump", "pump", sticking=1.0)
time = np.array([0, 2, 5, 10, 20, 40, 60, 80, 100]) * 1e-3
u = pump_down(tube, time, start={"N2": 1e-3})
z = np.linspace(0.001, L - 0.001, 80)
inside = u.at(np.column_stack([np.zeros((len(z), 2)), z]))["N2"]
v = mean_speed("N2")
late = np.log(inside[-3, -1] / inside[-1, -1]) / (time[-1] - time[-3])
C = np.pi * (2 * r) ** 3 * v / 12 / L
print(f"tube of {1e3 * L:g} mm, {2e3 * r:g} mm wide, open to a perfect pump at one end")
print(f"  falls by 1/e in {1e3 / late:.1f} ms; diffusion, 4 L^2 / (pi^2 D): "
      f"{4e3 * L**2 / np.pi**2 / (2 * r * v / 3):.1f} ms; volume / conductance: "
      f"{1e3 * np.pi * r * r * L / C:.1f} ms")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.3), constrained_layout=True)
ax.loglog(t, p["total"], color=INK, lw=2.2, label="total")
for (g, name), color in zip((("N2", "nitrogen: volume, then leak"), ("H2O", "water: 1/t"),
                             ("H2", "hydrogen: diffusion")), SERIES):
    ax.loglog(t, p[g], color=color, lw=1.4, label=name)
for q, name in ((60, "1 min"), (3600, "1 h"), (86400, "1 day"), (3.15e7, "1 year")):
    ax.axvline(q, color="#d5d9de", lw=0.8, zorder=0)
    ax.text(q, 1.3, name, ha="center", fontsize=8)
ax.set(xlim=(t[0], t[-1]), ylim=(1e-9, 1), xlabel="time [s]", ylabel="pressure [Pa]")
ax.set_title("Vessel with a pump", pad=20)
ax.legend(loc="upper right", frameon=False)
for i, color in zip((0, 1, 2, 3, 4, 5), plt.cm.viridis(np.linspace(0, 0.85, 6))):
    bx.plot(1e3 * z, inside[i] / inside[0].mean(), color=color, lw=1.5)
    k = 20 if i == 1 else -1                             # room for the names
    bx.text(1e3 * z[k] - 4, inside[i, k] / inside[0].mean() + (-0.045 if i == 2 else 0.012),
            f"{1e3 * time[i]:.0f} ms", ha="right", fontsize=8)
bx.set(xlim=(0, 1e3 * L), ylim=(0, 1.08), xlabel="distance from the pump [mm]",
       ylabel="pressure / that at the start")
bx.set_title("Tube, closed on the right", pad=20)
for a in (ax, bx):
    style(a)
fig.savefig(out / "pump_down.png", dpi=160)
