"""What a bakeout does: water on the wall and hydrogen in the steel, with and without heating.
(docs/textbook.md) About a minute, no SAD.

    python3 examples/chamber/bakeout.py [folder of the figure] [rays per cell]

The water that sticks to the wall comes off as 1/t for years. Heating for a day frees it in hours, and
what is left is hydrogen from inside the metal. A part that stays cold keeps its water.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shinku.kiryu.chamber import Chamber
from shinku.kiryu.gas import Adsorption, Diffusion, bake
from shinku.kiryu.model import Model
from shinku.kiryu.pumpdown import pump_down
from shinku.kosen.plots import INK, SERIES, style

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(parents=True, exist_ok=True)
RAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 512

HOUR, DAY = 3600.0, 86400.0
D, S = 0.30, 0.05                       # diameter and length [m], pump [m^3/s]
START, LONG = 10 * HOUR, 24 * HOUR      # of the bakeout, with 2 h for warming up and cooling down
# hydrogen in austenitic steel: diffusivity from 2.2e-12 m^2/s at 300 deg C and 0.5 eV; walls of
# 2 mm that lose gas on both sides, a year old; content chosen for 3e-9 Pa m/s after a day at 150 deg C
HYDROGEN = {"thickness": 1e-3, "diffusivity": 1.4e-16, "energy": 48.2e3, "age": 365 * DAY}
CONTENT = 3.8e3                         # [Pa m^3 per m^3], 0.4 ppm by weight


def run(times, celsius=None, cold=False):
    """Pressures of the vessel; celsius: of the bakeout; cold: the end plate is not heated."""
    ch = Chamber(24).pipe("body", D, D, ends=("pump", "plate"))
    m = Model(ch, size=0.08, n_rays=RAYS).pump("pump", "pump", speed={"H2O": S, "H2": S})
    heat = None if celsius is None else bake(273.15 + celsius, START, LONG)
    for tag in ("body", "plate"):
        m.adsorption(tag, {"H2O": Adsorption()})
        # the law is relative to the rate of a wall that is not heated
        m.outgassing({tag: {"H2": Diffusion(**HYDROGEN).rate(HOUR, CONTENT)}}, name=f"hydrogen {tag}",
                     law=Diffusion(**HYDROGEN, temperature=None if cold and tag == "plate" else heat))
    return m, pump_down(m, times, temperature=heat if heat is None or not cold else {"body": heat})


t = np.unique(np.r_[np.geomspace(60, 300 * DAY, 90), np.linspace(START, START + LONG + 6 * HOUR, 50)])
CASES = {"no bakeout": (None, False), "80 °C, 24 h": (80, False), "150 °C, 24 h": (150, False),
         "150 °C, end plate cold": (150, True)}
found = {name: run(t, *c) for name, c in CASES.items()}
print("pressure [Pa] and part of the water that is still on the wall")
print(f"{'':26}{'after 10 h':>12}{'3 days':>12}{'30 days':>12}{'300 days':>12}{'water left':>12}")
for name, (m, h) in found.items():
    p = h.mean()["total"]
    left = h.on_wall("H2O")[-1] / h.on_wall("H2O")[0]
    row = "".join(f"{np.exp(np.interp(np.log(q * DAY), np.log(t), np.log(p))):12.1e}"
                  for q in (10 / 24, 3, 30, 300))
    print(f"{name:26}{row}{100 * left:11.1f}%")
m, h = found["150 °C, end plate cold"]
k = np.argmin(abs(t - 3 * DAY))
plate = h.on_wall("H2O", "plate")
print(f"end plate cold: after 3 days water {h.mean()['H2O'][k]:.1e} Pa, hydrogen "
      f"{h.mean()['H2'][k]:.1e} Pa; water on the plate {100 * plate[k] / plate[0]:.0f}% of the start")

WEEK = np.array([HOUR, 7 * DAY])
TEMPERATURES = [20, 60, 80, 100, 120, 150, 200, 250]
print("a week after the start of the pump, bakeout of 24 h")
late = {}


def small(x):
    """A pressure as text."""
    return f"{x:.1e}" if x > 1e-14 else "< 1e-14"


for c in TEMPERATURES:
    m, h = run(WEEK, None if c == 20 else c)
    late[c] = {g: h.mean()[g][-1] for g in ("H2O", "H2")}
    q = late[c]["H2"] * S / (m.area("body") + m.area("plate"))
    print(f"  {c:3d} °C: water {small(late[c]['H2O'])} Pa, hydrogen {late[c]['H2']:.1e} Pa "
          f"({q:.1e} Pa m^3/(s m^2))")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.35, 1]})
ax.axvspan(START / DAY, (START + LONG + 4 * HOUR) / DAY, color="#eef0f2", lw=0)
ax.text(np.sqrt(START * (START + LONG + 4 * HOUR)) / DAY, 2e-2, "bakeout", ha="center", fontsize=8)
for (name, (m, h)), color in zip(found.items(), (INK, *SERIES)):
    ax.loglog(t / DAY, h.mean()["total"], color=color, lw=1.6, label=name)
ax.set(xlim=(t[0] / DAY, 300), ylim=(1e-9, 1e-1), xlabel="time since the start of the pump [days]",
       ylabel="pressure [Pa]", title="Water and hydrogen together")
ax.legend(loc="lower left", frameon=False)
for (g, name), color in zip((("H2O", "water"), ("H2", "hydrogen")), SERIES[1:]):
    bx.semilogy(TEMPERATURES, [late[c][g] for c in TEMPERATURES], "o-", ms=4, color=color, lw=1.6,
                label=name)
bx.set(ylim=(1e-11, 1e-5), xlabel="temperature of the bakeout [°C]", ylabel="partial pressure [Pa]",
       title="After one week", xticks=range(50, 251, 50))
bx.legend(loc="upper right", frameon=False)
for a in (ax, bx):
    style(a)
fig.savefig(out / "bakeout.png", dpi=160)
