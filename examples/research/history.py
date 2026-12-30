"""Pressure and beam loss while the wall cleans up, with two chambers replaced on the way
(docs/research.md). Some seconds.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/research/history.py [folder of the figure]

The ring and the light of the tutorial. The direct light is spread over the cross-section, as in
measurements of the yield; reflections and the pressure in three dimensions are left out.
"""

import sys
from pathlib import Path

import numpy as np

import shinku
from shinku.kagero.scatter import bremsstrahlung
from shinku.kiryu.chamber import racetrack
from shinku.kiryu.conductance import duct
from shinku.kiryu.gas import YIELDS
from shinku.kiryu.line import Line
from shinku.kosen.plots import INK, MUTED, SERIES, style
from shinku.research.dynamics import forecast
from shinku.research.vacuum import loss_weights

tutorial = Path(__file__).parents[1] / "tutorial"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

# photons per second and metre at 0.5 A, in cells of 0.5 m
CURRENT = 0.5
ring = shinku.Lattice(tutorial / "ring.sad", "RING")
light = ring.light(tutorial / "wall.wall3d", (18, 27), CURRENT, upstream=14, size="none",
                   h_res=0.02, n_number=24)
d = light.on_wall(e_min=10)
cell = d.histogram(d.s, np.linspace(18, 27, 19), "photons")[0] / 0.5
flux = np.tile(cell, 24)                                    # 24 equal cells of the lattice

co = YIELDS["copper"]["CO"]
line = Line(np.linspace(0, 216, len(flux) + 1), duct(racetrack(0.090, 0.050), "CO"), ring=True)
line.pump(0.002, (0, 216)).source(2e-10, (0, 216))          # without light [Pa m^2/s]
for s in 4.5 * np.arange(48) + 4.35:
    line.pump(0.06, s)
weights = loss_weights(line, bremsstrahlung(0.01, "CO"))

# 40 runs of 50 A h; then a stop, in which the chambers from 81 to 90 m are replaced; 40 more
hours = 50 / CURRENT
n = 80
retain = np.ones((n, len(flux)))
replaced = (line.s > 81) & (line.s < 90)
retain[40, replaced] = 0.0
common = dict(eta=co.eta0 * line.length, scale=co.d0, alpha=co.alpha, weights=weights)
seconds = np.full(n, hours * 3600)
local = forecast(line, np.tile(flux, (n, 1)), seconds, retain=retain, **common)

# the usual way: one dose for the whole ring, which knows nothing of the new chambers
mean = np.full_like(flux, flux.mean())
one = forecast(line, np.tile(mean, (n, 1)), seconds, **common)

ah = 50 * (np.arange(n) + 1)
print("beam dose [A h]    loss from CO [1/h]    one dose for all    pressure 81-90 m    elsewhere [Pa]")
for i in (0, 9, 39, 40, 41, 49, 79):
    print(f"{ah[i]:10d} {3600 * local.loss[i]:20.3e} {3600 * one.loss[i]:20.3e} "
          f"{local.pressure[i, replaced].mean():18.2e} {local.pressure[i, ~replaced].mean():16.2e}")
share = (weights * local.pressure[40])[replaced].sum() / local.loss[40]
print(f"in the first 50 A h after the stop, {100 * share:.0f} % of the loss is in these 9 m")
back = np.nonzero(local.loss[40:] < 1.1 * local.loss[39])[0]
print(f"the loss is back within 10 % of the value before after {50 * (back[0] + 1)} A h")

import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(2, 1, figsize=(8, 5.4), layout="constrained")
ax[0].plot(ah - 25, 3600 * local.loss, "o-", ms=3, color=SERIES[0], label="dose of every place")
ax[0].plot(ah - 25, 3600 * one.loss, color=MUTED, lw=1.4, ls="--", label="one dose for the ring")
ax[0].set_yscale("log")
ax[0].legend(frameon=False)
style(ax[0], "beam dose [A h]", "beam loss from CO [1/h]")
for i, c in ((39, INK), (40, SERIES[1]), (49, SERIES[0])):
    ax[1].plot(line.s, local.pressure[i], color=c, lw=1.4,
               label=f"{ah[i] - 50} to {ah[i]} A h" + (", new chambers" if i == 40 else ""))
ax[1].set_xlim(54, 117)
ax[1].set_yscale("log")
ax[1].legend(frameon=False)
style(ax[1], "s [m]", "pressure of CO [Pa]")
fig.savefig(out / "history.png", dpi=130)
