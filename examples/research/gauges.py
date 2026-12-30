"""What do the gauges of a ring determine, and where would more gauges and pumps help?
(docs/research.md) Some seconds, no SAD.

    python3 examples/research/gauges.py [folder of the figures]

Invented: a ring of 216 m with a pump every 4.5 m, a gauge at every fourth pump, and three new
chambers that still give off much more gas than the others. The "measured" values are calculated
from known parameters, with noise.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kagero.scatter import bremsstrahlung
from shinku.kiryu.chamber import racetrack
from shinku.kiryu.conductance import duct
from shinku.kiryu.line import Line
from shinku.kosen.plots import INK, MUTED, SERIES, style
from shinku.research.vacuum import (
    Gas,
    Observation,
    allocate,
    loss_weights,
    reconstruct,
    select_gauges,
    sensitivity,
)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

LENGTH, HALF = 216.0, 4.5
edges = np.linspace(0, LENGTH, 48 * 9 + 1)                  # cells of 0.5 m
pumps = HALF * np.arange(48) + 2.25
new = [(63, 67.5), (67.5, 72), (148.5, 153)]                # the new chambers
gauges = pumps[::4]

# unknown: factors on the assumed gas loads and speeds
names = ["H2, old wall", "CO, old wall", "gas of the new chambers", "H2 speed", "CO speed"]
truth = np.array([1.3, 0.8, 0.6, 0.7, 1.1])
load = {"H2": 8e-9, "CO": 2e-9}                             # assumed for the old wall [Pa m^2/s]
speed = {"H2": 0.10, "CO": 0.06}                            # assumed for each pump [m^3/s]
gauge_reads = {"H2": 0.42, "CO": 1.05}                      # of a gauge calibrated for N2


def model(gas):
    """The line, and what each of the five factors multiplies."""
    line = Line(edges, duct(racetrack(0.090, 0.050), gas), ring=True)
    line.pump(0.002, (0, LENGTH))                           # known: a little speed everywhere
    n = len(line.s)
    source, pump = np.zeros((n, 5)), np.zeros((n, 5))
    source[:, 0 if gas == "H2" else 1] = line._put(load[gas], (0, LENGTH))
    source[:, 2] = sum(line._put(20 * load[gas], q) for q in new)
    pump[:, 3 if gas == "H2" else 4] = sum(line._put(speed[gas], s) for s in pumps)
    return line, source, pump


def rows(gas, line):
    """What every kind of reading shows for 1 Pa of this gas in a cell."""
    at = np.array([line._put(1.0, s) for s in pumps])
    return {"gauges": gauge_reads[gas] * at[::4], "all places": gauge_reads[gas] * at,
            "RGA": np.array([(gas == g) * at[0] for g in load]),        # one, at the first pump
            "lifetime": loss_weights(line, bremsstrahlung(0.01, gas))[None]}


models = {g: model(g) for g in load}
seen = {g: rows(g, models[g][0]) for g in load}
real = {}
for g, (line, source, pump) in models.items():
    a = Line(edges, line.duct, ring=True)
    a.gas, a.speed = source @ truth, line.speed + pump @ truth
    real[g] = a.solve()


def observation(kinds, noise):
    """The readings of these kinds, with an error of 5 % each (lifetime: 10 %)."""
    data = np.concatenate([sum(seen[g][k] @ real[g] for g in load) for k in kinds])
    error = np.concatenate([(0.10 if k == "lifetime" else 0.05)
                            * sum(seen[g][k] @ real[g] for g in load) for k in kinds])
    gases = [Gas(*models[g], np.vstack([seen[g][k] for k in kinds])) for g in load]
    return Observation(gases, data + error * noise.standard_normal(len(data)), error)


# 1. what the readings determine: standard deviation of each factor, without other knowledge
print(f"{'':26}" + "".join(f"{n:>25}" for n in names))
print(f"{'true factor':26}" + "".join(f"{v:25.2f}" for v in truth))
fits = {}
for title, kinds in (("gauges", ["gauges"]), ("gauges, RGA", ["gauges", "RGA"]),
                     ("gauges, RGA, lifetime", ["gauges", "RGA", "lifetime"])):
    q = observation(kinds, np.random.default_rng(2))
    # known without the readings: every factor is 1 within a factor of about 2
    fits[title] = f = reconstruct([q], np.ones(5), prior=1.0, prior_error=0.5)
    print(f"{title:26}" + "".join(f"{f'{x:.2f} +- {s:.2f} ({d:.2g})':>25}"
                                  for x, s, d in zip(f.x, f.std, f.data_std)))
print("(in brackets: the error from the readings alone, without the 1 +- 0.5 assumed before)")
fit = fits["gauges, RGA, lifetime"]
other = reconstruct([q], [3, 0.2, 2, 0.3, 3], prior=1.0, prior_error=0.5)
print(f"another start changes the result by at most {np.abs(other.x - fit.x).max():.1e}")

# 2. four more gauges: at which pumps?
every = reconstruct([observation(["all places"], np.random.default_rng(3))], fit.x)
free = np.setdiff1d(np.arange(48), np.arange(0, 48, 4))
picked, after = select_gauges(every.data_jacobian[free], 4, 0.5, existing=fit.data_jacobian)
print("\nmore gauges, best first: " + ", ".join(f"{pumps[free[i]]:.2f} m" for i in picked))
print(f"{'errors before':26}" + "".join(f"{v:25.2f}" for v in fit.std))
print(f"{'errors with them':26}" + "".join(f"{v:25.2f}" for v in after))

# 3. 0.5 m^3/s more for CO: which of the places between the pumps?
line, source, pump = models["CO"]
line.gas, line.speed = source @ fit.x, line.speed + pump @ fit.x
w = loss_weights(line, bremsstrahlung(0.01, "CO"))
places = np.searchsorted(edges, pumps + HALF / 2 - 1e-6, side="right") - 1
places[-1] = 0
best = allocate(line, w, 0.5, places, limit=0.15)
before = sensitivity(line, w)
even, top = np.zeros(len(line.s)), np.zeros(len(line.s))
even[places] = 0.5 / len(places)
top[places[np.argsort(-before.pressure[places])[:4]]] = 0.125
print("\nbeam loss from CO [1/h]")
losses = {"now": 0.0, "0.5 m^3/s evenly": even, "at the 4 highest places": top, "allocate": best}
for name, more in losses.items():
    v = sensitivity(line, w, more).loss
    print(f"  {name:26}{3600 * v:.3e}  {100 * (v / before.loss - 1):+.1f} %")
large = np.nonzero(best > 0.01)[0]
print("  allocate, largest: " + ", ".join(f"{best[i]:.3f} m^3/s at {line.s[i]:.1f} m" for i in large)
      + f"; {best.sum() - best[large].sum():.3f} spread over the others")

# figures
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True, layout="constrained",
                       height_ratios=(3, 3, 1.4))
for k, g in enumerate(load):
    ax[0].plot(line.s, real[g], color=MUTED, lw=3, alpha=0.4, label="true" if k else None)
    ax[0].plot(line.s, fit.pressures[0][k], color=SERIES[k], lw=1.4, label=f"{g}, from the readings")
first = q.data[:len(gauges)]
ax[0].errorbar(gauges, first, q.error[:len(gauges)], fmt="o", ms=4, color=INK, label="gauge readings")
for i in picked:
    ax[0].axvline(pumps[free[i]], color=SERIES[2], lw=1.2, ls="--",
                  label="gauge to add" if i == picked[0] else None)
ax[0].set_ylim(0)
ax[0].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
style(ax[0], None, "pressure [Pa]")
ax[1].plot(line.s, before.pressure, color=MUTED, lw=1.4, label="CO now")
ax[1].plot(line.s, sensitivity(line, w, best).pressure, color=SERIES[1], lw=1.4,
           label="CO with allocate")
ax[1].set_ylim(0)
ax[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
style(ax[1], None, "pressure [Pa]")
ax[2].bar(line.s[places], best[places], width=2.5, color=SERIES[0])
style(ax[2], "s [m]", "speed added\n[m$^3$/s]")
fig.savefig(out / "gauges.png", dpi=130)
