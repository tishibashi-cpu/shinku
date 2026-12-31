"""SuperKEKB LER: gauges next to places that were opened or replaced in the shutdown of 2025. How well do
the first six weeks foretell the following five months? (docs/results/superkekb.md) Some seconds, no SAD.

    python3 examples/superkekb/conditioning.py [folder of the figure]

Each gauge is looked at alone. Its reading per ampere is that of the old walls, as before the
shutdown, plus gas from the new surface, whose yield falls as (1 + dose/D0)^-alpha with a dose that
starts from 0. The size of the new part and alpha are fitted to the run 2025c only; ``forecast``
then goes on through 2026ab. The second part does the same for bellows that were replaced in the
winter stop between the two runs, from the first 600 A h of 2026ab, and also with getters that
fill and are activated again.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.constants import K_BOLTZMANN
from shinku.kiryu.line import Line
from shinku.kosen.plots import INK, MUTED, style
from shinku.research.dynamics import forecast

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)
data = np.genfromtxt(Path(__file__).parent / "data/ler_gauges.csv", delimiter=",", names=True,
                     dtype=None, encoding=None, skip_header=2)
WORK = {"D03_L03": "D03V4, collimator moved to here", "D03_L04": "D03V4, collimator moved to here",
        "D06_L24": "D06V2, collimator taken out", "D06_L25": "D06V2, collimator taken out",
        "D02_L17": "D02V1, new heads", "D05_L23": "D05V1, new heads",
        "D01_L10": "flange opened, cleaned", "D01_L15": "flange opened, cleaned"}

before, first, later = (data["run"] == r for r in ("2024c", "2025c", "2026ab"))
since = first | later
q = data["dose_Ah"][since]                                  # beam dose since the shutdown [A h]
fit = first[since]

# One cell with a constant pumping speed; the size of the gas load is fitted, so no speed is needed.
# The light at a place goes with the current, so the dose is counted in A h of beam, not in photons.
place = Line([0, 1], 1.0)
place.pump(1.0, (0, 1))
D0 = 1.0                                                    # [A h]; any value far below the doses
edges = np.geomspace(5, 1.05 * q[-1], 200)                  # short intervals of dose
alphas = np.arange(0, 3.001, 0.02)
yields = []
for a in alphas:                                            # current 1 A: the duration is the dose
    r = forecast(place, np.ones((200, 1)), np.diff(np.r_[0, edges]) * 3600, 1.0, D0 * 3600, a)
    yields.append(r.pressure[1:, 0])


def extrapolate(y, dose, old, days):
    """Smallest relative deviations on these days; the reading per ampere of all days, and alpha."""
    decay = np.array([np.interp(dose, (edges[1:] * edges[:-1])**0.5, v) for v in yields])
    decay /= decay[:, :1]
    s = decay[:, days] / y[days]
    size = np.maximum((s * (1 - old / y[days])).sum(1) / (s**2).sum(1), 0)
    chi = (((old + size[:, None] * decay[:, days]) / y[days] - 1) ** 2).sum(1)
    i = np.argmin(chi)
    return old + size[i] * decay[i], alphas[i]


rng = np.random.default_rng(1)
result = {}
print("readings in 1e-8 Pa/A                              before  first day  end 2025c  end 2026ab"
      "   alpha           measured / forecast at 700, 2000, 4000 A h")
for g, work in WORK.items():
    per_a = data[g] / data["current_A"]
    old = np.median(per_a[before][-10:])
    y = per_a[since]
    line, alpha = extrapolate(y, q, old, np.nonzero(fit)[0])
    # spread: the same with days drawn at random
    many = [extrapolate(y, q, old, rng.choice(np.nonzero(fit)[0], fit.sum()))
            for _ in range(300)]
    band = np.percentile([m[0] for m in many], [2.5, 97.5], axis=0)
    low, high = np.percentile([m[1] for m in many], [2.5, 97.5])
    ratio = [np.median((y / line)[later[since] & (abs(q - d) < 150)]) for d in (700, 2000, 4000)]
    result[g] = old, y, line, band
    print(f"{g}  {work:33}{1e8 * old:11.1f}{1e8 * y[0]:11.1f}{1e8 * np.median(y[fit][-5:]):11.1f}"
          f"{1e8 * np.median(y[-10:]):12.1f}   {alpha:.2f} ({low:.2f} to {high:.2f})   "
          + "  ".join(f"{r:.2f}" for r in ratio))
all_ratios = np.array([v[1] / v[2] for v in result.values()])[:, ~fit]
print(f"2026ab, all days and gauges: measured / forecast {np.median(all_ratios):.2f}, 95 % within "
      + "{:.2f} to {:.2f}".format(*np.percentile(all_ratios, [2.5, 97.5])))
no_dose = np.array([v[1] / v[0] for v in result.values()])
print(f"without the new surfaces (reading as before): measured / expected up to "
      f"{no_dose[:, fit].max():.0f} in 2025c, {no_dose[:, ~fit].max():.0f} in 2026ab")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

fig, ax = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, layout="constrained")
for a, (g, (old, y, line, band)) in zip(ax.T.flat, result.items()):
    a.fill_between(q, *band, color=INK, alpha=0.15, lw=0)
    a.plot(q[fit], line[fit], color=INK, lw=1.4, label="fit, 2025c")
    a.plot(q[~fit], line[~fit], color=INK, lw=1.4, ls="--", label="forecast, 2026ab")
    a.plot(q, y, "o", ms=2.6, color="#f47230", label="measured")
    a.axhline(old, color=MUTED, lw=1.2, ls=":", label="before the shutdown")
    a.set_xscale("log")
    a.set_yscale("log")
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_title(f"{g}\n{WORK[g]}", fontsize=9, loc="left")
    style(a, None, None)
fig.supxlabel("beam dose since the shutdown [A h]", fontsize=10)
fig.supylabel("reading per current [Pa/A]", fontsize=10)
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
fig.savefig(out / "superkekb_conditioning.png", dpi=130)

# Bellows replaced in the winter stop, when all getters of the ring were activated too. The gas of
# the old walls after that is not known: between nothing and as much as in the last days before the stop.
data = np.genfromtxt(Path(__file__).parent / "data/ler_gauges_winter.csv", delimiter=",", names=True,
                     dtype=None, encoding=None, skip_header=2)
before, since = data["run"] == "2025c", data["run"] == "2026ab"
q = data["dose_Ah"][since] - 601.0                          # beam dose since the winter stop [A h]
fit = q < 600
# days without beam on which these gauges rose slowly to 5e-4 Pa: getters activated once more [A h]
ACTIVATED = {"D11_L21": (378, 1156), "D04_L02": (378, 1156, 2938), "D04_L03": (378, 1156, 2938)}

# Getters that fill: speed s0 (that of the other pumps is 1) times exp(-taken/capacity). All
# combinations of alpha, s0 and capacity at once, as the cells of a line that do not touch.
grid = [v.ravel() for v in np.meshgrid(np.arange(0.2, 1.61, 0.05), np.geomspace(0.3, 30, 13),
                                       np.geomspace(0.1, 1e3, 25), indexing="ij")]
many = Line(np.arange(len(grid[0]) + 1.0), 1e-30)
many.pump(1.0, (0, len(grid[0])))                          # 1 per cell of 1 m
UNIT = 1 / (K_BOLTZMANN * 293.15)                           # a gas load of 1 at the first dose


def fill_and_activate(y, times):
    """The curve with getters on the days q, the best (alpha, s0, capacity), and the days compared."""
    ends = np.unique(np.r_[0, np.geomspace(1, 4200, 300), times])
    r = forecast(many, np.ones((len(ends) - 1, len(grid[0]))), np.diff(ends), UNIT, D0, grid[0],
                 getter=grid[1], capacity=grid[2], activated=np.isin(ends[:-1], times)[:, None])
    curve = np.log(r.pressure[np.searchsorted(ends, q, side="right") - 1]).T
    settled = np.all([(q < t) | (q > t + 100) for t in times], axis=0)  # not the gas of the heating
    miss = np.log(y) - curve
    use = settled & fit
    size = miss[:, use].mean(1)
    i = np.argmin(np.abs(miss[:, use] - size[:, None]).mean(1))
    return np.exp(curve[i] + size[i]), [v[i] for v in grid], settled


print("\nbellows replaced in the winter; readings in 1e-8 Pa/A, fit to the first 600 A h"
      "\n         before  first day  600 A h  June   gas of the old walls   alpha"
      "   measured / forecast after 600 A h (95 % within)")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True, layout="constrained")
for a, g in zip(ax, ("D11_L21", "D04_L02", "D04_L03")):
    per_a = data[g] / data["current_A"]
    y, last = per_a[since], np.median(per_a[before][-10:])
    head = (f"{g}{1e8 * last:8.1f}{1e8 * y[0]:11.0f}{1e8 * np.median(y[fit][-5:]):9.1f}"
            f"{1e8 * np.median(y[-10:]):6.1f}")
    a.plot(q, y, "o", ms=2.6, color="#f47230", label="measured")
    for name, old, c in (("as before the stop", last, INK), ("none", 0.0, "#257de0")):
        line, alpha = extrapolate(y, q, old, np.nonzero(fit)[0])
        x = (y / line)[~fit]
        print(f"{head:41}   {name:20}{alpha:8.2f}{np.median(x):10.2f}  "
              "({:.2f} to {:.2f})".format(*np.percentile(x, [2.5, 97.5])))
        head = ""
        a.plot(q[fit], line[fit], color=c, lw=1.4)
        a.plot(q[~fit], line[~fit], color=c, lw=1.4, ls="--", label=f"gas of the old walls: {name}")
    line, best, settled = fill_and_activate(y, ACTIVATED[g])
    x = (y / line)[~fit & settled]
    print(f"{'':41}   {'none, getters fill':20}{best[0]:8.2f}{np.median(x):10.2f}  "
          "({:.2f} to {:.2f})".format(*np.percentile(x, [2.5, 97.5]))
          + f"   s0 {best[1]:.2g}, capacity {best[2]:.2g}")
    a.plot(q[fit], line[fit], color="#2a9d5c", lw=1.4)
    a.plot(q[~fit], line[~fit], color="#2a9d5c", lw=1.4, ls="--", label="none, and getters that fill")
    a.axhline(last, color=MUTED, lw=1.2, ls=":", label="before the stop")
    for k, x in enumerate(ACTIVATED[g]):
        a.axvline(x, color=MUTED, lw=1, alpha=0.6, zorder=0, label=None if k else "getters activated")
    a.set_xscale("log")
    a.set_yscale("log")
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_title(f"{g}, bellows replaced", fontsize=9, loc="left")
    style(a, None, None)
fig.supxlabel("beam dose since the winter stop [A h]; fit to 600, then forecast (dashed)", fontsize=10)
fig.supylabel("reading per current [Pa/A]", fontsize=10)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
fig.savefig(out / "superkekb_bellows.png", dpi=130)
