"""Is it the water, the light or a sensor? Patterns in the temperatures of twelve masks
(docs/research.md). A second, no SAD.

    python3 examples/research/temperatures.py [folder of the figure]

Invented: three cooling lines with four masks each, one behind the other. The "measured" values are
calculated with less water in line 2 from the hour 50 on, and a drift of one sensor, with noise.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kosen.plots import MUTED, SERIES, style
from shinku.kosen.water import water_film
from shinku.research.diagnostics import diagnose

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

FLOW, INLET = np.array([4.0, 4.0, 4.0]), 25.0               # [L/min] per line, [C]
power = np.array([900, 1100, 1000, 800, 1200, 1000, 900, 1100, 1000, 1000, 1200, 900.0])  # [W] at 1 A
WALL, LENGTH = 5e-3, 0.30           # copper between light and water [K/W]; cooled length [m]


def temperatures(current, flow=FLOW, light=1.0):
    """At the twelve sensors [C]: water that warms along the line, film and copper."""
    t = []
    for k in range(3):
        film = water_film(flow[k], 8e-3)
        p = current * light * power[4 * k:4 * k + 4]
        water = INLET + film.rise_per_watt * np.cumsum(p)
        t.append(water + p * (WALL + 1 / (film.h * np.pi * 8e-3 * LENGTH)))
    return np.concatenate(t)


# the current goes up and down; less water in line 2 from 50 h, sensor 11 drifts from 90 h
rng = np.random.default_rng(4)
hours = np.arange(0, 144, 1.0)
current = 0.9 + 0.1 * np.sin(hours / 9)
predicted = np.array([temperatures(i) for i in current])
measured = np.array([temperatures(i, FLOW * (1, 0.93 if h >= 50 else 1, 1))
                     for h, i in zip(hours, current)])
measured[:, 10] += np.clip(hours - 90, 0, None) * 0.05
measured += rng.normal(0, 0.3, measured.shape)              # [K]
measured[20:26, 3] = np.nan                                 # a sensor that was not read

# what 1 % less water in a line, 1 % more light, or 1 K too much of one sensor do, at 0.9 A
base = temperatures(0.9)
patterns = {f"water of line {k + 1}": temperatures(0.9, FLOW * np.where(np.arange(3) == k, 0.99, 1))
            - base for k in range(3)}
patterns["light"] = temperatures(0.9, light=1.01) - base
patterns["sensor 11"] = np.eye(12)[10]
z, found = diagnose(measured, predicted, 0.3, patterns, threshold=4.0, persistence=3)

print(f"{'pattern':18}{'first alert [h]':>16}{'alerts':>8}{'amplitude, 60-90 h':>20}"
      f"{'chi2 per reading':>18}")
late = (hours >= 60) & (hours < 90)
for name, q in found.items():
    first = hours[q["alert"]]
    print(f"{name:18}{first[0] if len(first) else '-':>16}{q['alert'].sum():8d}"
          f"{q['amplitude'][late].mean():20.2f}{q['residual_chi2'][late].mean() / 12:18.2f}")

import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, layout="constrained")
for k in range(12):
    d = measured[:, k] - predicted[:, k]
    ax[0].plot(hours, d, lw=1, color=SERIES[1] if 4 <= k < 8 else SERIES[2] if k == 10 else MUTED,
               alpha=1 if 4 <= k < 8 or k == 10 else 0.4,
               label={4: "line 2", 10: "sensor 11", 0: "others"}.get(k))
style(ax[0], None, "measured - calculated [K]")
for (name, q), c in zip(found.items(), (MUTED, SERIES[1], "#bbbbbb", SERIES[0], SERIES[2])):
    ax[1].plot(hours, q["score"], lw=1.4, color=c, label=name)
ax[1].axhline(4, color=MUTED, lw=1, ls="--")
style(ax[1], "time [h]", "score")
for a in ax:
    a.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.savefig(out / "temperatures.png", dpi=130)
