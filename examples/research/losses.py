"""Where a ring loses its Touschek particles, and what the lifetime depends on (docs/research.md).
About a minute and a half.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/research/losses.py [folder of the figure]

The ring of the program tests, 384 m of invented magnets, with two pairs of collimator jaws.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kagero import touschek as ts
from shinku.kagero.aperture import Jaws, aperture
from shinku.kagero.optics import ring_optics
from shinku.kosen.plots import SERIES, style
from shinku.research.touschek import converge, lifetime_elasticity, loss_map

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)
text = (Path(__file__).parents[1] / "test_ring/test_ring.sad").read_text()
optics = ring_optics(text, "RING", extra=[99.6])
size = dict(e1=4e-9, e2=4e-11, sigma_z=6e-3, sigma_delta=7e-4)
beam, particles = ts.beam(optics, **size), 1e10


def track(gap_v, turns=300):
    jaws = [Jaws("V", 99.6, None, (-gap_v, gap_v)), Jaws("H", 50.0, (-12e-3, 12e-3), None)]
    return ts.Tracking(text, "RING", optics, aperture(optics, jaws=jaws, two_j=(1.0, None)), turns)


# 1. are the turns and the places enough?
good, history = converge(track(3.5e-3), beam, particles, 0.03, tolerance=0.05,
                         levels=((15, 75), (30, 150), (60, 300), (120, 600)))
print("places  turns  lifetime [s]        change")
for h in history:
    print(f"{h['places']:6d} {h['turns']:6d} {h['lifetime']:8.0f} +- {h['error']:3.0f} "
          + ("" if np.isnan(h["change"]) else f"{h['change']:12.1%}"))
print("steady" if good else "not steady", "within 5 %\n")

# 2. what one more percent of each quantity does
t = history[-1]["touschek"]
k = np.argsort(t.s)
low, high = (np.interp(optics.s, t.s[k], v[k], period=optics.circumference) for v in (t.low, t.high))
r = lifetime_elasticity(optics, particles, low, high, **size)
print("percent of lifetime for one percent more of")
print(f"  largest loss of energy that survives {r.low.sum():6.2f}\n"
      f"  largest gain                         {r.high.sum():6.2f}")
for name, v in r.beam.items():
    print(f"  {name:12} {v:30.2f}")

# 3. where the particles go, for three gaps of the vertical jaws
gaps = (5e-3, 3.5e-3, 2.5e-3)
maps = [loss_map(track(g), beam, particles, places=40, kicks=40, lowest=1e-3, highest=0.03)
        for g in gaps]
print("\nvertical gap  lifetime [s]  lost at V   at H   in the first 10 turns")
shares = []
for g, m in zip(gaps, maps):
    y = m.by_element() / m.rate
    v, h = (y[np.abs(m.table.s - s) < 1].sum() for s in (99.6, 50.0))
    shares.append((v, h))
    print(f"  +-{1e3 * g:3.1f} mm {m.lifetime:12.0f} {v:11.0%} {h:7.0%} {m.first_turns(10):12.0%}")

import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained")
ax[0].step(optics.s, 100 * r.low / optics.weights(), color=SERIES[0], where="mid", label="energy loss")
ax[0].step(optics.s, 100 * r.high / optics.weights(), color=SERIES[1], where="mid", label="energy gain")
ax[0].set_ylim(bottom=0)
style(ax[0], "s of the collision [m]", "% of lifetime per 1 % of\nacceptance, per 100 m")
x = np.arange(len(gaps))
for j, (label, c) in enumerate((("vertical jaws", SERIES[2]), ("horizontal jaws", SERIES[3]))):
    ax[1].bar(x + 0.4 * j - 0.2, [100 * s[j] for s in shares], 0.36, color=c, label=label)
ax[1].set_xticks(x, [f"±{1e3 * g:g} mm\n{m.lifetime:.0f} s" for g, m in zip(gaps, maps)])
style(ax[1], "gap of the vertical jaws, lifetime", "share of the losses [%]")
for a in ax:
    a.set_ylim(top=1.25 * a.get_ylim()[1])
    a.legend(frameon=False, ncol=2, loc="upper center")
fig.savefig(out / "losses.png", dpi=130)
