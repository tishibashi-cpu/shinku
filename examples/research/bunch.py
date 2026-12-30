"""Bunch and Touschek lifetime against the current of the bunch: scattering inside the bunch and a wake
(docs/research.md). Half a minute.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/research/bunch.py [folder of the figure]

The ring of the tutorials, but at 1 GeV, with 1 % coupling and an invented broadband impedance.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.constants import C_LIGHT, E_CHARGE
from shinku.kagero import touschek as ts
from shinku.kagero.optics import ring_optics
from shinku.kosen.plots import MUTED, SERIES, style
from shinku.research.bunch import bunch_shape, damping_times, equilibrium_beam, wake_strength

out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)
text = (Path(__file__).parents[1] / "tutorial/ring.sad").read_text()
text = text.replace("MOMENTUM = 3e9", "MOMENTUM = 1e9").replace("VOLT=3e6", "VOLT=5e5")

optics = ring_optics(text, "RING")
damping = damping_times(text, "RING")
e1 = optics.ring["e1"]
turn = optics.circumference / C_LIGHT
print(f"without current: emittance {1e9 * e1:.1f} nm, energy spread {optics.ring['energy_spread']:.2e}, "
      f"damping times {1e3 * damping[0]:.0f}, {1e3 * damping[1]:.0f}, {1e3 * damping[2]:.0f} ms")

# an invented resonator with Q = 1: |Z/n| of 0.5 ohm, 10 GHz, for all of the ring
z = np.linspace(-0.12, 0.12, 961)
w0 = 2 * np.pi * 10e9
shunt = 0.5 * w0 * turn / (2 * np.pi)                       # [ohm]
t = (z - z[0]) / C_LIGHT
w1 = w0 * 0.75**0.5
wake = w0 * shunt * np.exp(-w0 * t / 2) * (np.cos(w1 * t) - w0 / 2 / w1 * np.sin(w1 * t))   # [V/C]

print("\n  mA   particles  emittance [nm]  energy spread   length [mm]         "
      " Touschek [min]")
print("                                               scattering   + wake   as at 0   scattering"
      "   + wake")
rows = []
for current in (0.03, 0.1, 0.3, 1.0, 2.0):                   # of one bunch [mA]
    n = current * 1e-3 * turn / E_CHARGE
    b = equilibrium_beam(optics, n, damping, e2=0.01 * e1, coupled=1.0)
    start = equilibrium_beam(optics, 0, damping, e2=0.01 * e1)
    shape = bunch_shape(z, b.sigma_z, wake, wake_strength(optics, n, b.sigma_delta))
    life = []
    for q in (start, b):
        beam = ts.beam(optics, *q[:4])
        life.append(1 / ts.from_linear(optics, beam, optics.ring["bucket_height"], n).rate / 60)
    life.append(life[1] / shape.collisions)
    rows.append([current, b.e1 / e1, b.sigma_delta / start.sigma_delta, b.sigma_z / start.sigma_z,
                 shape.rms / start.sigma_z, *life])
    print(f"{current:4.2f} {n:11.2e} {1e9 * b.e1:10.1f} {b.sigma_delta:17.2e} {1e3 * b.sigma_z:11.1f} "
          f"{1e3 * shape.rms:10.1f} {life[0]:9.0f} {life[1]:12.0f} {life[2]:8.0f}")

import matplotlib.pyplot as plt  # noqa: E402

r = np.array(rows).T
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
for y, c, label in ((r[1], SERIES[0], "emittance"), (r[2], SERIES[1], "energy spread"),
                    (r[4], SERIES[2], "length, with wake")):
    ax[0].plot(r[0], y, "o-", ms=4, color=c, label=label)
style(ax[0], "bunch current [mA]", "relative to no current")
for y, c, label in ((r[5], MUTED, "bunch as without current"), (r[6], SERIES[0], "scattering"),
                    (r[7], SERIES[1], "scattering and wake")):
    ax[1].loglog(r[0], y, "o-", ms=4, color=c, label=label)
style(ax[1], "bunch current [mA]", "Touschek lifetime [min]")
gauss = np.exp(-0.5 * (z / b.sigma_z) ** 2) / b.sigma_z / (2 * np.pi) ** 0.5
ax[2].plot(1e3 * z, 1e-3 * gauss, color=MUTED, label="Gaussian")
ax[2].plot(1e3 * z, 1e-3 * shape.density, color=SERIES[1], label=f"with wake, {current:g} mA")
ax[2].set_xlim(-60, 60)
style(ax[2], "z [mm], head at the right", "density [1/mm]")
for a in ax:
    a.set_ylim(top=a.get_ylim()[1] * (3 if a is ax[1] else 1.25))
    a.legend(frameon=False, fontsize=8, loc="upper left" if a is not ax[1] else "upper right")
fig.savefig(out / "bunch.png", dpi=130)
