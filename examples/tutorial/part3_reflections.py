"""Tutorial, part 3: reflections (docs/tutorials/reflections.md). About two minutes.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 part3_reflections.py [folder of the figures]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import shinku
from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.plots import plot_profile, plot_reflectivity
from shinku.kosen.reflect import Surface

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

# 1. how much copper reflects
copper = Reflectivity.from_layers(Layer("Cu", 8.96))
plot_reflectivity(copper, (5e-3, 20e-3, 69e-3, 0.2)).figure.savefig(out / "reflectivity.png", dpi=130)
for e in (30, 100, 300, 1000, 3136):
    print(f"{e:5d} eV: " + ", ".join(f"{copper(np.array([float(e)]), np.array([a]))[0]:.3f}"
                                     for a in (5e-3, 20e-3, 69e-3)))

# 2. light on the chamber of part 2, with three surfaces. The range goes on behind the cell, for the
# light that comes back
ring = shinku.Lattice(here / "ring.sad", "RING")
direct = ring.light(here / "wall.wall3d", (18, 32), current=0.5, upstream=12, size="none",
                    h_res=0.01, n_number=24)
rough = dict(sigma=0.4e-6, corr=20e-6)              # rms height, correlation length [m]
surfaces = {"smooth": Surface(copper), "rough, Kirchhoff": Surface(copper, **rough),
            "rough, facets": Surface(copper, **rough, model="facet")}


def dark_total(d):
    """Photons per second in the shadow."""
    return d.between(22.11, 22.30).total("photons")[0]


cases = {"direct": direct.deposits}
print("\nabsorbed in one cell (18 to 27 m) and in the shadow (22.11 to 22.30 m)")
for name, surface in surfaces.items():
    d = cases[name] = direct.reflected(surface, n_photons=50_000).deposits
    cell, dark = d.between(18, 27), d.between(22.11, 22.30)
    later = cell.order > 0
    (p, e), (n, f) = dark.total(), dark.total("photons")
    print(f"{name:18} after a reflection {100 * cell.power[later].sum() / cell.power.sum():5.2f} % "
          f"of the power, {100 * cell.photons[later].sum() / cell.photons.sum():5.1f} % of the "
          f"photons; shadow {p:.2f} +- {e:.2f} W, {n:.2e} +- {f:.0e} photons/s")
soft = cases["direct"].between(22.11, 22.30)
print(f"direct light in the shadow: {soft.photons.sum():.2e} photons/s, "
      f"{1e6 * soft.power.sum():.0f} uW, {soft.power.sum() / soft.photons.sum() / 1.602e-19:.3f} eV, "
      f"{1e3 * abs(soft.y).min():.0f} to {1e3 * abs(soft.y).max():.0f} mm from the middle")
bright = cases["direct"].between(21, 21.6)
print(f"photons on the bend: {bright.photons.sum() / 0.6 * 0.19:.2e} /s on the same length")

# the same for the photons above 10 eV alone, which release gas; the others are not followed
E_MIN = 10
hard = {"direct": direct.on_wall(e_min=E_MIN)}
print(f"\nphotons above {E_MIN} eV absorbed in the shadow")
for name, surface in surfaces.items():
    light = direct.reflected(surface, n_photons=50_000, e_min=E_MIN)
    hard[name] = light.on_wall(e_min=E_MIN)
for name, d in hard.items():
    n, f = d.between(22.11, 22.30).total("photons")
    print(f"{name:18} {n:.2e} +- {f:.0e} photons/s, {100 * n / dark_total(cases[name]):.0f} % of all")

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True, layout="constrained")
for ax, data, title in zip(axes, (cases, hard), ("all photons", f"photons above {E_MIN} eV")):
    plot_profile(data, np.arange(18, 27.001, 0.05), ax=ax, weight="photons", log=True)
    ax.set_title(title, loc="left")
axes[0].set_ylim(1e16, 3e19)
axes[0].set_xlabel("")
axes[1].get_legend().remove()
fig.savefig(out / "reflections_profile.png", dpi=130)

# 3. how often the photons in the shadow were reflected
dark = cases["rough, Kirchhoff"].between(22.11, 22.30)
share = np.bincount(np.minimum(dark.order, 10), dark.photons, 11) / dark.photons.sum()
print("reflections before the shadow: " + ", ".join(
    f"{k if k < 10 else '10 and more'}: {100 * v:.0f} %" for k, v in enumerate(share)))

# 4. how many macro-photons
print("\nphotons in the shadow against the number of macro-photons")
for n in (500, 5_000, 50_000):
    v = [direct.reflected(surfaces["rough, Kirchhoff"], n_photons=n, seed=k)
         .deposits.between(22.11, 22.30).total("photons") for k in (1, 2)]
    print(f"{n:7d}: " + ", ".join(f"{a:.3e} +- {100 * b / a:.1f} %" for a, b in v))
