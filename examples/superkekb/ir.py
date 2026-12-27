"""SuperKEKB: light around the interaction point of both rings, with reflections
(docs/results/superkekb.md). Three minutes with four threads. The scattering factors of
copper are downloaded from CXRO (LBNL) at the first use.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 ir.py [folder of the figures]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import shinku
from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.plots import plot_3d, plot_outline, plot_profile
from shinku.kosen.reflect import Surface

here = Path(__file__).parent
RINGS = {"LER": ("sler_1802_60_1", "ASC", "+s", {"emit_x": 4.01e-9, "emit_y": 4.01e-11}),
         "HER": ("sher_5781_60_1", "ASCE", "-s", {"emit_x": 4.47e-9, "emit_y": 4.47e-11})}
PIPE = (-0.65, 0.65)                        # [m], the beam pipe at the interaction point
CROSSING = (-0.2, 0.2)                      # [m], the beam pipes of both rings are one chamber


def main(out):
    copper = Surface(Reflectivity.from_layers(Layer("Cu", 8.96)), sigma=0.67e-6, corr=9.5e-6)
    fig, axes = plt.subplots(4, 1, figsize=(9, 8.4), sharex=True, layout="constrained",
                             height_ratios=[1, 1.7, 1, 1.7])
    for pipe, ax, (name, (file, line, direction, size)) in zip(axes[::2], axes[1::2], RINGS.items()):
        ring = shinku.Lattice(here / f"{file}.sad", line, bend_ramps=True)
        light = ring.light(here / f"{file}.wall3d", (-6, 6), current=1.0, upstream=60, size=size,
                           direction=direction, method="montecarlo", n_photons=4_000_000,
                           precision=dict(n_theta=90, tol=3e-5, tol_shape=1e-3))
        reflected = light.reflected(copper, n_photons=1_000_000)
        print(f"---- {name}\n{reflected.report()}")
        for text, q in (("direct light only", light), ("with reflections", reflected)):
            p, e = q.deposits.between(*PIPE).total()
            print(f"  {PIPE[0]} to {PIPE[1]} m, {text:18} {p:5.1f} +- {e:.1f} W")
        lo, hi = (-0.7, 0.3) if direction == "+s" else (-0.3, 0.7)
        ax3 = plot_3d(light.scene, light.table, (lo, hi), reflected.deposits, up=light.wall.up,
                      rings=light.wall, title=f"{name}, 1 A, beam towards {direction}")
        ax3.figure.savefig(out / f"superkekb_ir_{name.lower()}.png", dpi=130, bbox_inches="tight")
        plot_outline(light.scene, light.table, (-6, 6), pipe, beam=direction,
                     title=f"{name}: inside of the beam pipe from above, and its light at 1 A")
        plot_profile({"direct light only": light.deposits, "with reflections": reflected.deposits},
                     np.linspace(-6, 6, 241), ax, log=True)
        for a in (pipe, ax):
            a.axvspan(*CROSSING, color="#e4e6ea", zorder=0, lw=0)
            a.set_xlabel("")
        pipe.set_ylim(-75, 75)
        pipe.text(0, 62, "beam pipes cross", ha="center", va="center", fontsize=9)
        ax.set_ylim(1e-2, 3e3)
    axes[3].set_xlabel("s [m]")
    fig.savefig(out / "superkekb_ir.png", dpi=130)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
    folder.mkdir(exist_ok=True)
    main(folder)
