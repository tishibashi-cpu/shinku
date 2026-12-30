"""SuperKEKB: the direct light on the walls of both 3 km rings (docs/results/superkekb.md).
Four minutes and 5 GB of memory with four threads.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 ring.py [folder of the figures]
"""

import sys
import time
from pathlib import Path

import numpy as np

import shinku
from shinku.kosen.plots import new_axes, plot_profile

here = Path(__file__).parent
# the HER first: the first curve is blue, the second orange; at SuperKEKB the HER is blue, the LER reddish
RINGS = {"HER (electrons)": ("sher_5781_60_1", "ASCE", "-s"),
         "LER (positrons)": ("sler_1802_60_1", "ASC", "+s")}
SIZE = {"emit_y": 4e-11}                    # [m], about 1 % of the horizontal emittance


def main(out):
    found = {}
    for name, (file, line, direction) in RINGS.items():
        t = time.time()
        ring = shinku.Lattice(here / f"{file}.sad", line, bend_ramps=True)
        print(f"---- {name}\n{ring.report()}")
        # macro-photons go where the power is; the usual rays would treat every magnet alike
        light = ring.light(here / f"{file}.wall3d", (0, ring.circumference), upstream=0, size=SIZE,
                           direction=direction, method="montecarlo", n_photons=2_000_000,
                           precision=dict(n_theta=60, tol=1e-4, tol_shape=1e-3))
        print("\n" + light.report())
        print(f"{sum(len(p[1]) for p in light.scene.parts) / 1e6:.1f} million triangles, "
              f"{time.time() - t:.0f} s\n")
        found[name] = light.deposits
    ax = plot_profile(found, np.arange(0, ring.circumference, 10.0), new_axes(size=(9, 3.8)),
                      log=True, title="mean over 10 m, 1 A")
    ax.set_ylim(10, 3e4)
    ax.figure.savefig(out / "superkekb_ring.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
    folder.mkdir(exist_ok=True)
    main(folder)
