"""SuperKEKB: one arc cell of the positron ring, light and pressure (docs/results/superkekb.md).
A minute and a half with four threads.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 arc.py [folder of the figures]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import shinku
from shinku.kosen.plots import mark_bends, style

here = Path(__file__).parent


def main(out):
    case = shinku.load(here / "arc.toml")
    lo, hi = case["wall"]["range"]
    r = case.run()
    print(r.report())

    photons = r.light.photons[(r.light.s > lo) & (r.light.s < hi)].sum()
    print(f"\nphotons {photons / (hi - lo):.3g} /s/m")

    edges = np.linspace(lo, hi, 153)
    n = np.histogram(r.light.s, edges, weights=r.light.photons)[0] / np.diff(edges)
    b = r.cases[0].orbit
    p = b.pressure["CO"]
    print(f"pressure: mean {b.average()['CO']:.3g} Pa, highest {p.max():.3g} Pa")
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
    ax[0].stairs(n / 1e19, edges, color="#f47230")
    ax[1].plot(b.s, p * 1e7, color="#f47230")
    for a in ax:
        mark_bends(a, r.table, (lo, hi), min_angle=0.01)
    style(ax[0], y="photons\n[10$^{19}$ /(s m)]", title="LER arc cell at 3.6 A (grey: bends)")
    style(ax[1], "s [m]", "pressure at the beam\n[10$^{-7}$ Pa]")
    for a in ax:
        a.set_ylim(0, None)
    fig.savefig(out / "superkekb_arc.png", dpi=130)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
    folder.mkdir(exist_ok=True)
    main(folder)
