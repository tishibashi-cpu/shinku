"""Tutorial, part 1: a small ring in SAD (docs/tutorials/ring.md). A few seconds.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 part1_ring.py [folder of the figures]
"""

import sys
from pathlib import Path

import numpy as np

import shinku

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

ring = shinku.Lattice(here / "ring.sad", line="RING")
print(ring.report())
ring.plot("optics", s_range=(0, 27))[0].figure.savefig(out / "ring_optics.png", dpi=130)
ring.plot("plan").figure.savefig(out / "ring_plan.png", dpi=130)

t, o = ring.table, ring.optics
print("\nthe first cell: name, type, s at its entrance [m]")
print(", ".join(f"{n} {k} {s:.1f}" for n, k, s in zip(t.name[:14], t.type, t.s)))
for k, name in enumerate("xy"):
    print(f"beta_{name} from {o.beta[:, k].min():.1f} to {o.beta[:, k].max():.1f} m")
print(f"dispersion from {o.dispersion[:, 0].min():.2f} to {o.dispersion[:, 0].max():.2f} m")
print(f"energy along the ring: {100 * t.orbit[:, 5].min():.4f} to {100 * t.orbit[:, 5].max():.4f} %"
      f", orbit up to {1e3 * np.abs(t.orbit[:, 0]).max():.2f} mm")
size = ring.sizes()[:, 0]
print(f"rms width of the beam: {1e3 * size.min():.2f} to {1e3 * size.max():.2f} mm")
