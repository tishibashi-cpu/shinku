"""Power that the bunches lose to the walls of a small ring (docs/hamon.md). Seconds, no SAD.

    python3 examples/hamon/heating.py [folder of the table]

Invented: the ring (ring.csv), the current, the bunches and their length.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.hamon.heating import wall_heating
from shinku.hamon.loss import GaussianBunch
from shinku.hamon.sections import Ring, read_sections

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tables")
out.mkdir(exist_ok=True)

ring = Ring(read_sections(Path(__file__).with_name("ring.csv")), circumference=120)
fill = np.r_[np.ones(160), np.zeros(40)]            # 200 buckets, 0.6 m apart, with a gap
heat = wall_heating(ring, GaussianBunch(6e-3), 0.5, fill)
print(heat.report())
heat.write(out / "ring_heating.csv")

print("\nlength [mm]  filled buckets  power [W]")
for length, filled in ((6e-3, 160), (3e-3, 160), (12e-3, 160), (6e-3, 80)):
    fill = np.r_[np.ones(filled), np.zeros(200 - filled)]
    power = wall_heating(ring, GaussianBunch(length), 0.5, fill).total
    print(f"{1e3 * length:11g} {filled:15} {power:10.1f}")
