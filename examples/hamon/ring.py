"""Impedance of the walls of a small ring of different sections (docs/hamon.md). A second, no SAD.

    python3 examples/hamon/ring.py [folder of the table]

Invented: the ring and its sections, in ring.csv. Two metres are left out of the table on purpose.
"""

import sys
from pathlib import Path

from shinku.hamon.sections import Ring, read_sections

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tables")
out.mkdir(exist_ok=True)

ring = Ring(read_sections(Path(__file__).with_name("ring.csv")), circumference=120)
print(ring.report(1e9))
print("steps at", ", ".join(f"{s:g}" for s in ring.coverage().steps), "m")
ring.write(out / "ring_impedance.csv", [1e8, 1e9, 1e10])
