"""Impedance and power from a file of walls and a table of materials (docs/hamon.md). Seconds, no SAD.

    python3 examples/hamon/walls.py [folder of the table]

Invented: the ring of 60 m, its cross sections (walls.wall3d), materials (materials.csv) and beam.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.hamon.heating import wall_heating
from shinku.hamon.loss import GaussianBunch
from shinku.hamon.sections import Ring
from shinku.hamon.shape import wall_current
from shinku.hamon.walls import read_materials, wall_sections
from shinku.kosen.wall3d import Wall3D

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "tables")
out.mkdir(exist_ok=True)

wall = Wall3D.read(here / "walls.wall3d")
for name, shape in wall.shapes.items():
    current = wall_current(shape.outline())
    heat = current.heat
    x, y = 1e3 * np.abs(current.points[heat.argmax()])
    where = "everywhere"
    if heat.max() > 1.001 * heat.min():
        where = f"at most, at |x| = {x:.0f}, |y| = {y:.0f} mm"
    print(f"{name:6} same power as a round pipe of {1e3 * current.radius:.2f} mm; at 1 W/m "
          f"{heat.max():.2f} W/m^2 {where}")

magnets = [(6, "Q1"), (15, "B1"), (24, "Q2"), (36, "Q3"), (45, "B2"), (54, "Q4")]
sections = wall_sections(wall, read_materials(here / "materials.csv"), places=magnets)
ring = Ring(sections, circumference=60)
heat = wall_heating(ring, GaussianBunch(6e-3), 0.5, 80)
print()
print(heat.report())
print("\nmaterial       length [m]  power [W]")
for name, (length, power) in heat.groups("material").items():
    print(f"{name:14} {length:10.4g} {power:10.4g}")
heat.write(out / "walls_heating.csv")
