"""Temperature of a gasket that stands into the light behind a bend.

An invented ring, chamber and flange (no real machine). Needs SAD (set
SHINKU_SAD) and scipy; pyamg makes it faster. Run it from anywhere:

    python3 examples/heat/gasket.py [current in A]
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kosen.builder import WallBuilder, inset, racetrack
from shinku.kosen.direct import direct_light
from shinku.kosen.heat import CONDUCTIVITY, HeatModel, wall_load
from shinku.kosen.sources import build_sources
from shinku.kosen.water import water_film
from shinku.sad.export import export_lattice

CURRENT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
STAND_OUT = 0.2e-3             # of the gasket, into the chamber [m]
THICKNESS = 2e-3               # of the gasket along the beam

# the lattice; the gasket is 1 m behind a bend in the middle of the ring
lattice = Path(__file__).parents[1] / "test_ring" / "test_ring.sad"
table = export_lattice(lattice.read_text(), use="RING")
bend = [i for i, n in enumerate(table.name) if n.startswith("B.") or n == "B"][20]
bend_end = table.s[bend] + table.param["L"][bend]
s0 = bend_end + 1.0

# the chamber around it
wall = WallBuilder(up="-y").pipe(bend_end - 3.0, bend_end + 1.2, racetrack(0.040, 0.020))
wall.modify(s0, s0 + THICKNESS, lambda q: inset(q, STAND_OUT))
scene = wall.build().to_scene(table)

# Direct light of the part of the bend that is seen from the gasket. The front of the gasket is only
# 0.2 mm high: the spacing of the rays along the wall, h_res, must be much smaller than
# STAND_OUT / (angle between light and wall), here about 0.2 mm / 0.03. The light has
# n_power directions out of the plane of the orbit: enough of them that their
# distance at the wall is not larger than the cells of the model.
sources, _ = build_sources(table)
arc = (sources.s > bend_end - 1.3) & (sources.s < bend_end - 0.6)
hits = direct_light(sources, table, scene, current=CURRENT, select=arc, h_res=2e-4, max_sub=8192,
                    n_power=200, n_number=2)
load = wall_load(hits, scene)

# The bend turns towards -x, so its light meets the wall at +x. Coordinates of the
# model: u along s from the front of the gasket, v = y, w depth into the wall from
# the top of the gasket.
load = load[(load.s > s0 - 0.03) & (load.s < s0 + 0.03) & (load.x > 0)]
points = np.stack([load.s - s0, load.y, load.x - (0.040 - STAND_OUT)], axis=1)
flat = np.abs(points[:, 1]) < 5e-3            # where the light is, and the wall nearly flat
points[flat, 2] = np.where(np.abs(points[flat, 0] - THICKNESS / 2) < THICKNESS / 2 + 1e-7,
                           np.clip(points[flat, 2], 0, STAND_OUT), STAND_OUT)

y0 = np.average(points[flat, 1], weights=load.power[flat])       # the orbit is not at y = 0

film = water_film(4.0, 0.006, 0.010)          # 4 L/min in a channel of 6 mm x 10 mm
model = HeatModel("box", cell=1.5e-3)
width, back = (-0.020, 0.020), 0.018
model.add("upstream flange", CONDUCTIVITY["chromium copper"], (-0.030, 0), width,
          (STAND_OUT, back))
model.add("downstream flange", CONDUCTIVITY["chromium copper"], (THICKNESS, 0.030), width,
          (STAND_OUT, back))
model.add("gasket", CONDUCTIVITY["copper"], (0, THICKNESS), width, (0, back))
model.contact("upstream flange", "gasket", 3e4).contact("downstream flange", "gasket", 3e4)
model.channel(film.h, (0.016, 0.022), width, (0.005, 0.015), name="water")
model.refine(0, 0.0, 2e-5).refine(0, THICKNESS, 1e-4).refine(1, (y0 - 3e-4, y0 + 3e-4), 3e-5)
model.refine(2, (0, STAND_OUT), 2e-5)
model.heat(points[flat], load.power[flat])

result = model.solve()
print(f"water: {film.velocity:.2f} m/s, Re = {film.reynolds:.0f}, h = {film.h:.0f} W/m^2/K")
print(f"beam current {CURRENT:g} A, temperatures above the water:")
print(result)
