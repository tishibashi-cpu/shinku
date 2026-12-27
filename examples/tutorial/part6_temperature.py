"""Tutorial, part 6: temperature of the chamber (docs/tutorials/temperature.md). Half a minute.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 part6_temperature.py [folder of the figures]
"""

import sys
from pathlib import Path

import numpy as np

import shinku
from shinku.kosen.heat import CONDUCTIVITY, HeatModel
from shinku.kosen.plots import plot_temperature
from shinku.kosen.water import water_film

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

# the light on 0.4 m of the wall in a bend, with the size of the beam
ring = shinku.Lattice(here / "ring.sad", "RING")
load = ring.light(here / "wall.wall3d", (21, 21.4), current=0.5, upstream=1.8,
                  size={"emit_y": 1.2e-9}, n_power=200, n_number=8, h_res=0.01).deposits
LINE = load.power.sum() / 0.4                       # [W/m]
print(f"{LINE:.0f} W/m, rms height {1e3 * np.sqrt(np.average(load.y**2, weights=load.power)):.3f} mm")

# a slice of the wall: x outwards from the lit face, y up, z along the beam. Behind 5 mm of metal
# a water channel 8 mm deep and 12 mm high
FLOW, WALL, DEPTH, HIGH, DZ = 5.0, 5e-3, 8e-3, 12e-3, 5e-3
WATER = 7813 / 2 * water_film(FLOW, DEPTH, HIGH).rise_per_watt    # half of the cell before it


def slice_of_wall(flow=FLOW, metal="copper", cell=1e-3, fine=5e-5):
    film = water_film(flow, DEPTH, HIGH)
    m = HeatModel("box", cell=cell)
    m.add("wall", CONDUCTIVITY[metal], (0, WALL + DEPTH + 3e-3), (-0.012, 0.012), (0, DZ))
    m.channel(film.h, (WALL, WALL + DEPTH), (-HIGH / 2, HIGH / 2), (0, DZ))
    m.refine(0, 0.0, fine)
    m.refine(1, 0.0, fine)
    # all the light goes on the slice, spread evenly along it, with the power of its length
    z = np.random.default_rng(1).random(len(load.y)) * DZ
    points = np.column_stack([np.zeros(len(load.y)), load.y, z])
    inside = np.abs(load.y) < 0.012
    m.heat(points[inside], load.power[inside] / load.power.sum() * LINE * DZ)
    return m.solve(check=False), film


r, film = slice_of_wall()
print(f"water {film.velocity:.2f} m/s, Re {film.reynolds:.0f}, h {film.h:.0f} W/m^2/K")
top = r.peak().T
print(f"highest rise above the water {top:.1f} K, balance {r.balance:.1e}")

# by hand
k, round_channel = CONDUCTIVITY["copper"], 2 * (DEPTH + HIGH)
by_film = LINE / film.h / round_channel
print(f"by hand: film {by_film:.1f} K over the whole channel, {LINE / film.h / HIGH:.1f} K if only "
      f"its near side takes heat")
print(f"by hand: copper from 0.2 to 5 mm around the line "
      f"{LINE / (np.pi * k) * np.log(5 / 0.2):.1f} K")
print(f"rise of the water after 1/2 cell {WATER:.1f} K")

print("\ncells at the line of light")
for fine in (4e-4, 2e-4, 1e-4, 5e-5):
    print(f"{1e3 * fine:5.2f} mm: {slice_of_wall(fine=fine)[0].peak().T:.2f} K")
print("\nwhat is varied")
for name, more in (("flow 2.5 L/min", {"flow": 2.5}), ("flow 10 L/min", {"flow": 10.0}),
                   ("aluminium 6063", {"metal": "aluminum 6063"}),
                   ("stainless steel", {"metal": "stainless steel"})):
    print(f"{name:16} {slice_of_wall(**more)[0].peak().T:7.1f} K")
plot_temperature(r, 2, DZ / 2, names=("x", "y", "z")).figure.savefig(out / "temperature.png", dpi=130)
