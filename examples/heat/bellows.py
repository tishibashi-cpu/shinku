"""How a cooled bellows chamber behind the flange changes the reading of a thermometer.

An invented copper pipe with a slot, heated at the end of the slot, whose water channel
ends before the flange. The thermometer sits between the two. Three cases: nothing
behind the flange, a bellows chamber with cold water of its own, and one that gets the
water of the pipe. No SAD needed. Run:

    python3 examples/heat/bellows.py [page.html]
"""

import sys

from shinku.kosen.bellows import CooledChamber, Ring, water_in_series
from shinku.kosen.cooling import Piece, Section, WaterLine, pressure_drop
from shinku.kosen.heat import CONDUCTIVITY, HeatModel
from shinku.kosen.water import section_film

COPPER = CONDUCTIVITY["copper"]
FLOW, HEAT, LENGTH = 6.0, 3000.0, 0.30              # [L/min], [W/m/A], modelled length [m]
UPSTREAM = 2000.0                                   # heat that the water brings along [W/A]
SLOT = (80e-3, 6e-3)                                # half width and half height [m]
SENSOR = (60e-3, 11.9e-3, 40e-3)                    # on top, 40 mm from the flange face
CONTACT = 2e4                                       # gasket [W/m^2/K]

bellows = CooledChamber(flange=25e-3, flange_size=(130e-3, 55e-3), neck=6e-3,
                        body=(40e-3, 65e-3), body_size=(115e-3, 60e-3),
                        channel=(45e-3, 58e-3), ring=Ring(50e-3, 42e-3, 50e-3),
                        k_flange=COPPER, k_body=COPPER, k_gasket=COPPER)
pipe_water = Section.rectangle(8e-3, 14e-3)
film = section_film(FLOW, pipe_water.area, pipe_water.perimeter)
ring_film = section_film(FLOW, bellows.section.area, bellows.section.perimeter)
s = [(i + 0.5) / 1000 * LENGTH for i in range(1000)]          # the water runs towards the flange
water = WaterLine(FLOW, s, HEAT * LENGTH / 1000,
                  inlet=UPSTREAM * film.rise_per_watt)


def solve(behind, temperature=0.0):
    m = HeatModel("box", cell=(4e-3, 3e-3, 6e-3), mirror=1)   # x sideways, y up, z upstream
    m.add("pipe", COPPER, (0, 100e-3), (0, 12e-3), (0, LENGTH))
    m.add("pipe", COPPER, (0, 130e-3), (0, 55e-3), (0, 25e-3))
    m.remove((0, SLOT[0]), (0, SLOT[1]), (0, LENGTH))
    n = 8
    z = [60e-3 + (LENGTH - 60e-3) * i / n for i in range(n + 1)]
    for i, (a, b) in enumerate(zip(z, z[1:])):
        m.channel(film.h, (86e-3, 94e-3), (0, 7e-3), (a, b), name=f"pipe water {i}",
                  temperature=water.at(LENGTH - 0.5 * (a + b)))
    if behind:
        bellows.attach(m, "pipe", 0.0, -1, SLOT, CONTACT, ring_film.h, temperature=temperature)
    m.heat_area(HEAT * LENGTH, 0, SLOT[0], b=(0, 1.5e-3))
    return m.solve(check=False)


def show(what, r):
    print(f"{what:<34}{float(r.at([SENSOR])[0]):5.1f} K/A")


print(f"water of the pipe at its end: {water.outlet:.1f} K/A")
show("nothing behind the flange", solve(False))
r = solve(True)
show("bellows with water of its own", r)
if len(sys.argv) > 1:                   # a page with the temperature in 3D
    r.write_html(sys.argv[1], title="Beam pipe and bellows", unit="K/A",
                 marks={"thermometer": SENSOR})
print(f"  {bellows.heat(r):.0f} W/A cross the joint")
t, r = water_in_series(lambda v: solve(True, v), bellows, water.outlet, FLOW)
show("bellows in series with the pipe", r)
print(f"  its water at {t:.1f} K/A, {bellows.heat(r):.0f} W/A cross the joint")
drop = pressure_drop(FLOW, Piece(bellows.section, bellows.ring.length, 3.0))
print(f"  pressure drop of the ring: {drop / 1e3:.1f} kPa")
