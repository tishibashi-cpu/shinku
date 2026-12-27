"""From the heat and the flow meter to the reading of a thermometer on a beam pipe.

An invented copper pipe with a water channel along its side (three grooves, two
fins), heated by synchrotron light of given power per length. No SAD needed. With a
real wall, take the heat from ``wall_load(direct_light(...), scene)`` (see
gasket.py). Run:

    python3 examples/heat/beam_pipe.py
"""

import numpy as np

from shinku.kosen.cooling import Piece, Section, WaterLine, flow_for_temperature, split_flow
from shinku.kosen.heat import CONDUCTIVITY, HeatModel
from shinku.kosen.water import section_film

HEAT, LENGTH = 6000.0, 0.60               # heat per length [W/m/A], heated length [m]
SENSOR = 0.55                             # position along the water [m]
MEASURED = 19.0                           # "measured" rise at the thermometer [K/A]
METER = 15.0                              # flow meter of the two sides together [L/min]
COPPER = CONDUCTIVITY["copper"]

# water channel: 9 mm deep, 18 mm high, with two fins 6 mm x 3 mm on the heated side
DEPTH, HIGH, FIN, THICK = 9e-3, 18e-3, 6e-3, 3e-3
channel = Section(DEPTH * HIGH - 2 * FIN * THICK, 2 * (DEPTH + HIGH) + 4 * FIN)

# 1. how the metered flow divides: the outer side has a longer hose with more bends
hose = Section.round(10e-3)
flows, drop = split_flow(METER, [[Piece(channel, LENGTH, 3.0), Piece(hose, 4.0, 8.0)],
                                 [Piece(channel, LENGTH, 3.0), Piece(hose, 2.0, 4.0)]])
print(f"flow outer / inner side: {flows[0]:.1f} / {flows[1]:.1f} L/min, {drop / 1e3:.0f} kPa")

# 2. where the light enters
s = np.linspace(0, LENGTH, 6001)
power = np.full(len(s), HEAT * LENGTH / len(s))


def reading(flow, cell=1e-3, h_air=0.0):
    """Rise above the inlet water at the thermometer, for a slice of the pipe."""
    film = section_film(flow, channel.area, channel.perimeter)
    water = WaterLine(flow, s, power).at(SENSOR)
    dz = 5e-3
    m = HeatModel("box", cell=cell)       # x outwards from the lit wall, y up, z along
    m.add("pipe", COPPER, (0, 20e-3), (-13e-3, 13e-3), (0, dz))
    m.add("pipe", COPPER, (-20e-3, 0), (7e-3, 13e-3), (0, dz))        # top of the antechamber
    m.channel(film.h, (6e-3, 6e-3 + DEPTH), (-HIGH / 2, HIGH / 2), (0, dz), temperature=water,
              fins=[("pipe", COPPER, (6e-3, 6e-3 + FIN), (y - THICK / 2, y + THICK / 2), (0, dz))
                    for y in (-3.5e-3, 3.5e-3)])
    if h_air:
        m.cool(h_air, 1, 13e-3, name="air")
    m.refine(1, 0, 2e-4)
    m.heat_area(HEAT * dz, 0, 0.0, b=(-1e-3, 1e-3))
    r = m.solve(check=False)
    return float(r.at([(-10e-3, 12.9e-3, dz / 2)])[0]), water, film


top, water, film = reading(flows[0])
print(f"calculated {top:.1f} K/A (measured {MEASURED} K/A), of which the water {water:.1f} K/A")
# 3. by hand: warming of the water + film over the wetted perimeter
print(f"by hand    {water + HEAT / film.h / channel.perimeter:.1f} K/A "
      "(whole perimeter at one temperature, no conduction)")
print(f"cells of half the size: {reading(flows[0], 5e-4)[0]:.1f} K/A; "
      f"air at 10 W/m^2/K: {reading(flows[0], h_air=10.0)[0]:.1f} K/A")
# 4. the flow that the measured value corresponds to, with all other errors in it
q = flow_for_temperature(lambda v: reading(v)[0], MEASURED, 3, 40)
print(f"flow that gives the measured value: {q:.1f} L/min")
