"""Power that the bunches lose to the resistance of the walls of both rings of SuperKEKB, as far as the
files of the walls allow (docs/results/superkekb.md). Needs SAD for the lattices. About a minute.

    python3 examples/superkekb/impedance.py [folder of the tables]

Beam: luminosity record of 30 June 2026, https://www-linac.kek.jp/skekb/status/web/status_plan.md.html
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from shinku import Lattice
from shinku.hamon.heating import wall_heating
from shinku.hamon.loss import GaussianBunch
from shinku.hamon.sections import Ring
from shinku.hamon.walls import Material, wall_sections
from shinku.kosen.wall3d import Wall3D

HERE = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "tables")
out.mkdir(exist_ok=True)

COPPER, ALUMINIUM = ("copper", 5.8e7), ("aluminium alloy", 3.1e7)      # S/m; the alloy is assumed
THICKNESS = 4e-3                                                # assumed; matters only below 1 MHz
BUNCHES = 1990


def arcs(table, name):
    """(start, end) of the arcs: main bends with gaps of less than 100 m."""
    at = [i for i, n in enumerate(table.name) if n.split(".")[0] == name]
    start = table.s[at]
    gap = np.flatnonzero(np.diff(start) > 100)
    return list(zip(start[np.r_[0, gap + 1]], (start + table.param["L"][at])[np.r_[gap, len(at) - 1]]))


def unknown(wall):
    """(start, end) of the cavities and of the chambers around the collision point, from drawings in the
    file of the walls: not a pipe, or a material that is not known here."""
    main = max((sections for _, sections in wall.tubes()), key=len)
    return [(a.s, b.s) for a, b in zip(main, main[1:]) if "(STEP)" in a.name]


def without(pieces, holes):
    """The materials without the holes."""
    out = []
    for m in pieces:
        start = m.start
        for a, b in holes:
            if start < b and a < m.end:
                if a > start:
                    out.append(replace(m, start=start, end=a))
                start = b
        if start < m.end:
            out.append(replace(m, start=start))
    return out


def materials(table, ring):
    """HER: copper. LER: aluminium alloy in the arcs, copper in the straight sections; coating of TiN."""
    end = table.s[-1]
    if ring == "HER":
        return [Material(0, end, *COPPER, THICKNESS, source="copper everywhere")]
    note, source = "coating of TiN left out", "arcs aluminium alloy, straight sections copper"
    pieces, last = [], 0.0
    for a, b in arcs(table, "B2P"):
        pieces += [(last, a, COPPER), (a, b, ALUMINIUM)]
        last = b
    return [Material(a, b, *what, THICKNESS, source=source, note=note)
            for a, b, what in [*pieces, (last, end, COPPER)]]


for ring, file, line, current, length in (("LER", "sler_1802_60_1", "ASC", 1.599, 5.3e-3),
                                          ("HER", "sher_5781_60_1", "ASCE", 1.198, 5.7e-3)):
    table = Lattice(HERE / f"{file}.sad", line).table
    size = table.param["L"]
    magnets = [(s + x / 2, n) for s, x, n, t in zip(table.s, size, table.name, table.type)
               if x > 0 and t in ("BEND", "QUAD", "MULT", "CAVI")]
    wall = Wall3D.read(HERE / f"{file}.wall3d")
    sections = wall_sections(wall, without(materials(table, ring), unknown(wall)), places=magnets,
                             circumference=table.s[-1])
    heat = wall_heating(Ring(sections, table.s[-1]), GaussianBunch(length), current, BUNCHES)
    heat.write(out / f"{ring.lower()}_wall_heating.csv")
    print(f"{ring}: {heat.report(largest=8)}\n\n  length [m]  power [W]")
    for field in ("material", "shape"):
        for name, (metres, power) in list(heat.groups(field).items())[:6]:
            print(f"  {metres:10.1f} {power:10.1f}  {name}")
    print()
