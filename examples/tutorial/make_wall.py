"""Writes the chamber of the tutorial ring, the same piece of 4.5 m, 48 times: wall.wall3d, and
plain.wall3d without the masks.

A pipe 90 mm wide and 50 mm high; behind each bend a mask 10 mm deep on the outer side, whose shadow
protects a flange and a pump port."""

from pathlib import Path

from shinku.kosen.builder import WallBuilder, cut, racetrack

HALF = 4.5                                  # [m], a bend and a quadrupole: half a cell


def chamber(masks):
    w = WallBuilder("-y").pipe(0, 48 * HALF, racetrack(0.045, 0.025))
    for k in range(48):
        s = k * HALF
        if masks:       # the outer side is at +x; the mask rises over 0.3 m and ends over 0.05 m
            w.modify(s + 4.05, s + 4.10, lambda q: cut(q, x_max=0.035), ramp=(0.30, 0.05))
        w.joint(s + 4.20, f"F{k + 1}")      # a flange
    return w.build()


here = Path(__file__).parent
chamber(True).write(here / "wall.wall3d", "Invented chamber")
chamber(False).write(here / "plain.wall3d", "Invented chamber without masks")
