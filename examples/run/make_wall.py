"""Writes ring.wall3d, the invented chamber of ring.toml: a pipe with a mask, and an
antechamber beside it that holds a getter strip."""

from pathlib import Path

from shinku.kosen.builder import WallBuilder, cut, racetrack, rectangle

w = WallBuilder("-y").pipe(0, 24.0, racetrack(0.045, 0.025))
w.modify(18.40, 18.45, lambda q: cut(q, x_min=-0.035, x_max=0.035), ramp=(0.3, 0.05))
tip = rectangle(0.008, 0.004, center=(-0.048, 0))
slot = rectangle(0.025, 0.007, center=(-0.060, 0))
w.side_chamber("ante", [(12.6, tip), (13.0, slot), (15.0, slot), (15.4, tip)])
w.build().write(Path(__file__).with_name("ring.wall3d"), "Invented chamber")
