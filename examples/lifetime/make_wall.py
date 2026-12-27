"""Writes wall.wall3d for ring.toml: an elliptic pipe with two collimators, all invented."""

from pathlib import Path

from shinku.kosen.builder import WallBuilder, cut, ellipse

w = WallBuilder("-y").pipe(0, 384.0, ellipse(0.045, 0.025))
w.modify(100.00, 100.02, lambda q: cut(q, y_min=-0.004, y_max=0.004), ramp=(0.2, 0.2), name="V1")
w.modify(200.00, 200.02, lambda q: cut(q, x_min=-0.015, x_max=0.015), ramp=(0.2, 0.2), name="H1")
w.build().write(Path(__file__).with_name("wall.wall3d"), "Invented chamber")
