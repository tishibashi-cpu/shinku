"""The files of examples/superkekb: they are read as they are and fit together."""

import os
from pathlib import Path

import numpy as np
import pytest

import shinku
from shinku import run as R
from shinku.inputfile import read_input
from shinku.kosen.wall3d import Wall3D

EX = Path(__file__).resolve().parents[1] / "examples" / "superkekb"
RINGS = [("sler_1802_60_1", "ASC", 4.0), ("sher_5781_60_1", "ASCE", 7.007)]


@pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")
@pytest.mark.parametrize("file, line, energy", RINGS)
def test_lattice_and_wall_fit(file, line, energy):
    ring = shinku.Lattice(EX / f"{file}.sad", line, bend_ramps=True)
    t = ring.table
    assert t.energy / 1e9 == pytest.approx(energy, rel=1e-3)
    assert np.sum(t.param["FRINGE"] == 1) > np.sum(
        shinku.Lattice(EX / f"{file}.sad", line).table.param["FRINGE"] == 1)
    wall = Wall3D.read(EX / f"{file}.wall3d")
    s = [q.s for q in wall.sections if not q.sub]
    assert s[0] == 0 and s[-1] == pytest.approx(t.s[-1], abs=0.001)
    # the closed orbit lies inside every cross section of the main chamber
    for q in [q for q in wall.sections if not q.sub][::50]:
        x, y = (np.interp(q.s, t.s, t.orbit[:, k]) for k in (0, 2))
        shape = wall.shapes[q.shape]
        dx, dy = x - shape.r0[0], y - shape.r0[1]
        assert np.hypot(dx, dy) < shape.radius(np.array([np.arctan2(dy, dx)]))[0]


def test_input_of_the_arc():
    assert "complete" in R.check(read_input(EX / "arc.toml"), EX)
