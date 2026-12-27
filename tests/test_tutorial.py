"""The ring, the wall and the input of the tutorials (docs/tutorials, examples/tutorial)."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import shinku
from shinku.constants import MC2, R_E
from shinku.kosen.wall3d import Wall3D

ROOT = Path(__file__).parents[1]
EX = ROOT / "examples" / "tutorial"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def test_walls_are_those_of_the_script(tmp_path):
    shutil.copy(EX / "make_wall.py", tmp_path)
    subprocess.run([sys.executable, tmp_path / "make_wall.py"], check=True)
    angle = np.linspace(0, 2 * np.pi, 721)
    for name in ("wall.wall3d", "plain.wall3d"):
        # the points on a rounded outline depend on the rounding of the computer; the shape does not
        new, old = Wall3D.read(tmp_path / name), Wall3D.read(EX / name)
        assert [q.s for q in new.sections] == pytest.approx([q.s for q in old.sections])
        assert [q.shape for q in new.sections] == [q.shape for q in old.sections]
        assert list(new.shapes) == list(old.shapes)
        for k in new.shapes:
            np.testing.assert_allclose(new.shapes[k].radius(angle), old.shapes[k].radius(angle),
                                       atol=5e-5)
        assert len(old.joints) == 48
        assert old.joints == new.joints


def test_input_of_the_pressure():
    case = shinku.load(EX / "pressure.toml")
    lo, hi = case["wall"]["range"]
    assert hi - lo == pytest.approx(9.0)            # one cell


def test_pages_show_the_files():
    page = (ROOT / "docs/tutorials/ring.md").read_text()
    for line in (EX / "ring.sad").read_text().splitlines()[1:]:
        assert line in page
    for page in (ROOT / "docs").glob("t*/*.md"):
        for image in re.findall(r"!\[[^]]*\]\((img/[^)]*)\)", page.read_text()):
            assert (page.parent / image).exists(), image


@sad
def test_ring():
    ring = shinku.Lattice(EX / "ring.sad", "RING")
    assert ring.circumference == pytest.approx(216)
    assert ring.tunes[:2] == pytest.approx((6.22, 4.31), abs=1e-4)
    rho = 2.5 / 0.1308996939
    u0 = 4 * np.pi / 3 * R_E * MC2 * (3e9 / MC2)**4 / rho
    assert ring.optics.ring["energy_loss"] == pytest.approx(u0, rel=2e-3)
