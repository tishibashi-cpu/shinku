"""Smoke test: run SAD on the toy ring and check U0 against the analytic value."""

import math
from pathlib import Path

import pytest

from shinku.sad import SadError, find_sad, run_sad, select_line

ROOT = Path(__file__).resolve().parents[1]

try:
    find_sad()
    HAVE_SAD = True
except SadError:
    HAVE_SAD = False

needs_sad = pytest.mark.skipif(not HAVE_SAD, reason="SAD not found (set SHINKU_SAD)")


@needs_sad
def test_toy_ring_u0():
    lattice = (ROOT / "examples/toy_ring/toy_ring.sad").read_text()
    script = lattice + """
FFS USE=RING;
CELL; CALC;
emi=Emittance[];
Print["RES U0 ",EnergyLossU0/.emi];
end;
STOP;
"""
    res = run_sad(script, timeout=120)
    u0 = res.float("U0")
    # Hard-edge bends: U0 = C_gamma E^4 / (2 pi) * sum(theta^2 / L)
    c_gamma = 8.846e-5  # m / GeV^3 (electrons)
    e_gev = math.hypot(4.0, 0.000511)
    theta, length, nbend = 0.0785398163, 2.0, 80
    u0_analytic = c_gamma * e_gev**4 / (2 * math.pi) * nbend * theta**2 / length * 1e9
    assert u0 == pytest.approx(u0_analytic, rel=1e-3)


def test_find_sad_relative_path(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "gs"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    assert find_sad("bin/gs") == exe


def test_select_line():
    ring = "DRIFT L1 = (L = 1);\nLINE RING = (L1);\n"
    assert select_line(ring, "RING") == ring + "\nFFS USE=RING;\n"
    assert select_line(ring) == ring + "\n"
    session = 'FFS USE = OTHER;\nLibrary@Require["Site/Tools"];\nFFS["VARY K0 B"];\nend;\n(* notes *)\n'
    assert select_line(ring + session, "RING") == select_line(ring, "RING")
    still_open = ring + "FFS USE=RING;\nQF K1 0.1;\n"
    assert select_line(still_open, "RING").startswith(still_open)
    assert select_line(ring + session) == ring + session + "\n"
