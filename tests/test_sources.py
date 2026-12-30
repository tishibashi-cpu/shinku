"""Tests of the SR sources (shinku.kosen.sources) and the SAD export.

The analytic tests need no SAD. With SHINKU_SAD set, the sources of the
invented test ring are compared with SAD: U0 from Emittance[], the energy
lost per element on SAD's radiating closed orbit, and SAD's Monte Carlo
PhotonList (photon count per element family and photon directions in the
bends). The test ring with a solenoid region checks the solenoid fields.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from shinku.kosen.sources import (
    C_LIGHT,
    build_sources,
    global_coordinates,
    global_sources,
    solenoid_field,
)
from shinku.sad.export import ELEMENT_KEYS, ElementTable

ROOT = Path(__file__).resolve().parents[1]
HAVE_SAD = bool(os.environ.get("SHINKU_SAD"))
needs_sad = pytest.mark.skipif(not HAVE_SAD, reason="SHINKU_SAD not set")

E0 = 4e9
MASS = 510998.95


def _table(elements):
    """ElementTable from (type, {param: value}) with zero closed orbit."""
    n = len(elements) + 1
    param = {k: np.zeros(n) for k in ELEMENT_KEYS}
    s = np.zeros(n)
    types = []
    for i, (typ, p) in enumerate(elements):
        types.append(typ)
        for k, v in p.items():
            param[k][i] = v
        s[i + 1] = s[i] + p.get("L", 0.0)
    types.append("END")
    return ElementTable(momentum=E0, mass=MASS, name=[f"E{i}" for i in range(n)],
                        type=types, s=s, param=param, orbit=np.zeros((n, 6)),
                        geometry=np.zeros((n, 6)))


def _u0_hard(theta, length, gamma):
    r_e = 2.8179403205e-15     # CODATA 2022
    return (2 / 3) * r_e * MASS * gamma**4 * (theta / length) ** 2 * length


def test_sector_bend_u0():
    t = _table([("DRIFT", {"L": 1.0}), ("BEND", {"L": 2.0, "ANGLE": 0.05}),
                ("DRIFT", {"L": 1.0})])
    src, res = build_sources(t)
    assert src.energy_loss() == pytest.approx(_u0_hard(0.05, 2.0, t.gamma), rel=1e-8)
    assert np.abs(res).max() < 1e-12
    # photons per particle: 5 alpha gamma theta / (2 sqrt 3)
    n = np.sum(src.flux * src.ds)
    assert n == pytest.approx(5 / (2 * math.sqrt(3)) / 137.035999 * t.gamma * 0.05, rel=1e-6)


def test_fringe_ramps_lower_u0_by_g2f_over_6():
    f1, fb2 = 0.1, 0.2   # entrance ramp F1 = 0.1, exit ramp F1 + FB2 = 0.3
    t = _table([("DRIFT", {"L": 1.0}),
                ("BEND", {"L": 2.0, "ANGLE": 0.05, "F1": f1, "FB2": fb2, "FRINGE": 1}),
                ("DRIFT", {"L": 1.0})])
    src, _ = build_sources(t)
    g = 0.05 / 2.0
    expected = _u0_hard(0.05, 2.0, t.gamma) * (1 - (f1 + f1 + fb2) / (6 * 2.0))
    assert src.energy_loss() == pytest.approx(expected, rel=1e-5)
    # half of each ramp lies outside the magnet
    assert src.s.min() == pytest.approx(1.0 - f1 / 2, abs=5e-3)
    assert src.s.max() == pytest.approx(3.0 + (f1 + fb2) / 2, abs=5e-3)
    # the photon direction leads the hard-edge orbit inside the ramp by up
    # to g F / 8 (curvature vector points to -x for a positive bend)
    inside = (src.s > 1.0) & (src.s < 1.0 + f1 / 2)
    assert src.xp[inside].min() == pytest.approx(-g * f1 / 8, rel=0.05)


def test_global_coordinates_of_an_arc():
    t = _table([("BEND", {"L": 1.0, "ANGLE": 0.1})])
    src, _ = build_sources(t, ds_max=0.01)
    pos, dirn = global_coordinates(src, t)
    # SAD frame at chi = 0: s along +X, local x along -Y; the bend displaces
    # the orbit to -x, i.e. +Y. Points lie on a circle of radius 1/h.
    rho = 1.0 / 0.1
    centre = np.array([0.0, rho, 0.0])
    assert np.allclose(np.linalg.norm(pos - centre, axis=1), rho, atol=1e-9)
    assert np.allclose((dirn * (pos - centre)).sum(axis=1), 0.0, atol=1e-9)


def test_solenoid_helix():
    """A tilted orbit in a uniform solenoid: g = bz sin(theta)."""
    bfield, a = 1.5, 1e-3
    t = _table([("SOL", {"BZ": bfield, "BOUND": 1}), ("DRIFT", {"L": 1.0}),
                ("SOL", {"BOUND": 1})])
    t.orbit[1, 1] = a   # on the axis, canonical = kinematic momentum
    bz = solenoid_field(t)
    assert bz[1] == pytest.approx(bfield * C_LIGHT / E0)
    src, _ = build_sources(t)
    g = bz[1] * a
    u0 = (2 / 3) * 2.8179403262e-15 * MASS * t.gamma**4 * g**2 / math.sqrt(1 - a * a)
    assert src.energy_loss() == pytest.approx(u0, rel=1e-6)


def test_solenoid_ramp_radial_field():
    """Straight orbit at radius r through a solenoid step ramped over F1."""
    b1, b2, f1, r = 1.0, 2.0, 0.1, 2e-3
    t = _table([("SOL", {"BZ": b1, "BOUND": 1}), ("DRIFT", {"L": 0.5}),
                ("SOL", {"BZ": b2, "F1": f1}), ("DRIFT", {"L": 0.5}),
                ("SOL", {"BOUND": 1})])
    bz = solenoid_field(t)
    t.orbit[:, 0] = r
    # canonical py for zero kinematic slope; a SOL row is the entrance of
    # the SOL element, so it takes the field in front of it
    t.orbit[:, 3] = 0.5 * np.r_[0.0, bz[:-1]] * r
    t.orbit[1:, 3] = [0.5 * (bz[i - 1] if t.type[i] == "SOL" else bz[i]) * r
                      for i in range(1, len(t))]
    src, res = build_sources(t)
    dbz = bz[2] - bz[1]
    g_r = 0.5 * r * dbz / f1
    u0 = (2 / 3) * 2.8179403262e-15 * MASS * t.gamma**4 * g_r**2 * f1
    assert src.energy_loss() == pytest.approx(u0, rel=1e-9)
    lit = src.g > 0   # slices in the uniform field are kept, with g = 0
    assert np.all((src.s[lit] > 0.5 - f1 / 2) & (src.s[lit] < 0.5 + f1 / 2))
    # integrated kick of the radial field = jump of the kinematic momentum
    # at a hard edge (canonical momentum continuous, as in SAD)
    assert np.sum(src.gy * src.ds) == pytest.approx(-0.5 * dbz * r, rel=1e-9)
    assert np.sum(src.gx * src.ds) == pytest.approx(0.0, abs=1e-15)
    # the orbit itself is integrated with hard edges, as in SAD
    assert np.abs(res).max() < 1e-15


# ---------------------------------------------------------------------------
# Comparisons with SAD

@pytest.fixture(scope="module")
def ring():
    from shinku.sad.export import export_lattice
    lattice = (ROOT / "examples/test_ring/test_ring.sad").read_text()
    table = export_lattice(lattice, use="RING")
    src, res = build_sources(table)
    return lattice, table, src, res


@needs_sad
def test_u0_and_orbit_against_sad(ring):
    from shinku.sad import run_sad
    lattice, table, src, res = ring
    r = run_sad(lattice + "\nFFS USE=RING;\nCELL; RAD; RADCOD; CALC6D; CALC; EMITDIVB=100;"
                "\nemi=Emittance[]; Print[\"RES U0 \",EnergyLossU0/.emi];\nend;\nSTOP;\n")
    assert src.energy_loss() == pytest.approx(r.float("U0"), rel=2e-6)
    assert np.abs(res).max() < 1e-6


@needs_sad
def test_energy_loss_per_element(ring):
    _, table, src, _ = ring
    ours = src.per_element(src.power)
    delta = table.orbit[:, 5]
    for i in range(len(table) - 1):
        sad_loss = (delta[i] - delta[i + 1]) * table.energy
        if table.type[i] == "CAVI":
            continue
        assert ours.get(i, 0.0) == pytest.approx(sad_loss, rel=1e-3, abs=2e-3), table.name[i]


@needs_sad
def test_photon_list(ring):
    from shinku.sad.photons import photon_list
    lattice, table, src, _ = ring
    pl = photon_list(lattice, use="RING", particles=200)
    expected = src.per_element(src.flux)
    for family in ("B", "QF", "QD", "BV", "BVN"):
        idx = [i for i in expected if table.name[i] == family]
        n_sad = np.isin(pl["element"], idx).sum()
        n_ours = 200 * sum(expected[i] for i in idx)
        assert abs(n_sad - n_ours) < 4 * math.sqrt(n_ours), family

    # directions in the bends: nearest source point of each photon
    pos, dirn = global_coordinates(src, table)
    p = np.c_[pl["gx"], pl["gy"], pl["gz"]]
    n = np.c_[pl["nx"], pl["ny"], pl["nz"]]
    for i in sorted(set(src.element)):
        if table.name[i] != "B" or table.s[i] > 30:
            continue
        m = np.where(src.element == i)[0]
        mp = np.where(pl["element"] == i)[0]
        near = m[np.argmin(np.linalg.norm(p[mp, None] - pos[None, m], axis=2), axis=1)]
        diff = (n[mp] - dirn[near]).mean(axis=0)
        assert np.abs(diff).max() < 1e-4   # opening angle 1/gamma = 1.3e-4


def test_unstable_ring_is_refused():
    if not HAVE_SAD:
        pytest.skip("SHINKU_SAD not set")
    from shinku.sad import SadError
    from shinku.sad.export import export_lattice
    lattice = (ROOT / "examples/test_ring/test_ring.sad").read_text()
    lattice = lattice.replace("QF =(L=0.4 K1= 0.36)", "QF =(L=0.4 K1= 3.6)")
    with pytest.raises(SadError, match="no stable closed orbit|closed orbit is not periodic"):
        export_lattice(lattice, use="RING")


# ---------------------------------------------------------------------------
# Test ring with a solenoid region

@pytest.fixture(scope="module")
def sol_ring():
    from shinku.sad.export import export_lattice
    lattice = (ROOT / "examples/test_ring/test_ring_sol.sad").read_text()
    table = export_lattice(lattice, use="RING")
    return lattice, table


@needs_sad
def test_solenoid_orbit_against_sad(sol_ring):
    _, table = sol_ring
    src, res = build_sources(table)
    inside = solenoid_field(table) != 0
    assert inside.sum() > 5
    assert np.abs(res[inside]).max() < 1e-9
    assert np.abs(res).max() < 1e-6


@needs_sad
def test_solenoid_energy_loss_against_sad(sol_ring):
    """SAD radiates the field of the solenoid ramps separately from the
    other fields; solenoid_ramps="separate" reproduces it."""
    from shinku.sad import run_sad
    lattice, table = sol_ring
    r = run_sad(lattice + "\nFFS USE=RING;\nCELL; RAD; RADCOD; CALC6D; CALC; EMITDIVB=100;"
                "\nemi=Emittance[]; Print[\"RES U0 \",EnergyLossU0/.emi];\nend;\nSTOP;\n")
    u0 = r.float("U0")
    first = table.name.index("SIN") - 1    # the ramps reach into the neighbours
    last = table.name.index("SOUT") + 1
    region = range(first, last + 1)
    delta = table.orbit[:, 5]
    sad_region = sum((delta[i] - delta[i + 1]) * table.energy for i in region)
    for mode, tol in (("separate", 2e-6), ("vector", 1e-5)):
        src, _ = build_sources(table, solenoid_ramps=mode)
        assert src.energy_loss() == pytest.approx(u0, rel=tol), mode
        ours = src.per_element(src.power)
        if mode == "separate":
            assert sum(ours.get(i, 0.0) for i in region) == pytest.approx(sad_region, rel=1e-3)
        else:   # the radial field partly cancels the skew dipole field here
            assert sum(ours.get(i, 0.0) for i in region) < 0.9 * sad_region


def test_with_bend_ramps():
    """F1 without FRINGE is a hard edge in SAD; with_bend_ramps radiates the ramps."""
    from shinku.kosen.sources import with_bend_ramps
    L, f = 0.4, 0.3
    t = _table([("DRIFT", {"L": 1.0}), ("BEND", {"L": L, "ANGLE": 5e-4, "F1": f}),
                ("DRIFT", {"L": 1.0})])
    def g2(tab):
        s, _ = build_sources(tab)
        return np.sum(s.g2 * s.dl)
    assert g2(with_bend_ramps(t)) / g2(t) == pytest.approx(1 - f / (3 * L), rel=1e-3)
    assert not np.any(t.param["FRINGE"])


def test_global_sources_of_a_selection():
    t = _table([("BEND", {"L": 2.0, "ANGLE": 0.05, "ROTATE": 0.3}), ("DRIFT", {"L": 1.0}),
                ("BEND", {"L": 1.0, "ANGLE": -0.02})])
    src, _ = build_sources(t)
    index = np.arange(1, len(src.s), 3)
    whole = global_sources(src, t, frames=True)
    for a, b in zip(whole, global_sources(src, t, frames=True, index=index)):
        assert np.array_equal(a[index], b)
    pos, dirn, curv, axes = whole
    assert np.allclose(np.linalg.norm(curv, axis=1), src.g, rtol=1e-12)
    assert np.allclose(np.einsum("ij,ij->i", curv, dirn), 0.0, atol=1e-15)
    assert np.allclose(axes @ axes.transpose(0, 2, 1), np.eye(3), atol=1e-14)
