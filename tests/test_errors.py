"""Magnet errors: drawing, FFS commands, and what SAD does with them."""
import os
from pathlib import Path

import numpy as np
import pytest

from shinku.inputfile import InputError, read_toml
from shinku.sad import errors as E
from shinku.sad.export import ElementTable, export_lattice

EX = Path(__file__).parents[1] / "examples" / "lifetime"
LATTICE = (EX.parent / "test_ring" / "test_ring.sad").read_text()
TUNES = (EX / "tunes.sad").read_text()
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def table(rows):
    """rows of (name, type, length, K1)."""
    s = np.r_[0, np.cumsum([r[2] for r in rows])]
    k = np.array([r[3] for r in rows] + [0.0])
    return ElementTable(4e9, 0.511e6, [r[0] for r in rows] + ["$$$"], [r[1] for r in rows] + ["END"],
                        s, {"K1": k})


def group(elements, **k):
    return {"elements": elements, "dx": 0.0, "dy": 0.0, "roll": 0.0, "k1": 0.0, **k}


def test_draw():
    q, d = ("Q", "QUAD", 0.5, 0.3), ("L", "DRIFT", 1.0, 0.0)
    t = table([q, ("M", "MARK", 0.0, 0.0), q, d, q, d, ("S", "SEXT", 0.2, 0.0), d,
               ("P", "MULT", 0.2, 0.1)])
    e = E.draw(t, [group(["Q", "S", "P"], dx=1e-4, k1=1e-3)], 1)
    # Q.2 is a piece of the first magnet; a sextupole has no K1
    assert set(e) == {("Q.1", "dx"), ("Q.1", "k1"), ("Q.3", "dx"), ("Q.3", "k1"), ("S", "dx"),
                      ("P", "dx"), ("P", "k1")}
    more = E.draw(t, [group(["Q", "S", "P"], dx=1e-4, k1=1e-3), group(["S"], dx=2e-4)], 1)
    assert more["S", "dx"] == pytest.approx(2 * e["S", "dx"])
    assert more["P", "dx"] == e["P", "dx"]
    near = E.draw(t, [group(["*"], dx=1e-4, without=[[3.0, 1.2]])], 1)      # through s = 0
    assert {k[0] for k in near} == {"Q.3"}
    many = table([q, d] * 2000)
    v = np.array(list(E.draw(many, [group(["Q"], dy=1e-4)], 3).values()))
    assert v.std() == pytest.approx(1e-4, rel=0.05) and np.abs(v).max() <= 3e-4


def test_commands():
    text = E.commands({("Q.1", "dx"): 1e-5, ("Q.1", "k1"): 1e-2, ("Q.2", "roll"): 0.0},
                      {"Q.1": 1e-2, "Q.3": 1e-3})
    assert text.splitlines() == ["DELX ADD UNIFORM 1e-05 Q.1;", "DK ADD UNIFORM 0.0201 Q.1;",
                                 "DK ADD UNIFORM 0.001 Q.3;"]


@pytest.mark.parametrize("change, message", [
    ({"error": None}, "missing"),
    ({"error": [{"elements": "Q*"}]}, "rms"),
    ({"seeds": [1, 1]}, "seeds"),
    ({"target": {"beat": -1}}, "above 0"),
    ({"trim": {"elements": []}}, "elements"),
    ({"extra": {}}, "unknown"),
])
def test_wrong_input(change, message):
    d = read_toml(EX / "error_sets.toml")
    for k, v in change.items():
        d.pop(k) if v is None else d.__setitem__(k, v)
    with pytest.raises(InputError, match=message):
        E.complete(d)


@sad
def test_every_magnet_keeps_its_own_error():
    """Repeated elements, after CELL and CALC: exactly what was drawn."""
    ring = E.Ring(LATTICE, "RING", TUNES)
    names = E.components(ring.table)
    e = E.draw(ring.table, [group(["Q*"], dx=5e-5, dy=5e-5, roll=1e-3, k1=1e-3),
                              group(["MS"], dx=5e-5, dy=5e-5, k1=1e-3)], 2)
    t = export_lattice(LATTICE, "RING", setup=TUNES + E.commands(e))
    for k, key in (("dx", "DX"), ("dy", "DY"), ("roll", "ROTATE")):
        want = np.array([e.get((n, k), 0.0) for n in names])
        assert np.count_nonzero(want) == (80 if k == "roll" else 81)
        got = t.param[key] - ring.table.param[key]
        np.testing.assert_allclose(got[1:], want[1:], atol=1e-12)   # 0: the orbit, kept in a MARK
    want = np.array([1 + e.get((n, "k1"), 0.0) for n in names])
    np.testing.assert_allclose(t.param["K1"], ring.table.param["K1"] * want, atol=1e-12)


@sad
def test_roll_of_a_multipole():
    """DTHETA puts it into DROTATE, which does the same as ROTATE."""
    a, b, c = (E.linear_optics(LATTICE, "RING", TUNES + 'LINE["K1","MS"]=0.1;\n' + q) for q in (
        "", E.commands({("MS", "roll"): 0.1}), 'LINE["ROTATE","MS"]=0.1;\n'))
    np.testing.assert_allclose(b.along, c.along, atol=1e-9)
    assert np.abs(a.along - b.along).max() > 1e-3


@sad
def test_example_reaches_its_targets(tmp_path):
    d = read_toml(EX / "error_sets.toml")
    d["seeds"] = [1, 2]                     # 1: the errors first reduce the emittance
    d = E.complete(d)
    sets = E.run(d, EX, tmp_path)
    bare = E.linear_optics(LATTICE, "RING", TUNES)
    for r in sets:
        text = (tmp_path / f"errors_{r.seed}.sad").read_text()
        o = E.linear_optics(LATTICE, "RING", text)          # the file alone does it
        beat = o.along[:, :2] / bare.along[:, :2] - 1
        assert r.good
        assert np.sqrt((beat**2).mean()) == pytest.approx(0.03, rel=0.1)
        assert o.emittance[1] == pytest.approx(1.5e-9, rel=0.11)
        np.testing.assert_allclose(o.tunes, bare.tunes, atol=3e-4)
    assert len((tmp_path / "errors.csv").read_text().splitlines()) == 3


@sad
def test_targets_out_of_reach():
    ring = E.Ring(LATTICE, "RING", TUNES)
    with pytest.raises(ValueError, match="already"):
        ring.errors([group(["Q*"], dy=1e-5)], 1, emittance_y=1e-12)
    with pytest.raises(ValueError, match="dy or roll"):
        ring.errors([group(["Q*"], dx=1e-5)], 1, emittance_y=2e-9)
