import copy
import os
from pathlib import Path

import numpy as np
import pytest

from shinku import joined as J
from shinku import run as R
from shinku.inputfile import InputError, check_pair, complete_joined, read_input, write_toml

EX = Path(__file__).parents[1] / "examples" / "run" / "crossing"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


@pytest.fixture(scope="module")
def data():
    try:
        return read_input(EX / "rings.toml")
    except InputError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def result(data, tmp_path_factory):
    """The example with less light and fewer cells: (folder of the inputs, results)."""
    where = tmp_path_factory.mktemp("rings")
    for name, hours in (("a", [100, 1000]), ("b", [50, 500])):
        d = read_input(EX / f"{name}.toml")
        d["lattice"]["file"] = str(EX / d["lattice"]["file"])
        d["wall"]["file"] = str(EX / d["wall"]["file"])
        d["light"].update(photons=20_000, spacing=0.01)
        d["pressure"].update(rays=256, cell=0.1, angles=8)
        d["dose"]["ampere_hours"] = hours
        d["output"].update(figures=False, wall3d=False)
        (where / f"{name}.toml").write_text(write_toml(d))
    return where, J.run(data, where, where / "out")


@pytest.mark.parametrize("change, text", [
    (lambda d: d.pop("join"), r"\[join\]"),
    (lambda d: d["join"].pop("common"), "common is missing"),
    (lambda d: d["join"].update(common=-1), "above 0"),
    (lambda d: d["ring"].pop(), "exactly two"),
    (lambda d: d["ring"][1].update(name="A"), "the same"),
    (lambda d: d["ring"][1].update(name="../x"), "letters"),
    (lambda d: d["ring"][1].pop("s"), "s is missing"),
    (lambda d: d.update(beam={}), "beam"),
])
def test_mistakes_are_named(data, change, text):
    d = copy.deepcopy(data)
    change(d)
    with pytest.raises(InputError, match=text):
        complete_joined(d)


@pytest.mark.parametrize("change, text", [
    (lambda d: d.pop("pressure"), r"no \[pressure\]"),
    (lambda d: d["pressure"].update(model="1d"), "3d"),
    (lambda d: d["pressure"].update(gases=["H2"]), "gases"),
    (lambda d: d["wall"].update(range=[19.0, 22.5]), "common part"),
    (lambda d: d["dose"].update(ampere_hours=[1, 2]), "as many"),
])
def test_rings_must_fit_together(data, change, text):
    a, b = (read_input(EX / f"{n}.toml") for n in "ab")
    check_pair(data, a, b)
    change(b)
    with pytest.raises(InputError, match=text):
        check_pair(data, a, b)


def test_round_trip_and_check(data, tmp_path):
    p = tmp_path / "copy.toml"
    p.write_text(write_toml(data))
    assert read_input(p) == data
    assert J.check(data, EX, tmp_path).count("the input is complete") == 2
    assert (tmp_path / "A" / "wall.html").exists() and (tmp_path / "B" / "wall.html").exists()


@sad
def test_one_vacuum(result):
    _, r = result
    a, b = r.rings.values()
    ex = a.kiryu.exchange
    assert a.kiryu is b.kiryu and ex.lost < 1e-5
    assert np.array_equal(a.mine, ~b.mine)
    for x in (a, b):                    # no light is lost where the walls are open
        lo, hi = x.input["wall"]["range"]
        m = (x.light.s >= lo) & (x.light.s <= hi)
        assert x.photons.sum() == pytest.approx(x.light.photons[m].sum(), rel=1e-3)
        assert np.all(x.photons[ex.area == 0] == 0)
    for c, k in zip(a.cases, b.cases):
        for g in ("H2", "CO"):
            q = c.gas[g].sum()
            assert sum(c.by_source[g].values()) == pytest.approx(q)
            assert sum(c.pumped[g].values()) == pytest.approx(q, rel=1e-6)
        assert c.pumped is not k.pumped and c.pumped["H2"] == k.pumped["H2"]
        # both beams pass the same point, and part from there
        p, q = (np.interp([19.65, 16.2], z.orbit.s, z.orbit.total) for z in (c, k))
        assert p[0] == pytest.approx(q[0], rel=0.03) and p[1] > 1.1 * q[1]
    assert [c.ampere_hours for c in b.cases] == [50, 500]


@sad
def test_walls_are_open_where_the_other_ring_is(result):
    _, r = result
    runs = list(r.rings.values())
    p = runs[0].patches
    test = p.scene.unions[-1][1]
    rng = np.random.default_rng(0)
    c, s = np.cos(0.1), np.sin(0.1)
    for i, x in enumerate(runs):
        t = np.nonzero(p.chamber[p.object] == i)[0]
        t = rng.choice(t[np.abs(p.local[t, :, 0].mean(axis=1) - 19.65) < 1.0], 500)
        q = p.local[t].mean(axis=1)
        third = np.full(len(t), 1 / 3)
        bad = test(p.scene, p.object[t], t - p.offset[p.object[t]], third, third)
        # the same with the pipes as racetracks 0.045 x 0.025 about straight axes
        k = 1 if i == 0 else -1
        u = np.abs(c * q[:, 1] - k * s * (q[:, 0] - 19.65))
        edge = np.maximum(u - 0.020, 0) ** 2 + q[:, 2] ** 2 - 0.025**2
        sure = np.abs(edge) > 1e-4 * 0.4
        assert np.array_equal(bad[sure], edge[sure] < 0) and bad.any() and not bad.all()


@sad
def test_second_run_reads_the_light(data, result):
    where, r = result
    J.write(r, where / "out", where)
    for f in ("report.txt", "input.toml", "A/report.txt", "B/pressure/orbit_500Ah.csv",
              "A/pressure/gauges_1000Ah.csv", "A/pressure/wall_100Ah.csv"):
        assert (where / "out" / f).stat().st_size > 0, f
    assert "light on the wall of B" in (where / "out/report.txt").read_text()
    said = []
    again = J.run(data, where, where / "out", said.append)
    assert "A: light: from the last run" in said and "B: light: from the last run" in said
    assert again.rings["B"].cases[1].orbit.total == pytest.approx(
        r.rings["B"].cases[1].orbit.total, rel=1e-6)
    read_input(where / "out" / "input.toml")


@sad
def test_common_part_must_be_straight(data, result):
    where, r = result
    d = copy.deepcopy(data)
    d["join"]["common"] = 2.5
    with pytest.raises(InputError, match="not straight"):
        J._join(d, list(r.rings.values()))


@sad
def test_doses_do_not_depend_on_the_cells_of_the_pressure():
    """With a width the doses are counted in narrow cells, whatever [pressure] angles is."""
    d = read_input(EX / "a.toml")
    d["light"].update(photons=20_000, spacing=0.01)
    d["pressure"].update(rays=64, cell=0.1)
    d["dose"]["width"] = 0.01
    gas = {}
    for around, angles in ((4, 90), (12, 90), (4, 1)):
        d["pressure"]["angles"], d["dose"]["angles"] = around, angles
        gas[around, angles] = R.run(d, EX).cases[0].gas["H2"].sum()
    assert gas[4, 90] == pytest.approx(gas[12, 90], rel=1e-3)
    assert gas[4, 1] > 1.2 * gas[4, 90]
