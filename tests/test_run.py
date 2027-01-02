import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ring import ring_table
from shinku import run as R
from shinku.inputfile import InputError, complete, read_input, write_toml

EX = Path(__file__).parents[1] / "examples" / "run"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


@pytest.fixture(scope="module")
def data():
    try:
        return read_input(EX / "ring.toml")
    except InputError as e:
        pytest.skip(str(e))


def test_defaults_and_round_trip(data, tmp_path):
    assert data["light"]["method"] == "auto" and data["beam"]["direction"] == "+s"
    p = tmp_path / "copy.toml"
    p.write_text(write_toml(data), encoding="utf-8")
    assert read_input(p) == data
    assert complete(copy.deepcopy(data)) == data


@pytest.mark.parametrize("change, text", [
    (lambda d: d["beam"].update(curent=1), "curent"),
    (lambda d: d["beam"].pop("current"), "current is missing"),
    (lambda d: d["pump"][0].update(part="nowhere"), "nowhere"),
    (lambda d: d["pump"][0].update(sticking={"H2": 0.1}), "either speed"),
    (lambda d: d["pump"][0]["speed"].update(Xe=1.0), "Xe"),
    (lambda d: d["wall"].update(range=[5, 2]), "smaller value"),
    (lambda d: d["gas"][0].pop("energy"), "energy"),
    (lambda d: d["beam"].pop("bunches"), "bunches"),
    (lambda d: d.pop("dose"), "dose"),
    (lambda d: d["pressure"].update(model="2d"), "3d"),
    (lambda d: d["light"].update(photons="many"), "photons"),
    (lambda d: d["light"].update(reflect_above=20.0), "reflect_above"),
    (lambda d: d["desorption"][0].update(yields="cheese"), "copper"),
    (lambda d: d.pop("pressure"), "need"),
])
def test_mistakes_are_named(data, change, text):
    d = copy.deepcopy(data)
    change(d)
    with pytest.raises(InputError, match=text):
        complete(d)


def test_gas_without_a_pump(data, tmp_path):
    d = copy.deepcopy(data)
    d["pressure"]["gases"] = ["H2", "CO", "H2O", "CH4"]
    d["output"]["gauge_factors"] = {**d["output"]["gauge_factors"], "CH4": 1.4}
    for f in (R.check, R.run):                  # before anything is computed
        with pytest.raises(InputError, match="nothing pumps CH4"):
            f(d, EX, tmp_path)


def test_saved_light_belongs_to_the_triangles(data):
    """The hits are kept by the number of the triangle: another order is another key."""
    wall, _ = R._read_wall(data, EX)
    t = ring_table()
    a, _ = R._build_scene(data, wall, t, [])
    key = R._key(data, ["", ""], a)
    assert key == R._key(data, ["", ""], R._build_scene(data, wall, t, [])[0])
    v, f, tag = a.parts[a.objects[0][1]]
    a.parts[a.objects[0][1]] = (v, f[::-1], tag)
    assert key != R._key(data, ["", ""], a)
    d = copy.deepcopy(data)
    d["light"]["reflect_above"] = 5.0
    assert R._key(data, ["", ""], a) != R._key(d, ["", ""], a)


def test_check_reads_the_files(data, tmp_path):
    text = R.check(data, EX, tmp_path)
    assert "complete" in text and (tmp_path / "wall.html").exists()
    d = copy.deepcopy(data)
    d["parts"]["ante"]["chamber"] = "cellar"
    with pytest.raises(InputError, match="cellar"):
        R.check(d, EX, tmp_path)
    d = copy.deepcopy(data)
    d["lattice"]["file"] = "none.sad"
    with pytest.raises(InputError, match="none.sad"):
        R.check(d, EX, tmp_path)


def small(data, **pressure):
    d = copy.deepcopy(data)
    d["light"].update(photons=20_000, spacing=0.01)
    d["pressure"].update({"rays": 256, "cell": 0.1, "angles": 8} | pressure)
    d["output"].update(figures=False, step=0.1)
    return d


@sad
def test_run_balances_and_reuses_the_light(data, tmp_path):
    d = small(data)
    r = R.run(d, EX)
    lo, hi = d["wall"]["range"]
    m = (r.light.s >= lo) & (r.light.s <= hi)
    assert r.photons.sum() == pytest.approx(r.light.photons[m].sum(), rel=1e-3)
    assert r.light.power[m].sum() == pytest.approx(r.direct.power[(r.direct.s >= lo)
                                                                  & (r.direct.s <= hi)].sum(), rel=0.02)
    c = r.cases[1]
    for g in ("H2", "CO", "H2O"):
        q = c.gas[g].sum()
        assert sum(c.by_source[g].values()) == pytest.approx(q)
        assert sum(c.pumped[g].values()) == pytest.approx(q, rel=1e-6)
    for name, _, read, _, _ in c.gauges:
        assert sum(c.seen[name].values()) == pytest.approx(read, rel=1e-6)
    # the hot spot: rate x area of the mask x exp(E / R (1 / T0 - 1 / T))
    warm = np.exp(90e3 / 8.314463 * (1 / 293.15 - 1 / 380))
    assert c.by_source["CO"]["hot spot"] == pytest.approx(1e-10 * warm * 0.4 * 0.22, rel=0.06)
    R.write(r, tmp_path, EX)
    for f in ("report.txt", "input.toml", "light.html", "pressure_100Ah.html", "wall.vtk",
              "light/along_s.csv", "light/wall_map.csv", "light/by_magnet.csv",
              "pressure/orbit_1000Ah.csv", "pressure/wall_1000Ah.csv", "pressure/pumps_1000Ah.csv",
              "pressure/gauges_1000Ah.csv", "pressure/gauge_sources_1000Ah.csv"):
        assert (tmp_path / f).stat().st_size > 0, f
    q = np.genfromtxt(tmp_path / "light/along_s.csv", delimiter=",", names=True)
    assert np.sum(q["absorbed_W_per_m"]) * 0.1 == pytest.approx(r.light.power[m].sum(), rel=1e-3)
    # again with another dose: the light is not traced again, the result is the same
    said = []
    d["dose"]["ampere_hours"] = 1000
    again = R.run(d, EX, tmp_path, said.append)
    assert "light: from the last run" in said
    assert again.cases[0].orbit.total == pytest.approx(c.orbit.total, rel=1e-6)
    # from the written input: other paths, so the light is traced again, and kept at once
    (tmp_path / "light/light.npz").unlink()
    again = R.run(read_input(tmp_path / "input.toml"), tmp_path, tmp_path)
    assert not any("last run" in n for n in again.notes)
    assert (tmp_path / "light/light.npz").exists()


@sad
def test_line_agrees_with_3d(data):
    a, b = (R.run(small(data, model=m, cell=0.05), EX) for m in ("3d", "1d"))
    assert any("longer than half" in n for n in a.notes)
    assert not any("longer than half" in n for n in b.notes)
    a, b = (r.cases[1].orbit.average()["total"] for r in (a, b))
    assert b == pytest.approx(a, rel=0.08)


@sad
def test_command(tmp_path, data):
    bad = tmp_path / "bad.toml"
    bad.write_text(write_toml(data).replace("current = 0.5", "curent = 0.5"), encoding="utf-8")
    q = subprocess.run([sys.executable, "-m", "shinku.run", "run", str(bad)], capture_output=True,
                       text=True)
    assert q.returncode == 1 and "curent" in q.stderr and "Traceback" not in q.stderr


def test_cells_by_part(data):
    d = complete(small(data, cell={"default": 0.1, "mask": 0.02, "port": 0.05}))
    e = R._edges(d)
    h, mid = np.diff(e), 0.5 * (e[1:] + e[:-1])
    lo, hi = d["parts"]["mask"]["s"]
    inside = (mid > lo) & (mid < hi)
    assert h[inside].max() < 0.021 and h[mid < d["parts"]["port"]["s"][0] - 0.2].min() > 0.05
    assert np.isclose(e, lo).any() and np.isclose(e, hi).any() and e[0] == d["wall"]["range"][0]
    for bad in ({"mask": 0.02}, {"default": 0.1, "nowhere": 0.1}, {"default": 0.1, "ante": 0.1}):
        with pytest.raises(InputError, match="cell"):
            complete(small(data, cell=bad))


@sad
def test_factor_of_the_yields(data):
    d = small(data, cell=0.1, model="1d")
    a = R.run(d, EX)
    for q in d["desorption"]:
        q["factor"] = 2.0
    b = R.run(d, EX)
    light = [k for k in a.cases[0].by_source["H2"] if k.startswith("light")]
    assert light and all(b.cases[0].by_source["H2"][k] == pytest.approx(
        2 * a.cases[0].by_source["H2"][k]) for k in light)
