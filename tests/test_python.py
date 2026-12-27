"""``import shinku``: one way into all calculations (docs/python.md)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import shinku
from shinku.inputfile import read_toml

EX = Path(__file__).parents[1] / "examples"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def close():
    import matplotlib.pyplot as plt
    plt.close("all")


@pytest.fixture(autouse=True, scope="module")
def no_window():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")


def test_import_is_light():
    code = ("import sys, shinku; assert 'numpy' not in sys.modules; shinku.load; "
            "assert 'matplotlib' not in sys.modules; assert 'Lattice' in dir(shinku)")
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(AttributeError, match="nothing"):
        shinku.nothing


@pytest.mark.parametrize("name, kind", [
    ("run/ring.toml", "run"), ("run/crossing/rings.toml", "joined"),
    ("lifetime/ring.toml", "lifetime"), ("lifetime/touschek.toml", "lifetime"),
    ("chamber/chamber.toml", "chamber")])
def test_kinds_and_copies(name, kind, tmp_path):
    c = shinku.load(EX / name)
    assert c.kind == kind and "Case" in repr(c)
    assert "complete" in c.check()
    p = tmp_path / "copy.toml"
    p.write_text(str(c), encoding="utf-8")
    assert read_toml(p) == {k: v for k, v in c.data.items() if v != []}
    assert shinku.load(p).data == c.data
    assert shinku.load(read_toml(EX / name), EX).data == c.data


def test_what_is_no_input():
    with pytest.raises(shinku.InputError, match="shinku-errors"):
        shinku.load(EX / "lifetime/error_sets.toml")
    with pytest.raises(shinku.InputError, match="not an input"):
        shinku.load({"title": "nothing"})


def test_changes():
    c = shinku.load(EX / "run/ring.toml")
    d = c.changed(beam={"current": np.float64(0.7)}, dose={"ampere_hours": (10, 20)},
                  output={"region": {"mask": None}})
    assert d["beam"]["current"] == 0.7 and c["beam"]["current"] == 0.5
    assert d["beam"]["bunches"] == 500 and d["dose"]["ampere_hours"] == [10, 20]
    assert list(d["output"]["region"]) == ["bend"]
    with pytest.raises(shinku.InputError, match="curent"):
        c.changed(beam={"curent": 1})
    d["beam"]["curent"] = 1
    with pytest.raises(shinku.InputError, match="curent"):
        d.check()


def test_missing_files():
    c = shinku.load(EX / "lifetime/ring.toml").changed(aperture={"wall": "none.wall3d"})
    with pytest.raises(shinku.InputError, match="none.wall3d"):
        c.check()


def test_chamber(tmp_path):
    from matplotlib.figure import Figure
    c = shinku.load(EX / "chamber/chamber.toml").changed(model={"rays": 256})
    r = c.run(tmp_path / "out", progress=False)
    assert isinstance(r, shinku.Result) and "wall" in repr(r)
    assert (tmp_path / "out/report.txt").read_text() == r.report() + "\n"
    line = next(iter(r.lines))
    assert (tmp_path / f"out/{line}.png").exists() and (tmp_path / "out/wall.html").exists()
    ax = Figure().subplots()
    assert r.plot(line, ax) is ax and len(ax.get_lines()) > 0
    for name in r.plots:
        r.plot(name)
    with pytest.raises(ValueError, match="there are: "):
        r.plot("nothing")
    close()


@sad
def test_lattice(tmp_path):
    a = shinku.Lattice(EX / "toy_ring/toy_ring.sad", "RING")
    assert a.circumference == pytest.approx(384) and a.energy == pytest.approx(4e9, rel=1e-6)
    assert np.all(a.emittances[0] > 0) and "GeV" in a.report()
    # at the entrances of the elements: the optics of SAD without coupling
    o, i = a.optics.at(a.table.s[:-1]), slice(0, -1)
    assert o.beta == pytest.approx(a.linear.along[i, :2], rel=2e-3)
    assert o.dispersion[:, 0] == pytest.approx(a.linear.along[i, 2], rel=0.02)
    assert abs(o.dispersion[:, 1]).max() < 1e-6
    assert len(a.plot(s_range=(0, 40))) == 2
    assert a.plot().size == 2
    a.write(tmp_path)
    assert {"report.txt", "optics.csv", "optics.png", "orbit.png", "plan.png"} <= {
        p.name for p in tmp_path.iterdir()}
    text = (EX / "toy_ring/toy_ring.sad").read_text() + "\nFFS USE=RING;\n"
    assert shinku.Lattice(text).circumference == a.circumference
    close()


@sad
def test_light_and_pressure_then_lifetime(tmp_path):
    c = shinku.load(EX / "run/ring.toml").changed(
        light={"photons": 20_000, "spacing": 0.01}, dose={"ampere_hours": [100]},
        pressure={"rays": 256, "cell": 0.1, "angles": 8}, output={"step": 0.1, "wall3d": False})
    steps = []
    r = c.run(progress=steps.append)
    assert "lattice (SAD)" in steps and "light: from the last run" not in steps
    assert {"power", "photons", "power_map", "magnets", "pressure", "pressure_map"} == set(r.plots)
    assert r.plot("pressure").get_lines()
    # more dose: the same light, a lower pressure
    steps.clear()
    q = c.changed(dose={"ampere_hours": [1000]}).run(tmp_path / "out", steps.append)
    assert "light: from the last run" in steps
    assert q.light is r.light and q.cases[0].orbit.total.max() < r.cases[0].orbit.total.max()
    assert (tmp_path / "out/figures/power.png").exists()
    assert (tmp_path / "out/light/light.npz").exists()
    steps.clear()
    c.changed(light={"photons": 21_000}).run(progress=steps.append)
    assert "light: from the last run" not in steps

    # the pressure on the beam goes into the lifetime
    t = shinku.load(EX / "lifetime/ring.toml").changed(
        lattice={"file": str((EX / "run" / c["lattice"]["file"]).resolve())})
    t["pressure"].append({"name": "bend", "file": r.cases[0].orbit})
    x = t.run(progress=False)
    p = r.cases[0].orbit
    path = tmp_path / "orbit.csv"
    p.write_csv(path)
    t["pressure"][-1]["file"] = str(path)
    steps.clear()
    y = t.run(progress=steps.append)
    assert steps == ["optics and aperture: from the last run"]
    assert y.lifetime == pytest.approx(x.lifetime, rel=1e-5)
    assert y.plot("ring").size == 3 and "range" in y.plots
    close()


@sad
def test_lifetime_again():
    c = shinku.load(EX / "lifetime/touschek.toml")
    if "tracking" in c:
        c = c.changed(tracking=None)
    a = c.run(progress=False)
    b = c.changed(beam={"current": 2 * c["beam"]["current"]})
    one = b.run(progress=False)
    two = shinku.load(b.data, b.folder).run(progress=False)
    assert one.ring.optics is a.ring.optics and two.ring.optics is not a.ring.optics
    assert one.total == pytest.approx(two.total, rel=1e-9) and one.total < a.total
