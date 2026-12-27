import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shinku.inputfile import InputError, read_toml
from shinku.kiryu import factor as F
from shinku.kiryu.gas import mean_speed
from shinku.kiryu.line import Line

EX = Path(__file__).parents[1] / "examples" / "gauges" / "factor.toml"
C = 60.0


def table(path, head, *columns):
    path.write_text("\n".join([head, *(",".join(map(str, q)) for q in zip(*columns))]) + "\n")


def case(folder, photons=None, **more):
    at = np.arange(0.25, C, 0.5)
    table(folder / "light.csv", "s_m,photons_absorbed_per_s_m", at,
          np.full(len(at), 1e18) if photons is None else photons(at))
    table(folder / "g.csv", "gauge,s_m", ["A", "B", "C"], [10, 30, 50])
    d = {"line": {"length": C, "cell": 0.5}, "light": {"file": "light.csv"},
         "duct": [{"diameter": 0.09}],
         "mixture": {"gases": {"H2": 1.0, "CO": 0.25}},
         "gauges": {"file": "g.csv", "pump": "ion"},
         "pump": [{"name": "ion", "s": [10, 30, 50], "speed": {"H2": 0.3, "CO": 0.2},
                   "port": {"H2": 0.1, "CO": 0.05}}]}
    for k, v in more.items():
        d[k] = {**d[k], **v} if isinstance(v, dict) and k in d else v
    return F.complete(d)


def test_even_pressure(tmp_path):
    """A wide pipe has one pressure: the factor is what the port and the sensitivity make of it."""
    d = case(tmp_path, duct=[{"conductance": 1e6}])
    c = F.Model(d, tmp_path).solve()
    way = {"H2": 0.1 / 0.4, "CO": 0.05 / 0.25}
    beam = {"H2": 1 / way["H2"], "CO": 0.25 / way["CO"]}        # the mixture was found at the gauge
    read = 0.45 * 1 + 1.05 * 0.25
    assert c.factor["total"] == pytest.approx(sum(beam.values()) / read, rel=1e-3)
    assert c.factor["reading"] == pytest.approx((0.45 * beam["H2"] + 1.05 * beam["CO"]) / read, rel=1e-3)
    assert c.factor["scattering"] == pytest.approx(
        (2 / 98 * beam["H2"] + 100 / 98 * beam["CO"]) / read, rel=1e-3)
    d["mixture"]["where"] = "beam"
    c = F.Model(d, tmp_path).solve()
    read = 0.45 * way["H2"] + 1.05 * 0.25 * way["CO"]
    assert c.factor["total"] == pytest.approx(1.25 / read, rel=1e-3)


def test_against_the_line(tmp_path):
    """Peaks of light between the gauges, one gas: the same as solving the line by hand."""
    def photons(s):
        return 1e18 * (0.1 + np.exp(-((s - 20) / 2) ** 2))
    d = case(tmp_path, photons, mixture={"gases": {"H2": 1.0}}, **{"yield": {"alpha": 0.4}})
    m = F.Model(d, tmp_path)
    c = m.solve()
    line = Line(m.edges, np.pi * 0.09**3 / 12 * mean_speed("H2"), ring=True)
    line.gas = m.photons ** 0.6
    for s in (10, 30, 50):
        line.pump(0.1 * 0.3 / 0.4, s)
    p = line.solve()
    at = [p[int(s / 0.5)] for s in (10, 30, 50)]
    assert c.factor["total"] == pytest.approx(p.mean() / (0.45 * 0.25 * np.mean(at)), rel=1e-3)
    assert c.factor["total"] > 1 / (0.45 * 0.25)
    np.testing.assert_allclose(c.pressure["H2"] / p, c.pressure["H2"][0] / p[0], rtol=1e-3)


def test_measured_gauges(tmp_path):
    """Readings three times the calculated ones do not change the factor; a gauge at its limit is
    left out."""
    d = case(tmp_path)
    m = F.Model(d, tmp_path)
    c = m.solve()
    table(tmp_path / "m.csv", "gauge,p_Pa", ["C", "A", "B"], 3 * c.reading[[2, 0, 1]])
    d = case(tmp_path, measured={"file": "m.csv"})
    m = F.Model(d, tmp_path)
    fit, f = m.fitted(m.solve())
    np.testing.assert_allclose(fit.ratio, 3, rtol=1e-6)
    assert f == pytest.approx(c.factor, rel=1e-6)
    table(tmp_path / "m.csv", "gauge,p_Pa", ["C", "A", "B"], [1e-8, 5e-8, 6e-8])
    d["measured"]["lowest"] = 1e-8
    fit, f = F.Model(d, tmp_path).fitted(m.solve())
    assert fit.names == ["A", "B"] and fit.left == {"at the lower limit": ["C"]}


def test_ranges(tmp_path):
    d = case(tmp_path, duct=[{"conductance": 1e6}], mixture={"gases": {"H2": 1.0}},
             pump=[{"name": "ion", "s": [10, 30, 50], "speed": {"H2": 0.3}, "port": {"H2": 0.1},
                    "vary": [0.5, 2.0]}], output={"samples": 50})
    r = F.run(d, tmp_path)
    low, high = ((0.1 + 0.3 * f) / 0.1 / 0.45 for f in (0.5, 2.0))
    assert r.influence[0][:4] == ("speed", "ion", 0.5, 2.0)
    assert r.influence[0][4]["total"] == pytest.approx((low, high), rel=1e-3)
    assert low < r.varied["total"].min() < r.varied["total"].max() < high
    assert r.varied["total"].std() > 0


def test_places(tmp_path):
    """Strips per metre, through s = 0, from a file; the light of a narrow peak is kept."""
    table(tmp_path / "strip.csv", "from_m,to_m,factor", [5, 55], [15, 65], [1, 0.5])
    d = case(tmp_path, pump=[{"name": "ion", "s": 10, "speed": {"H2": 0.3, "CO": 0.1}, "port": 0.05},
                             {"name": "a", "range": [50, 70], "speed": {"H2": 0.1}},
                             {"name": "b", "file": "strip.csv", "speed": {"H2": 0.1}}])
    m = F.Model(d, tmp_path)
    assert m.pumps["ion"].sum() == 1
    assert m.pumps["a"].sum() == pytest.approx(20) and m.pumps["a"][0] == pytest.approx(0.5)
    assert m.pumps["b"].sum() == pytest.approx(15)
    assert m.ports["ion"]["H2"] == pytest.approx(0.05 * np.sqrt(28.014 / 2.016), rel=1e-6)
    table(tmp_path / "light.csv", "s_m,photons_absorbed_per_s_m", [0, 20, 20.05, 20.1, 40],
          [0, 0, 1e18, 0, 0])
    assert F.Model(d, tmp_path).photons.sum() * 0.5 == pytest.approx(5e16, rel=1e-6)


@pytest.mark.parametrize("change, text", [
    ({"duct": []}, "duct"),
    ({"duct": [{"s": [0, 10], "diameter": 0.1}]}, "no \\[\\[duct"),
    ({"gauges": {"pump": "x"}}, "there is no"),
    ({"mixture": {"where": "there"}}, "where"),
    ({"mixture": {"gases": {"CH4": 1.0}}}, "nothing pumps CH4"),
    ({"pump": [{"name": "ion", "s": 10, "speed": 0.1}]}, "needs port"),
    ({"pump": [{"name": "ion", "s": 10, "range": [0, 1], "speed": 0.1}]}, "one of s"),
])
def test_wrong_input(tmp_path, change, text):
    with pytest.raises(InputError, match=text):
        F.Model(case(tmp_path, **change), tmp_path).solve()


def test_example(tmp_path):
    pytest.importorskip("matplotlib")
    d = read_toml(EX)
    d["output"] = {"samples": 20}
    r = F.run(F.complete(d), EX.parent)
    F.write(r, tmp_path)
    text = (tmp_path / "report.txt").read_text()
    assert "factor on the mean" in text and "for shinku-kagero: file = orbit.csv" in text
    assert {"orbit.csv", "gauges.csv", "variants.csv", "factor.png"} <= {
        p.name for p in tmp_path.iterdir()}
    # Kagero can use the tables, and gets the measured level at the gauges
    from shinku.kagero.pressure import entry
    s = np.arange(0, 384, 1.0)
    e = entry({"name": "ring", "file": "orbit.csv", "gauges": str(EX.parent / "../lifetime/gauges.csv"),
               "lowest": 0.0, "smooth": 0.0, "factor": 1.0, "base": 0.0}, s, 384.0, tmp_path)
    w = {g: F.scattering(g) for g in e.gases}
    y = sum(w[g] * p for g, p in e.gases.items()).mean()
    assert y / e.fit.measured.mean() == pytest.approx(r.fitted["scattering"], rel=0.02)
    with open(tmp_path / "variants.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 20


def test_command(tmp_path):
    q = subprocess.run([sys.executable, "-c", "import sys; from shinku.kiryu.cli import main; "
                        "sys.exit(main(['factor', 'nothing.toml']))"], capture_output=True, text=True,
                       cwd=tmp_path)
    assert q.returncode == 1 and "nothing.toml" in q.stderr


def test_measured_from_a_logged_table(tmp_path):
    d = case(tmp_path)
    p = F.Model(d, tmp_path).solve().reading
    (tmp_path / "log.csv").write_text("\n".join(
        ["time,current,V:A,V:B,V:C", *(f"2030-03-01 00:{m:02d},800,{p[0]},{2 * p[1]},{p[2]}"
                                       for m in range(40))]))
    table(tmp_path / "m.csv", "gauge,p_Pa", ["A", "B", "C"], p * [1, 2, 1])
    r = [F.run(case(tmp_path, measured=q), tmp_path) for q in (
        {"file": "m.csv"}, {"file": "log.csv", "columns": "V:(.)", "current_unit": "mA",
                            "current": [0.7, 0.9]})]
    assert r[0].fitted == pytest.approx(r[1].fitted, rel=1e-6)
    assert "readings at 0.7 to 0.9 A" in F.report(r[1])
    F.write(r[1], tmp_path / "out", figures=False)
    assert (tmp_path / "out/measured.csv").exists()
    with pytest.raises(InputError, match="needs current"):
        case(tmp_path, measured={"file": "log.csv", "columns": "V:(.)"})
