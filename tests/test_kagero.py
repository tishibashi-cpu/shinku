import copy
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shinku.constants import C_LIGHT, K_BOLTZMANN, R_E
from shinku.inputfile import InputError, read_toml
from shinku.kagero import aperture as A
from shinku.kagero import cli, scatter
from shinku.kagero.inputfile import complete, read_input
from shinku.kagero.lifetime import Lifetime, Ring, run, spread
from shinku.kagero.optics import Optics
from shinku.kagero.pressure import combine, entry, inside
from shinku.kosen.builder import WallBuilder, circle, cut, ellipse, rectangle

EX = Path(__file__).parents[1] / "examples" / "lifetime"
LATTICE = EX.parent / "test_ring" / "test_ring.sad"
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def smooth(bx=10.0, by=20.0, c=100.0, n=400, y0=0.0):
    """Constant beta, no dispersion, no coupling."""
    s = np.arange(n) * c / n
    m = np.zeros((n, 6, 6))
    for k, b in ((0, bx), (2, by), (4, 10.0)):
        m[:, k, k], m[:, k + 1, k + 1] = b**-0.5, b**0.5
    orbit = np.zeros((n, 4))
    orbit[:, 2] = y0
    return Optics(s, orbit, m, c, 7828.0, {"bucket_height": 0.01})


def test_cross_section_is_the_usual_formula():
    o = smooth()
    a = A.aperture(o, jaws=[A.Jaws("V", 50.0, None, (-0.003, 0.003))], two_j=(1.0, None))
    assert a.two_j[1] == pytest.approx(0.003**2 / 20, rel=1e-3)
    _, th = scatter.angles(o, a)
    n, e = scatter.coulomb(th, "CO", o.gamma)
    want = 2 * math.pi * R_E**2 * (36 + 64) * 20 / (o.gamma**2 * a.two_j[1])
    assert n[0] == pytest.approx(want, rel=5e-3)
    assert e[0] / n[0] == pytest.approx(14 / 100, rel=1e-3)


def test_bremsstrahlung_and_radiation_length():
    # 1 / X0 is the energy lost per length: integral of k dsigma/dk; n sigma X0 -> 4/3 ln(1/d) - ...
    for gas, m, x0 in (("H2", 2.016, 63.04), ("N2", 28.014, 37.99), ("Ar", 39.948, 19.55)):
        d = np.array([1e-8, 1e-6])
        s = scatter.bremsstrahlung(d, gas)
        x = 4 / 3 * math.log(100) * m / (6.02214076e23 * 1e4 * (s[0] - s[1]))
        assert x == pytest.approx(x0, rel=0.02)
    assert scatter.bremsstrahlung(1.0, "CO") == 0


def test_gas_names():
    assert scatter.atoms("CO2") == {6: 1, 8: 2} and scatter.atoms("CH4") == {6: 1, 1: 4}
    for bad in ("Xy", "co", "H2-", ""):
        with pytest.raises(ValueError):
            scatter.atoms(bad)


def test_clearance():
    w = WallBuilder("-y").pipe(0, 10, circle(0.03))
    w.modify(4, 6, lambda q: cut(q, y_min=-0.01, y_max=0.02))
    w.side_chamber("ante", [(7, rectangle(0.03, 0.004, center=(-0.05, 0))),
                            (9, rectangle(0.03, 0.004, center=(-0.05, 0)))])
    u = A.directions(144)
    r = A.clearance(w.build(), [2.0, 5.0, 8.0], [(0.01, 0.0), (0, 0.005), (0, 0)])
    b = u @ [0.01, 0.0]
    assert np.allclose(r[0], -b + np.sqrt(b * b + 0.03**2 - 0.01**2), atol=2e-5)
    up, down = np.argmax(u[:, 1]), np.argmin(u[:, 1])
    assert (r[1, up], r[1, down]) == pytest.approx((0.015, 0.015), rel=1e-3)
    left = np.argmin(u[:, 0])               # through the slot, to its end
    assert r[2, left] == pytest.approx(0.08, rel=1e-3) and r[2, up] == pytest.approx(0.03, rel=1e-3)
    # outside
    assert A.clearance(w.build(), [2.0], [(0.05, 0)]).max() == 0


def test_steps_count_with_the_smaller_side():
    w = WallBuilder("-y").pipe(0, 5, circle(0.03)).pipe(5, 10, circle(0.02)).build()
    r = A.clearance(w, [4.999, 5.0, 5.001], np.zeros((3, 2)))
    assert np.allclose(r.mean(1), [0.03, 0.02, 0.02], rtol=1e-3)


def test_aperture_of_a_displaced_orbit_and_an_ellipse():
    w = WallBuilder("-y").pipe(0, 100, ellipse(0.04, 0.02)).build()
    a = A.aperture(smooth(y0=0.005), w)
    assert a.two_j[1] == pytest.approx(0.015**2 / 20, rel=2e-3)
    a = A.aperture(smooth(10.0, 10.0), w)
    # both together: the largest amplitudes on the ellipse, all phases taken
    t = np.pi / 4
    f = a.amplitude(math.cos(t), math.sin(t))
    want = 1 / math.sqrt(10 * (math.cos(t)**2 / 0.04**2 + math.sin(t)**2 / 0.02**2))
    assert f == pytest.approx(want, rel=5e-3)


def test_collimators_narrow_or_replace():
    w = WallBuilder("-y").pipe(0, 100, circle(0.03))
    w.modify(49.9, 50.1, lambda q: cut(q, y_min=-0.005, y_max=0.005), name="V1")
    w, o = w.build(), smooth()
    at = [A.Jaws("V1", 50.0, None, (-0.01, 0.01))]
    assert A.aperture(o, w, at).two_j[1] == pytest.approx(0.005**2 / 20, rel=2e-3)
    at[0].replace = 0.5
    a = A.aperture(o, w, at)
    assert a.two_j[1] == pytest.approx(0.01**2 / 20, rel=2e-3)
    assert a.limits[0][1].name == "V1" and a.limits[0][1].half_gap[1] == pytest.approx(0.01, rel=1e-3)
    with pytest.raises(ValueError, match="outside the wall"):
        A.aperture(smooth(y0=0.04), w)


def test_nonlinear_collimator():
    # a skew sextupole a quarter of an oscillation before the jaws: y = b (k/2) (y^2 - x^2) + y'
    o = smooth(20.0, 20.0)
    m = np.eye(6)
    m[:2, :2] = m[2:4, 2:4] = [[0, 20.0], [-1 / 20.0, 0]]
    o.transfer[20.0, 40.0] = m
    jaws = [A.Jaws("N", 40.0, None, (-0.003, 0.01)), A.Jaws("wide", 60.0, (-0.03, 0.03), (-0.03, 0.03))]
    base = A.aperture(o, jaws=jaws).two_j[1]
    a = A.aperture(o, jaws=jaws, kicks=[A.Kick(20.0, 40.0, 0.0, -6.0)])
    amp = np.sqrt(20) * a.a[1] * a.radius[-1]
    p = np.linspace(0, 2 * np.pi, 4001)

    def lost(q):
        y = 20 * A.kick(0, q * np.cos(p), 0, -6.0)[1] - q * np.sin(p)
        return np.any(y > 0.01) or np.any(y < -0.003)

    assert a.two_j[1] == base and not lost(0.98 * amp) and lost(1.02 * amp)


def test_momentum_acceptance_with_dispersion():
    o = smooth()
    d = 0.5                             # x = d delta: N u = N0 (u - eta delta)
    o.normal[:, :, 5] -= o.normal[:, :, 0] * d
    o.__post_init__()
    a = A.aperture(o, WallBuilder("-y").pipe(0, 100, circle(0.02)).build())
    # orbit shift and oscillation around it add up
    assert np.allclose(a.momentum(o), 0.02 / (2 * d), rtol=1e-3)


def _input(**more):
    d = {"lattice": {"file": "none"}, "aperture": {"two_jx": 1e-5, "two_jy": 1e-7},
         "pressure": [{"name": "ring", "value": 1e-7, "gases": {"N2": 1}}]}
    d.update(more)
    return complete(d)


def _case(d, folder="."):
    o = smooth()
    q = Ring(o, A.aperture(o, two_j=(1e-5, 1e-7)), np.full(len(o.s), 0.01))
    return run(d, folder, prepared=q)


def test_lifetime_and_breakdown():
    d = _input(pressure=[{"name": "ring", "value": 1e-7, "gases": {"H2": 1, "CO": 1}},
                         {"name": "RF", "s": [90, 10], "value": 4e-7, "scan": [2e-7, 4e-7],
                          "range": [0.5, 2]}],
               section=[{"name": "a", "s": [0, 50]}])
    r = _case(d)
    n = 1 / (K_BOLTZMANN * 293.15)
    s = {g: r.ring.sigma(g)[:, 0].sum() for g in ("H2", "CO", "N2")}
    want = C_LIGHT * n * (0.8 * 0.5e-7 * (s["H2"] + s["CO"]) + 0.2 * 4e-7 * s["N2"])
    assert r.rate == pytest.approx(want, rel=0.01)
    for k in ("section", "entry", "gas", "process"):
        assert sum(r.by(k).values()) == pytest.approx(r.rate)
    assert set(r.by("section")) == {"a", "rest"}
    scan = r.scan(r.entries[1])
    assert scan[1][1] == pytest.approx(r.lifetime)
    assert 1 / scan[0][1] == pytest.approx(r.rate - 0.5 * r.by("entry")["RF"])
    assert r.influence()[0][0] == "RF"


def test_ranges():
    f = spread((0.5, 3.0), np.array([-1.959964, 0, 1.959964]))
    assert f == pytest.approx([0.5, 1, 3])
    d = _input()
    d["pressure"][0]["range"] = [0.5, 2.0]
    r = _case(d)
    q = np.percentile(r.sample(), [2.5, 50, 97.5]) / r.lifetime
    assert q == pytest.approx([0.5, 1, 2], rel=0.08)
    assert r.rate_with({}) == pytest.approx(r.rate)
    # a smaller aperture: the angles scale with its square root
    half = Ring(r.ring.optics, A.aperture(r.ring.optics, two_j=(0.5e-5, 0.5e-7)), r.ring.acceptance)
    assert Lifetime(half, r.entries).rate == pytest.approx(r.rate_with({}, 0.5), rel=1e-3)


def test_regions_and_map():
    d = _input(pressure=[{"name": "ring", "value": 1e-7, "range": [0.5, 2.0]},
                         {"name": "RF", "s": [90, 10], "value": 4e-7, "range": [0.3, 3.0]}],
               section=[{"name": "a", "s": [0, 50]}, {"name": "b", "s": [40, 60]}])
    r = _case(d)
    q = {v["name"]: v for v in r.regions()}
    assert {k: v["share"] * r.rate for k, v in q.items()} == pytest.approx(r.by("section"))
    assert q["b"]["length"] == pytest.approx(10, abs=0.3)       # 40 to 50 m belongs to a
    assert q["b"]["pressure"] == pytest.approx(1e-7) and q["b"]["beta"] == pytest.approx((10, 20))
    # b sees the ring only; x: factor on RF / factor on the ring, all widths added in quadrature
    p = r.by("entry")
    up, down = (np.hypot(np.log(a), np.log(b)) for a, b in ((2.0, 0.3), (0.5, 3.0)))
    share = [q["b"]["share"] * r.rate / (p["ring"] + p["RF"] * np.exp(v)) for v in (down, -up)]
    assert q["b"]["range"] == pytest.approx(share, rel=0.12)
    m = r.map(5.0)
    assert len(m) == 20 and m[:, 2].sum() == pytest.approx(1)
    assert m[0, 2] == pytest.approx(4 * m[10, 2], rel=1e-6)
    assert _case(_input()).regions()[0]["range"] is None


def test_pressure_that_a_measurement_needs():
    d = _input(pressure=[{"name": "ring", "value": 1e-7}, {"name": "RF", "s": [90, 10],
                                                           "value": 4e-7}], beam={
                   "other_lifetime": 1e5})
    r = _case(d)
    for goal in (0.5 * r.total, 1.05 * r.total):
        for k, f in r.needed(goal).items():
            assert f is not None
            x = {e.name: f for e in r.entries} if k == "all" else {k: f}
            assert 1 / (r.rate_with(x) + 1e-5) == pytest.approx(goal)
    assert set(r.needed(2e5).values()) == {None}


def test_collimators_alone():
    o = smooth(y0=0.001)
    a = A.aperture(o, jaws=[A.Jaws("V", 20.0, None, (-0.003, 0.003)),
                            A.Jaws("H", 60.0, (-0.004, 0.006), None)])
    v, h = a.jaws
    assert v.two_j == pytest.approx((np.inf, 0.002**2 / 20)) and v.half_gap == (np.inf, 0.002)
    assert h.two_j == pytest.approx((0.004**2 / 10, np.inf))
    assert a.two_j == pytest.approx((h.two_j[0], v.two_j[1]), rel=1e-3)


def test_calculated_pressure_brought_to_gauges(tmp_path):
    """A true pressure is found again from readings, although the calculated one is off by a factor
    that changes along the ring."""
    at = np.arange(0, 100, 0.5)
    shape = 1 + 0.8 * np.cos(2 * np.pi * at / 10)       # peaks between the gauges
    off = np.exp(0.7 * np.cos(2 * np.pi * at / 100))
    np.savetxt(tmp_path / "orbit.csv", np.c_[at, 1e-7 * shape, 3e-8 * shape], delimiter=",",
               header="s_m,p_H2_Pa,p_CO_Pa", comments="")
    g = np.arange(5, 100, 10.0)
    name = [f"G{i}" for i in range(len(g))]
    port = np.interp(g, at, shape) * 0.3e-7             # the reading is not the pressure on the beam

    def table(file, head, *columns):
        (tmp_path / file).write_text("\n".join([head, *(",".join(map(str, q)) for q in zip(*columns))]))
    table("gauges.csv", "gauge,s_m,reading_Pa", name, g, port)
    table("m.csv", "gauge,p_Pa", [*name[::-1], "X"], [*(port * np.interp(g, at, off))[::-1], 1e-7])
    d = _input(pressure=[{"name": "ring", "file": "orbit.csv", "gauges": "m.csv", "smooth": 0}])
    e = entry(d["pressure"][0], at, 100.0, tmp_path)
    np.testing.assert_allclose(e.gases["CO"], 3e-8 * shape * off, rtol=0.06)
    np.testing.assert_allclose(e.fit.along(e.fit.s), e.fit.ratio)
    assert e.fit.left == {"not in the calculation": ["X"]}
    assert e.fit.check()[0] < 1.2
    # one level for the whole ring
    d["pressure"][0]["smooth"] = 1e5
    e = entry(d["pressure"][0], at, 100.0, tmp_path)
    np.testing.assert_allclose(e.fit.along(at), np.exp(np.log(e.fit.ratio).mean()), rtol=1e-6)
    d["pressure"][0]["lowest"] = 1.0
    with pytest.raises(InputError, match="no gauge"):
        entry(d["pressure"][0], at, 100.0, tmp_path)
    assert "brought to 10 gauges" in "\n".join(cli._gauges(e))
    with pytest.raises(InputError, match="together"):
        _input(pressure=[{"name": "a", "value": 1e-7, "smooth": 3.0}])


def test_pressures(tmp_path):
    s = np.arange(0, 100, 0.5)
    assert inside(s, [(90, 10)], 100).sum() == inside(s, [(-10, 10)], 100).sum() == 41
    (tmp_path / "g.csv").write_text("name,s_m,p_Pa\na,10,1e-8\nb,90,3e-8\nc,50,0\n")
    d = _input(beam={"current": 1.0},
               pressure=[{"name": "g", "gauges": "g.csv", "factor": 2.0, "current": 0.5, "base": 1e-8},
                         {"name": "f", "file": "p.csv"}])
    e = entry(d["pressure"][0], s, 100.0, tmp_path, 1.0)
    p = e.gases["N2"]
    assert p[20] == pytest.approx(2e-8) and p[180] == pytest.approx(2 * 5e-8)
    assert p[0] == pytest.approx(2 * 3e-8)      # through s = 0
    (tmp_path / "p.csv").write_text("s_m,p_CO_Pa,p_total_Pa\n-5,1e-6,9\n0,2e-6,9\n5,1e-6,9\n")
    f = entry(d["pressure"][1], s, 100.0, tmp_path)
    assert list(f.gases) == ["CO"] and f.gases["CO"][0] == 2e-6
    a, b = combine([e, f])
    assert not np.any(a.mask & b.mask) and np.all(a.mask | b.mask) and a.gases["N2"][0] == 0
    with pytest.raises(InputError, match="whole ring"):
        combine([f])


@pytest.mark.parametrize("change, message", [
    ({"pressure": []}, "missing"),
    ({"pressure": [{"name": "a"}]}, "one of value"),
    ({"pressure": [{"name": "a", "value": 1e-7, "gases": {"Qq": 1}}]}, "unknown gas"),
    ({"pressure": [{"name": "a", "value": 1e-7, "range": [2, 3]}]}, "1 in between"),
    ({"pressure": [{"name": "a", "value": 1e-7, "current": 1}]}, "beam"),
    ({"aperture": {}}, "give wall"),
    ({"collimator": [{"name": "a", "s": 1}]}, "from, to"),
    ({"nonlinear": [{"name": "a", "s": 1, "collimator": "b"}]}, "name of a"),
    ({"beem": {}}, "unknown entry"),
])
def test_wrong_input(change, message):
    with pytest.raises(InputError, match=message):
        _input(**change)


@sad
def test_loss_angles_against_tracking():
    """Kicked particles tracked in SAD through a coupled ring stay inside the jaws for 97 % of
    the calculated angle and pass them for 103 %."""
    from shinku.kagero.optics import ring_optics
    from shinku.sad.runner import run_sad
    text = LATTICE.read_text()
    jaws = [A.Jaws("V", 0, None, (-0.002, 0.002)), A.Jaws("H", 0, (-0.004, 0.004), None)]
    o = ring_optics(text, "RING", radiation=False)
    t = o.table
    at = [60, 200]                      # elements whose entrance holds the jaws
    for j, k in zip(jaws, at):
        j.s = t.s[k - 1]
    ap = A.aperture(o, jaws=jaws)
    starts = [100, 157]
    phi, th = scatter.angles(o.at([t.s[k - 1] for k in starts]), ap, 6)
    lines = []
    for k, q in zip(starts, th):
        for f in (0.97, 1.03):
            px = " ,".join(f"{v:.9g}" for v in f * q * np.cos(phi))
            py = " ,".join(f"{v:.9g}" for v in f * q * np.sin(phi))
            lines.append(f"""
b=Table[Twiss[#,{k}],{{6}}]&/@{{"DX","DPX","DY","DPY","DZ","DDP"}};
b[[2]]=b[[2]]+{{{px}}}; b[[4]]=b[[4]]+{{{py}}}; b=Append[b,Table[1,{{6}}]];
mv=mh=Table[0,{{6}}]; r={{{k},b}};
Do[r=TrackParticles[r,{at[1]}]; mh=MapThread[Max,{{mh,Abs[r[[2,1]]]}}];
 r=TrackParticles[r,LINE["LENGTH"]]; r={{1,r[[2]]}};
 r=TrackParticles[r,{at[0]}]; mv=MapThread[Max,{{mv,Abs[r[[2,3]]]}}];
 r=TrackParticles[r,{k}],{{300}}];
Scan[Print["RES ",#]&,MapThread[Max,{{mv/0.002,mh/0.004}}]];""")
    log = run_sad(text + "\nFFS USE=RING;\nCELL; NORAD; CALC6D; CALC;\n" + "".join(lines)
                  + "\nSTOP;\n").log
    got = np.array([float(q.split()[1]) for q in log.splitlines() if q.startswith("RES ")])
    got = got.reshape(2, 2, 6)
    assert np.all(got[:, 0] < 1.0) and np.all(got[:, 1] > 1.0)


@sad
def test_example(tmp_path):
    pytest.importorskip("matplotlib")
    ex = tmp_path / "lifetime"
    for name in ("lifetime", "test_ring"):
        shutil.copytree(EX.parent / name, tmp_path / name)
    subprocess.run([sys.executable, str(ex / "make_wall.py")], check=True)
    out = tmp_path / "out"
    assert cli.main([str(ex / "ring.toml"), "-o", str(out)]) == 0
    text = (out / "report.txt").read_text()
    assert "RF cavities: assumed 3e-07 Pa" in text and "V1" in text
    for f in ("places.csv", "breakdown.csv", "aperture.csv", "scan.csv", "ring.png", "shares.png",
              "range.png", "map.png", "map.csv", "regions.csv", "collimators.csv"):
        assert (out / f).stat().st_size > 0
    assert read_toml(out / "input.toml")["title"] == "Invented ring"


@sad
def test_several_setups(tmp_path, capsys):
    (tmp_path / "one.sad").write_text('LINE["K1","QF"]=0.375;\n')
    (tmp_path / "two.sad").write_text('LINE["K1","QF"]=0.37;\n')
    (tmp_path / "bad.sad").write_text('LINE["K1","QF"]=3;\n')
    (tmp_path / "in.toml").write_text(f"""
[lattice]
file = "{LATTICE}"
line = "RING"
[aperture]
two_jx = 1e-5
two_jy = 1e-7
momentum = 0.01
[[pressure]]
name = "ring"
value = 1e-7
[output]
figures = false
""")
    files = [str(tmp_path / f"{k}.sad") for k in ("one", "two", "bad")]
    out = tmp_path / "out"
    assert cli.main([str(tmp_path / "in.toml"), "-o", str(out), "--setup", *files[:2]]) == 0
    assert "median" in capsys.readouterr().out and (out / "one" / "report.txt").exists()
    rows = (out / "setups.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[1].split(",")[1] != rows[2].split(",")[1]
    assert cli.main([str(tmp_path / "in.toml"), "-o", str(out), "--setup", *files]) == 1


@sad
def test_no_rf_is_reported(tmp_path):
    (tmp_path / "ring.sad").write_text(LATTICE.read_text().replace("VOLT=5e6", "VOLT=0"))
    d = _input(lattice={"file": "ring.sad", "line": "RING", "radiation": False})
    with pytest.raises(InputError, match="give momentum"):
        run(d, tmp_path)
    d["aperture"]["momentum"] = 0.01
    assert np.all(run(d, tmp_path).ring.acceptance == 0.01)


def test_input_file_of_the_example():
    d = read_input(EX / "ring.toml")
    assert d["pressure"][1]["s"] == [[370, 6]]
    assert complete(copy.deepcopy({k: v for k, v in d.items() if v})) == d


def test_gauges_from_a_logged_table(tmp_path):
    """The same pressure as from a table with one line for each gauge."""
    t = [f"2030-03-01 00:{m:02d}" for m in range(40)]
    (tmp_path / "log.csv").write_text("\n".join(
        ["time,current,V:A:P,V:B:P", *(f"{q},{0.5 if m < 20 else 1.0},{1e-8 if m < 20 else 2e-8},3e-8"
                                       for m, q in enumerate(t))]))
    (tmp_path / "at.csv").write_text("gauge,s_m\nA,10\nB,60\nC,80\n")
    (tmp_path / "m.csv").write_text("gauge,s_m,p_Pa\nA,10,2e-8\nB,60,3e-8\n")
    (tmp_path / "orbit.csv").write_text("s_m,p_CO_Pa\n0,1e-8\n50,3e-8\n99,1e-8\n")
    (tmp_path / "gauges.csv").write_text("gauge,s_m,reading_Pa\nA,10,1e-8\nB,60,1e-8\n")
    log = {"file": "log.csv", "columns": "V:(.):P", "current": [0.9, 1.1]}
    s = np.arange(0, 100, 0.5)
    for more, extra in (({}, {"places": "at.csv"}), ({"file": "orbit.csv"}, {})):
        a, b = (entry(_input(pressure=[{"name": "r", **more, "gauges": g}])["pressure"][0], s, 100.0,
                      tmp_path) for g in ("m.csv", {**log, **extra}))
        assert a.logged is None and b.logged.minutes == 20
        np.testing.assert_allclose(a.total(), b.total(), rtol=1e-6)
    with pytest.raises(InputError, match="places is missing"):
        _input(pressure=[{"name": "r", "gauges": log}])
    with pytest.raises(InputError, match="unknown entry"):
        _input(pressure=[{"name": "r", "gauges": {**log, "places": "at.csv", "unit": "A"}}])
