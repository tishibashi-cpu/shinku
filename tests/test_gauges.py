import csv

import numpy as np
import pytest

from shinku.kiryu import gauges as G
from shinku.kiryu.cli import main

LIMIT = 1e-8


@pytest.fixture(scope="module")
def made():
    """40 days, a beam of 0.5 to 1.5 A that is lost once a day; P = 2e-9 + a I + b I^4."""
    rng = np.random.default_rng(5)
    n = 40 * 288
    t = np.datetime64("2030-01-01T00:00:00") + 300 * np.arange(n).astype("timedelta64[s]")
    day, k = np.arange(n) // 288, np.arange(n) % 288
    cur = np.where(k < 240, np.array([0.5, 0.9, 1.2, 1.5])[k // 60 % 4], 0.0)
    cur = np.where(k == 0, 0.2, cur)
    a = 5e-8 * rng.uniform(0.7, 1.4, 12)
    p = 2e-9 + a * cur[:, None] + 4e-9 * cur[:, None] ** 4
    p *= np.exp(0.01 * rng.standard_normal(p.shape))
    p[:, 3] = np.maximum(p[:, 3] * 0.05, LIMIT)              # at its limit
    p[(day >= 20) & (day < 29), 5] *= 4                     # a hot spot for nine days
    names = [f"G{i:02d}" for i in range(12)]
    return t, cur, {m: p[:, i] for i, m in enumerate(names)}, a


@pytest.fixture(scope="module")
def r(made):
    t, cur, p, _ = made
    return G.readings(t, cur, p, LIMIT)


def test_steps_and_gaps(made):
    t, cur, p, _ = made
    keep = np.ones(len(t), bool)
    keep[100:110] = False
    order = np.random.default_rng(1).permutation(np.nonzero(keep)[0])
    r = G.readings(t[order], cur[order], {k: v[order] for k, v in p.items()})
    assert r.step == 5 and len(r.time) == len(t)
    assert np.isnan(r.current[100:110]).all() and r.current[110] == cur[110]
    assert r.dose()[-1] == pytest.approx(np.sum(cur[keep]) / 12)


def test_falls(made, r):
    f = G.beam_losses(r)
    assert len(f.time) == 40 and np.allclose(f.current, 1.5)
    want = made[3] + 4e-9 * 1.5**3
    ok = np.arange(12) != 5
    low = np.arange(12) == 3
    assert f.median()[ok & ~low] == pytest.approx(want[ok & ~low], rel=0.02)


def test_split(r):
    c = G.clear_of_limit(r)
    assert "G03" not in c and len(c) == 11
    q = G.split_current(r.select([n for n in c if n != "G05"]))
    assert q.heat(1.5) == pytest.approx(4e-9 * 1.5**4, rel=0.05)


def test_unusual_finds_the_place_and_the_days(r):
    q = G.unusual(r)
    assert [x.name for x in q] == ["G05"]
    assert q[0].factor == pytest.approx(4, rel=0.05)
    assert abs((q[0].start - np.datetime64("2030-01-21")) / np.timedelta64(1, "D")) <= 3
    assert abs((q[0].end - np.datetime64("2030-01-30")) / np.timedelta64(1, "D")) <= 3


def test_scrubbing_and_the_way_back():
    d = np.array([100, 300, 1000, 5000.0])
    q = G.fit_scrubbing(d, 2e-6 * d**-0.7)
    assert q.alpha == pytest.approx(0.7) and q.scatter < 1e-9
    assert q.dose_of(q(800)) == pytest.approx(800)


def test_compare():
    calc = {f"D{i % 3}_{i}": float(1 + i) for i in range(30)}
    meas = {k: 2.5 * v for k, v in calc.items()} | {"other": 1.0}
    meas["D0_3"] *= 8
    c = G.compare(meas, calc)
    assert c.scale == pytest.approx(2.5) and len(c.names) == 30
    assert c.within(2) == pytest.approx(29 / 30)
    assert c.by_group(lambda n: n[:2]) == pytest.approx({"D0": 1, "D1": 1, "D2": 1})
    assert G.compare(meas, calc, ["D0_3"]).within(1.01) == 1


def test_vary():
    x = G.vary(lambda a, b, c: {"y": a * b}, {"a": (0.5, 2), "b": ("even", 1, 3), "c": [1, 2]}, 2000)
    assert np.median(x["a"]) == pytest.approx(1, rel=0.1) and set(x["c"]) == {1, 2}
    assert np.allclose(x["y"], x["a"] * x["b"])


def test_command(made, r, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    t, cur, p, _ = made
    with open(tmp_path / "t.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "mA", *(f"V:{k}:P" for k in p)])
        w.writerows(zip(t, 1e3 * cur, *p.values()))
    (tmp_path / "calc.csv").write_text("gauge,reading_Pa\n" + "\n".join(f"{k},1e-7" for k in p) + "\n")
    a = [str(tmp_path / "t.csv"), "--limit", "1e-8", "--current", "mA", "--current-unit", "mA",
         "--columns", r"V:(\w+):P", "--compare", str(tmp_path / "calc.csv"), "-o", str(tmp_path / "o")]
    assert main(["gauges", *a]) == 0
    out = capsys.readouterr().out
    assert "G05" in out and "40 beam losses" in out
    for f in ("report.txt", "gauges.csv", "unusual.png", "comparison.png"):
        assert (tmp_path / "o" / f).stat().st_size > 0
    assert main(["gauges", a[0], "--current", "mA", "--columns", "nothing"]) == 1
    assert "no column" in capsys.readouterr().err


# ---- one reading for each gauge, from a logged table ----

@pytest.fixture(scope="module")
def logged(tmp_path_factory):
    """Two days at 0.5 A and one at 1 A; B rises within a day, C shows nothing."""
    folder = tmp_path_factory.mktemp("logged")
    t = np.datetime64("2030-03-01T00:00", "s") + np.timedelta64(60, "s") * np.arange(3 * 1440)
    day = np.arange(len(t)) // 1440
    current = np.where(day == 2, 1000.0, 500.0)
    p = {"A": 1e-8 * (1 + current / 500), "B": 1e-8 * (1 + np.arange(len(t)) % 1440 / 1440),
         "C": np.zeros(len(t))}
    head = "time,current," + ",".join(f"VAC:{g}:PRES" for g in p) + ",OTHER"
    rows = [f"{str(a).replace('T', ' ')},{i},{','.join(f'{v[k]:.8g}' for v in p.values())},7"
            for k, (a, i) in enumerate(zip(t, current))]
    (folder / "log.csv").write_text("\n".join([head, *rows]))
    return folder


def row(**more):
    return {"file": "log.csv", "columns": r"VAC:(\w+):PRES", "current_unit": "mA",
            "current": [0.49, 0.51], **more}


def test_reading_at_a_current(logged, tmp_path):
    q = G.read_series(row(), logged)
    assert q.names == ["A", "B"] and q.minutes == 2 * 1440 and q.days == 2
    assert q.pressure == pytest.approx([2e-8, 1.5e-8], rel=1e-3)
    assert q.low[1] == pytest.approx(1.16e-8, rel=1e-2) and q.steady > 0.99
    assert G.read_series(row(leave_out=["A", "C"]), logged).names == ["B"]
    assert "B x 1.2" in "\n".join(q.text())
    q.write(tmp_path / "m.csv")
    assert (tmp_path / "m.csv").read_text().splitlines()[0].startswith("gauge,p_Pa")
    # a day counts to its end; dates may be written without quotes
    from datetime import date
    q = G.read_series(row(period=["2030-03-02", date(2030, 3, 2)]), logged)
    assert q.minutes == 1440 and str(q.first)[:10] == "2030-03-02"
    q = G.read_series(row(period=["2030-03-01 06:00", "2030-03-01 08:00"]), logged)
    assert q.minutes == 120 and q.pressure[1] == pytest.approx(1e-8 * (1 + 7 / 24), rel=1e-3)
    # the current had just changed when the third day began
    q = G.read_series(row(current=[0.9, 1.1], steady=True), logged)
    assert q.minutes == 1440 - 9 and q.pressure[0] == pytest.approx(3e-8, rel=1e-3)


def test_same_from_parquet(logged):
    pytest.importorskip("pyarrow")
    from pyarrow import csv as text
    from pyarrow import parquet
    parquet.write_table(text.read_csv(logged / "log.csv"), logged / "log.parquet")
    a, b = (G.read_series(row(file=f, period=["2030-03-01", "2030-03-02"]), logged)
            for f in ("log.csv", "log.parquet"))
    np.testing.assert_allclose(a.pressure, b.pressure, rtol=1e-6)


@pytest.mark.parametrize("more, text", [
    ({"current": [2.0, 3.0]}, "highest current is 1 A"),
    ({"period": ["2031-01-01", "2031-01-02"]}, "it has 2030-03-01"),
    ({"columns": "X(.*)"}, "no column of a gauge"),
    ({"current_column": "I"}, "no column 'I'"),
    ({"file": "none.csv"}, "cannot read"), ({"leave_out": ["Z"]}, "no gauge Z"),
])
def test_series_that_fail(logged, more, text):
    from shinku.inputfile import InputError
    with pytest.raises(InputError, match=text):
        G.read_series(row(**more), logged)


@pytest.mark.parametrize("more, text", [
    ({"current": 0.5}, "two numbers"), ({"current": None}, "needs current"),
    ({"period": ["2030-03-02", "2030-03-01"]}, "earlier"), ({"period": ["March", "April"]}, "dates"),
    ({"columns": "("}, "columns"), ({"current_unit": "kA"}, "mA"), ({"steady": 1}, "steady"),
    ({"leave_out": "A"}, "list of names"),
])
def test_series_written_wrong(more, text):
    from shinku.inputfile import InputError
    q = {k: v for k, v in row(**more).items() if v is not None}
    with pytest.raises(InputError, match=text):
        G.check_series(q, "[measured]")


def test_other_beam(logged):
    """The other beam is there for the first day, and gone from 06:00 of the second one."""
    # a few seconds off
    t = np.datetime64("2030-03-01T00:00:07", "s") + np.arange(2 * 1440) * np.timedelta64(60, "s")
    k = np.arange(len(t))
    i = np.where(k < 1440 + 360, 900.0, -0.03)
    order = np.random.default_rng(1).permutation(len(t))
    (logged / "other.csv").write_text("\n".join(
        ["time,I", *(f"{str(t[n]).replace('T', ' ')},{i[n]}" for n in order)]))
    other = {"file": "other.csv", "current_column": "I", "current_unit": "mA"}
    q = G.read_series(row(other={**other, "current": [0, 0.01]}), logged)
    assert q.minutes == 1080 and str(q.first) == "2030-03-02T06:00:00" and q.days == 1
    assert "other beam: median 0 A" in "\n".join(q.text())
    q = G.read_series(row(other={**other, "current": [0, 0.01], "wait": 30}), logged)
    assert q.minutes == 1050 and str(q.first) == "2030-03-02T06:30:00"
    q = G.read_series(row(other={**other, "current": [0.8, 1.0]}), logged)
    assert q.minutes == 1800 and q.other[1] == pytest.approx(0.9)
    # only told, nothing left out
    q = G.read_series(row(other=other), logged)
    assert q.minutes == 2880 and q.other[1] == pytest.approx(0.9)
    # a column of the same table
    q = G.read_series(row(other={"current_column": "OTHER", "current": [6, 8]}), logged)
    assert q.minutes == 2880 and q.names == ["A", "B"]


@pytest.mark.parametrize("other, text", [
    ({"file": "log.csv", "current_unit": "mA", "current": [2, 3]}, "never at 2 to 3 A"),
    ({"file": "none.csv"}, "cannot read .*none"), ({"current_column": "X"}, "no column 'X'"),
])
def test_other_beam_that_fails(logged, other, text):
    from shinku.inputfile import InputError
    with pytest.raises(InputError, match=text):
        G.read_series(row(other=other), logged)


@pytest.mark.parametrize("other, text", [
    ("b.csv", "a table"), ({"current": [0, 1]}, "current_column"),
    ({"file": "b", "unit": "A"}, "unknown entry"),
    ({"file": "b", "current": [1, 0]}, "smaller"), ({"file": "b", "wait": 5}, "goes with current"),
])
def test_other_beam_written_wrong(other, text):
    from shinku.inputfile import InputError
    with pytest.raises(InputError, match=text):
        G.check_series(row(other=other), "[measured]")
