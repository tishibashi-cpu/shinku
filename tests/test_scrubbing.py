import csv

import numpy as np
import pytest

from shinku.kiryu import gauges as G
from shinku.kiryu import scrubbing as S
from shinku.kiryu.cli import main

BASE = 1e-8
N = 60


def made(k, dose0, opened=(), activated=()):
    """30 days with a beam of 1 A, off for 12 h every 10 days. rise = c dose^-0.8; opened gauges
    start again from 30 A h; after the first stop the activated ones are 5 times higher for 10 A h."""
    rng = np.random.default_rng(3)
    c = 2e-5 * rng.uniform(0.6, 1.6, N)
    n = 30 * 144
    t = np.datetime64("2030-01-01T00:00:00") + np.timedelta64(200 * k, "D") \
        + 600 * np.arange(n).astype("timedelta64[s]")
    cur = np.where(np.arange(n) % 1440 < 1368, 1.0, 0.0)
    d = np.cumsum(cur) / 6
    x = np.repeat((dose0 + d)[:, None], N, 1)
    x[:, list(opened)] = 30 + d[:, None]
    a = c * x ** -0.8
    late = d - d[1440]
    a[:, list(activated)] *= np.where((late > 0) & (late < 10), 5, 1)[:, None]
    p = BASE + a * cur[:, None]
    return G.readings(t, cur, {f"G{i:02d}": p[:, i] for i in range(N)}, BASE), d[-1]


@pytest.fixture(scope="module")
def tables():
    out, dose = [], 500.0
    for k in range(6):
        r, d = made(k, dose, opened=range(10, 15) if k == 4 else (),
                    activated=range(20, 50) if k == 5 else ())
        out.append(r)
        dose += d
    return out


@pytest.fixture(scope="module")
def h(tables):
    return S.history([S.period(r, f"run{k}", BASE) for k, r in enumerate(tables)], start=500.0)


def test_slope_and_factor(tables, h):
    first = [f"run{k}" for k in range(4)]
    assert h.slope(first).alpha == pytest.approx(0.8, abs=0.05)
    a = S.period(tables[0], "a", BASE, factor=3.0)
    assert a.rise == pytest.approx(3 * h.rise[0])
    assert a.total == pytest.approx(tables[0].dose()[-1])


def test_who_holds_the_mean_up(h):
    first = [f"run{k}" for k in range(4)]
    held = h.holding_up(first, ["run4"])
    assert {q[0] for q in held} == {f"G{i}" for i in range(10, 15)}
    assert h.mean()[4] > 1.5 * h.mean([q[0] for q in held])[4]
    assert h.slope([*first, "run4"], [q[0] for q in held]).alpha == pytest.approx(0.8, abs=0.05)
    with pytest.raises(ValueError, match="run9"):
        h.slope(["run9"])


def test_rises_after_a_stop(tables, h):
    assert not h.periods[0].restarts
    q, = h.periods[5].restarts
    assert set(q.names) == {f"G{i}" for i in range(20, 50)} and q.back == 1
    assert q.hours == pytest.approx(12, abs=0.2)
    assert np.median(q.after / q.before) == pytest.approx(5, rel=0.05)
    p = S.period(tables[5], "x", BASE, skip=12.0)
    assert 0.02 < p.near_stops < 0.4
    i = h.names.index("G30")
    law = h.excess([f"run{k}" for k in range(4)])[5, i]
    assert law > 0 and p.rise[i] < h.rise[5, i]


def test_one_current(tables):
    with pytest.raises(ValueError, match="no times left"):
        S.period(tables[0], "x", BASE, current=(2.0, 3.0))


def test_command(tables, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    files = []
    for k, r in enumerate(tables):
        f = tmp_path / f"{k}.csv"
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "current", *r.names])
            w.writerows([t, c, *p] for t, c, p in
                        zip(r.time[::2].astype(str), r.current[::2], r.pressure[::2]))
        files.append(f"run{k}={f}")
    out = tmp_path / "out"
    assert main(["scrubbing", *files, "--base", str(BASE), "--factor", "3", "--start", "500",
                 "--reference", "4", "--share", "0.02", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "alpha 0.8" in text and "G12" in text and "100%" in text
    assert (out / "scrubbing.png").exists()
    rows = list(csv.reader(open(out / "rise.csv")))
    assert rows[0][1] == "run0" and len(rows) == N + 2
    assert main(["scrubbing", str(tmp_path / "none.csv")]) == 1
