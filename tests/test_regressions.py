"""Numerical boundaries and interrupted cache writes."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from shinku import run as run_module
from shinku.inputfile import InputError
from shinku.kagero.pressure import fit_gauges
from shinku.kiryu.gauges import readings
from shinku.kiryu.line import Line
from shinku.kiryu.scrubbing import since_stop
from shinku.kosen.cooling import Piece, Section, pressure_drop, split_flow
from shinku.kosen.scene import HoleArray
from shinku.sad import SadError, SadResult, tunes
from test_kagero import _case, _input


def test_scan_operating_pressure():
    for base, target in [(5e-8, 3e-7), (0, 4e-7), (2e-7, 2e-7)]:
        row = dict(name="ring", current=1., value=1e-7, base=base, factor=2., scan=[target])
        r = _case(_input(beam=dict(current=2.), pressure=[row]))
        assert r.entries[0].total() == pytest.approx(target)
        assert r.scan(r.entries[0])[0][1] == pytest.approx(r.lifetime)


@pytest.mark.parametrize("s,p", [("0", "-1e-7"), ("0", "nan"), ("0", "inf"), ("nan", "1e-7"),
                                 ("0", "0")])
def test_pressure_table(tmp_path, s, p):
    path = tmp_path / "pressures.csv"
    path.write_text(f"s_m,p_N2_Pa\n{s},{p}\n50,{p}\n100,{p}\n")
    with pytest.raises(InputError, match="data row 1|zero everywhere"):
        _case(_input(pressure=[dict(name="ring", file=str(path))]))


def test_pressure_with_zero_in_one_cell(tmp_path):
    path = tmp_path / "pressures.csv"
    path.write_text("s_m,p_N2_Pa\n0,0\n50,1e-7\n100,0\n")
    assert _case(_input(pressure=[dict(name="ring", file=str(path))])).lifetime > 0


@pytest.mark.parametrize("total", [1.8, 2., 2.2])
def test_branch_balance(total):
    branches = [[Piece(Section.round(.01), length)] for length in (1., 2.)]
    q, dp = split_flow(total, branches)
    assert q.sum() == pytest.approx(total)
    for f, b in zip(q, branches):
        assert pressure_drop(f, b) == pytest.approx(dp, rel=1e-8)


def test_stop_threshold():
    a = readings(60 * np.arange(8), [1, 1, 0, 1, 0, 0, 1, 1], {"a": [1] * 8})
    assert since_stop(a, hours=2/60)[1].tolist() == [0, 6]
    assert since_stop(a, hours=1/60)[1].tolist() == [0, 3, 6]
    assert since_stop(a, hours=3/60)[1].tolist() == [0]
    with pytest.raises(ValueError, match="distinct"):
        readings([0, 1], [1, 1], {"a": [1, 1]}, step=1)


def test_line_endpoints():
    def solution(ring, x):
        return Line([0, 1, 2, 3], 1, ring=ring).pump(1, 0).source(1, x).solve()
    np.testing.assert_allclose(solution(True, 0), solution(True, 3))
    assert not np.allclose(solution(False, 0), solution(False, 3))


def test_linear_gauges():
    m = [dict(gauge=str(i), p_Pa=2.) for i in range(2)]
    c = [dict(gauge=str(i), s_m=i-1, reading_Pa=1.) for i in range(2)]
    for w in (0, 1):
        fit = fit_gauges(m, c, smooth=w)
        np.testing.assert_allclose(fit.along([-1., -.5, 2.]), 2.)


def test_circle_integer_angles():
    hole = HoleArray("circle", 0, 0, 1, 1, 1, 1, .1)
    np.testing.assert_allclose(np.linalg.norm(hole.boundary(np.array([0, 1])), axis=1), .1)


def test_cache_recovery(tmp_path, monkeypatch):
    path = tmp_path / "light.npz"
    q = SimpleNamespace(n_photons=2, **{c: np.ones(2) for c in run_module.COLUMNS})
    r = SimpleNamespace(sources=None, table=None, input={"light": {"e_min": 0.}})
    run_module._save_light(path, "a", [q]*3)
    plain = tmp_path / "plain"
    plain.touch()
    assert os.stat(path).st_mode == os.stat(plain).st_mode     # others can read it as any file
    plain.unlink()
    assert run_module._saved(path, "a")
    assert len(run_module._load_light(path, "a", r)) == 3
    data = path.read_bytes()

    def interrupt(file, **kw):
        file.write(b"incomplete")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(np, "savez", interrupt)
        with pytest.raises(OSError):
            run_module._save_light(path, "b", [q]*3)
    assert path.read_bytes() == data
    assert list(tmp_path.iterdir()) == [path]
    for truncated in (True, False):
        if truncated:
            path.write_bytes(data[:-20])
        else:
            np.savez(path, key="a")
        assert not run_module._saved(path, "a")
        with pytest.warns(UserWarning, match="recalculating"):
            assert run_module._load_light(path, "a", r) is None


@pytest.mark.parametrize("log", ["*****qcod---> Closed orbit not found  1", " Vertical Unstable.",
                                 "*****qcod---> Overflow & closed orbit not found  1"])
def test_invalid_orbit_is_not_a_tune(monkeypatch, log):
    replies = iter([SadResult({"k0": ["1"], "k1": ["1"]}),
                    SadResult({"r0x0": ["0"], "r0x1": ["0"]}, log)])
    monkeypatch.setattr(tunes, "run_sad", lambda *a, **kw: next(replies))
    with pytest.raises(SadError, match="invalid tune response"):
        tunes.match_tunes("", "RING", ["QF", "QD"], 0., 0.)
