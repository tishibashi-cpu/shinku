"""Cases found by a review of 0.2.2: order of gauges, nearly proportional readings, saved answers,
remembered checks, input of the line, and light kept from another build of SAD."""

import json
from pathlib import Path

import numpy as np
import pytest

from shinku import run as run_module
from shinku.inputfile import InputError, read_input
from shinku.kagero.pressure import _around, entry, fit_gauges
from shinku.kiryu.line import Line
from shinku.research.vacuum import Gas, Observation, reconstruct
from shinku.sad import SadError, find_sad, run_sad
from shinku.sadcheck import cache, cli

EX = Path(__file__).resolve().parents[1] / "examples"
try:
    find_sad()
    HAVE_SAD = True
except SadError:
    HAVE_SAD = False
sad = pytest.mark.skipif(not HAVE_SAD, reason="SAD not found (set SHINKU_SAD)")


# ---- gauges ----

def gauges(ratio, at, **options):
    rows = [dict(gauge=str(i), p_Pa=v * 1e-7) for i, v in enumerate(ratio)]
    model = [dict(gauge=str(i), s_m=x, reading_Pa=1e-7) for i, x in enumerate(at)]
    s = np.array([0.0, 1, 5, 9, 10])
    a = fit_gauges(rows, model, **options)
    b = fit_gauges(rows[::-1], model, **options)
    np.testing.assert_allclose(a.along(s), b.along(s), rtol=1e-14)
    np.testing.assert_allclose(sorted(a.along(None, True)), sorted(b.along(None, True)))
    return a.along(s)


@pytest.mark.parametrize("smooth", [0, 2])
@pytest.mark.parametrize("at, circumference", [([0, 10, 5], 10), ([3, 3, 7], 10), ([3, 3, 7], np.inf),
                                               ([0, 10 - 1e-9, 5], 10)])
def test_gauges_at_one_place_in_any_order(at, circumference, smooth):
    gauges([1, 9, 2], at, circumference=circumference, smooth=smooth)


def test_gauges_at_one_place_are_one():
    np.testing.assert_allclose(gauges([1, 9, 2], [0, 10, 5], circumference=10),
                               [3, 3 * (2 / 3) ** 0.2, 2, 3 * (2 / 3) ** 0.2, 3])


def test_raw_gauges_at_one_place(tmp_path):
    s = np.array([0.0, 2.5, 5])
    for order in (1, -1):
        lines = ["0,1e-7", "10,3e-7", "5,4e-7"][::order]
        (tmp_path / "g.csv").write_text("\n".join(["s_m,p_Pa", *lines]) + "\n")
        r = dict(name="ring", gauges="g.csv", gases={"N2": 1}, factor=1.0, base=0.0)
        np.testing.assert_allclose(entry(r, s, 10.0, tmp_path).total(), [2e-7, 3e-7, 4e-7])


def test_interpolation_on_a_ring():
    s = np.array([0, 1, 4.999, 5.001, 9.999, 11])
    # from 0 to the whole ring with a step at 5 and another at the joint
    y = _around(s, np.array([0.0, 5, 5, 10]), np.array([1.0, 1, 2, 2]), 10.0)
    np.testing.assert_allclose(y, [1, 1, 1, 2, 2, 1])
    rng = np.random.default_rng(1)
    at, y, s = rng.uniform(-3, 7, 20), rng.random(20), rng.uniform(-20, 20, 50)
    np.testing.assert_allclose(_around(s, at, y, 10.0), np.interp(s, at, y, period=10.0))
    np.testing.assert_allclose(_around(s, 3 * at, y, 10.0), np.interp(s, 3 * at, y, period=10.0))


@pytest.mark.parametrize("value", ["inf", "-inf"])
def test_infinite_readings(value):
    good, bad = [dict(gauge="g", p_Pa=1e-7)], [dict(gauge="g", p_Pa=value)]
    model = dict(gauge="g", s_m=0)
    with pytest.raises(InputError, match="gauges: invalid p_Pa at data row 1"):
        fit_gauges(bad, [model | {"reading_Pa": 1e-7}])
    with pytest.raises(InputError, match="readings: invalid reading_Pa at data row 1"):
        fit_gauges(good, [model | {"reading_Pa": value}])


def test_missing_readings_are_still_left_out():
    rows = [dict(gauge=g, p_Pa=p) for g, p in (("a", 1e-7), ("b", "nan"))]
    fit = fit_gauges(rows, [dict(gauge=g, s_m=1, reading_Pa=1e-7) for g in "ab"])
    assert fit.names == ["a"] and fit.left == {"no reading": ["b"]}


# ---- reconstruct ----

def nearly_proportional(eps, **options):
    def observation(row):
        gas = Gas(Line([0, 1], 1).pump(1, 0), [row], [[0, 0]], [[1]])
        return Observation([gas], [sum(row)], [1])
    return reconstruct([observation([1, 1]), observation([1, 1 + eps])], [1, 1], **options)


@pytest.mark.parametrize("eps", [1e-2, 1e-6, 1e-8])
def test_covariance_of_nearly_proportional_readings(eps):
    r = nearly_proportional(eps)
    assert r.identifiable and r.rank == r.data_rank == 2
    np.testing.assert_allclose(np.diag(r.covariance), r.std**2, rtol=1e-12)
    exact = np.array([[1 + (1 + eps) ** 2, -(2 + eps)], [-(2 + eps), 2]]) / eps**2
    np.testing.assert_allclose(r.covariance, exact, rtol=1e-15 / eps * 100)
    assert r.data_condition == pytest.approx(4 / eps, rel=0.02)


def test_rank_with_and_without_a_prior():
    r = nearly_proportional(0.0)
    assert not r.identifiable and r.rank == r.data_rank == 1 and np.isinf(r.data_condition)
    assert np.isinf(r.std).all() and np.isnan(r.covariance).all()
    r = nearly_proportional(0.0, prior=1.0, prior_error=0.5)
    assert not r.identifiable and (r.rank, r.data_rank) == (2, 1)
    assert np.isinf(r.data_std).all()
    np.testing.assert_allclose(r.covariance, np.linalg.inv([[6, 2], [2, 6]]))


# ---- saved answers of SAD ----

@pytest.fixture
def program(tmp_path, monkeypatch):
    """A stand-in for SAD that writes a.txt and b.txt and counts its runs."""
    exe = tmp_path / "gs"
    exe.write_text(f"#!/bin/sh\necho RES x 1\nprintf A > a.txt\nprintf B > b.txt\n"
                   f"echo run >> {tmp_path}/runs\n")
    exe.chmod(0o755)
    monkeypatch.setenv("SHINKU_SAD", str(exe))
    monkeypatch.setenv("SHINKU_SAD_SAVED", str(tmp_path / "saved"))
    return lambda: len((tmp_path / "runs").read_text().split())


def test_saved_answer_has_the_files_asked_for(program, monkeypatch):
    assert run_sad("s").files == {} and program() == 1
    assert run_sad("s", files=(n for n in ["a.txt"])).files == {"a.txt": "A"} and program() == 2
    assert run_sad("s", files=["b.txt"]).files == {"b.txt": "B"} and program() == 3
    monkeypatch.setenv("SHINKU_SAD", "/nowhere/gs")        # all are there now, in any order
    assert run_sad("s", files=("b.txt", "a.txt")).files == {"a.txt": "A", "b.txt": "B"}
    assert run_sad("s", files="a.txt").files == {"a.txt": "A"}
    assert run_sad("s").files == {} and program() == 3
    with pytest.raises(SadError, match="has no file c.txt"):
        run_sad("s", files=("a.txt", "c.txt"))


def test_answer_without_a_file_is_not_saved(program):
    assert run_sad("s", files=("a.txt", "c.txt")).files == {"a.txt": "A"}
    assert run_sad("s", files=("a.txt", "c.txt")).files == {"a.txt": "A"} and program() == 2


# ---- shinku-sadcheck ----

def result(name, **other):
    return dict(name=name, status="ok", value=1.0, expected_ok=1.0, expected_bug=2.0,
                summary="") | other


def test_remembered_checks_must_be_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    good = [result(n) for n in cli.CHECKS]
    cache.store("k", good)
    assert [r.to_dict()["name"] for r in cache.load("k")] == list(cli.CHECKS)
    for bad in ([], good[:1], [good[0], *good], [good[0], good[0]], None, 3, ["x"], {"a": 1},
                [good[0], result(good[1]["name"], status="unknown")],
                [good[0], result(good[1]["name"], status="fine")],
                [good[0], result(good[1]["name"], value=None)],
                [good[0], {"name": good[1]["name"], "status": "ok"}]):
        cache.store("k", bad)
        assert cache.load("k") is None, bad
    for text in ("[]", "3", "{", ""):
        cache.cache_path().write_text(text)
        assert cache.load("k") is None
        cache.store("k", good)
        assert cache.load("k")


def test_sadcheck_without_sad_answers_in_json(tmp_path, capsys):
    assert cli.main(["--json", "--sad", str(tmp_path / "absent")]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["results"] == [] and "absent" in out["error"]


def test_fingerprint_sees_every_build(tmp_path):
    gs = tmp_path / "bin" / "gs"
    gs.parent.mkdir()
    gs.write_text("#!/bin/sh\n")
    assert cache.fingerprint(gs) is None        # where the binary is cannot be seen
    seen = set()
    for arch, data in (("a", b"1"), ("b", b"1"), ("b", b"2"), ("a", b"3")):
        exe = tmp_path / "obj" / arch / "sad1.exe"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(data)
        seen.add(cache.fingerprint(gs))
    assert len(seen) == 4


# ---- the line ----

@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_line_refuses_impossible_input(bad):
    line = Line([0, 1], 1).pump(1, 0)
    with pytest.raises(ValueError):
        line.source(bad, 0)
    with pytest.raises(ValueError):
        line.pump(bad, 0)
    line.gas[0] = bad
    with pytest.raises(ValueError):
        line.solve()
    with pytest.raises(ValueError):
        Line([0, 1], bad).pump(1, 0).source(1, 0).solve()
    line.gas[0], line.speed[0] = 1, bad
    with pytest.raises(ValueError):
        line.solve()
    with pytest.raises(ValueError):
        Line([0, 1], 1).source(1, (0.8, 0.2))
    with pytest.raises(ValueError):
        Line([0, np.nan, 1], 1)


# ---- light kept from an earlier run ----

@sad
def test_light_is_not_used_with_another_beam_size(tmp_path, monkeypatch):
    """Another build of SAD can give another equilibrium beam for the same lattice and orbit."""
    from shinku.kosen import beam
    d = read_input(EX / "run/ring.toml")
    d["light"]["photons"] = 2000
    d["beam"]["size"] = "equilibrium"
    folder, said = EX / "run", []
    for k in ("pressure", "gauges", "dose", "pump", "gas", "desorption"):
        d.pop(k, None)
    first = run_module.run(d, folder, tmp_path, said.append)
    assert "Shinku" in first.report() and "seed" in first.report()
    again = run_module.run(d, folder, tmp_path, said.append)
    assert "light: from the last run" in said and again.made == first.made
    real = beam.beam_sigma

    def wider(*a, **k):
        b = real(*a, **k)
        b.sigma5 = 1e4 * b.sigma5
        return b
    monkeypatch.setattr(beam, "beam_sigma", wider)
    said.clear()
    other = run_module.run(d, folder, tmp_path, said.append)
    assert "light: from the last run" not in said
    assert not np.array_equal(other.direct.power, first.direct.power)
