"""Answers of SAD kept in a folder (SHINKU_SAD_SAVED). A shell script stands in for SAD."""

from pathlib import Path

import numpy as np
import pytest

from shinku.sad import SadError, find_sad, run_sad

ROOT = Path(__file__).resolve().parents[1]
try:
    REAL = find_sad()
except SadError:
    REAL = None


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """(executable that counts its runs, their number, the folder of the answers)"""
    exe, runs, folder = tmp_path / "gs", tmp_path / "runs", tmp_path / "saved"
    exe.write_text(f"""#!/bin/sh
echo x >> "{runs}"
echo "RES A 1.5 2*^-3"
echo hello > out.dat
grep -q fail "$1" && exit 3
exit 0
""")
    exe.chmod(0o755)
    monkeypatch.setenv("SHINKU_SAD", str(exe))
    monkeypatch.setenv("SHINKU_SAD_SAVED", str(folder))
    return exe, lambda: len(runs.read_text().split()), folder


def test_the_second_time_needs_no_sad(fake, monkeypatch):
    exe, runs, folder = fake
    a = run_sad("one", files=["out.dat"])
    exe.unlink()
    b = run_sad("one", files=["out.dat"])
    assert a == b and b.floats("A") == [1.5, 2e-3] and b.files == {"out.dat": "hello\n"}
    assert runs() == 1 and len(list(folder.iterdir())) == 1
    with pytest.raises(SadError, match="no saved answer"):
        run_sad("two")


def test_what_is_not_saved(fake, monkeypatch, tmp_path):
    _, runs, folder = fake
    assert run_sad("fail").returncode == 3
    assert run_sad("one", files=["out.dat", "missing"]).files == {"out.dat": "hello\n"}
    run_sad("one", saved=False)
    run_sad("one", workdir=tmp_path)
    assert runs() == 4 and not folder.exists()
    monkeypatch.delenv("SHINKU_SAD_SAVED")
    run_sad("one")
    run_sad("one")
    assert runs() == 6 and not folder.exists()


def test_number_of_processes_does_not_count(fake):
    _, runs, _ = fake
    run_sad("a\nNPARA=4;\nb")
    run_sad("a\nNPARA=16;\nb")
    assert runs() == 1
    run_sad("a\nNPARA=4;\nc")
    assert runs() == 2


def test_damaged_answer(fake):
    _, _, folder = fake
    run_sad("one")
    path = next(folder.iterdir())
    path.write_bytes(path.read_bytes()[:20])
    with pytest.raises(SadError, match="damaged"):
        run_sad("one")


@pytest.mark.skipif(REAL is None, reason="SAD not found (set SHINKU_SAD)")
def test_a_ring_without_sad(tmp_path, monkeypatch):
    import shinku

    monkeypatch.setenv("SHINKU_SAD_SAVED", str(tmp_path / "saved"))

    def ring():
        return shinku.Lattice(ROOT / "examples/toy_ring/toy_ring.sad", "RING")

    first = ring()
    size, tunes, beta = first.beam({"emit_y": 1e-11}).sigma, first.tunes, first.optics.beta
    monkeypatch.setenv("SHINKU_SAD", str(tmp_path / "gone"))
    again = ring()
    np.testing.assert_array_equal(again.table.orbit, first.table.orbit)
    np.testing.assert_array_equal(again.beam({"emit_y": 1e-11}).sigma, size)
    np.testing.assert_array_equal(again.optics.beta, beta)
    np.testing.assert_array_equal(again.tunes, tunes)
    # other emittances come from the same answer
    assert again.beam({"emit_y": 4e-11}).emittances[1] == 4e-11
    with pytest.raises(SadError, match="no saved answer"):
        shinku.Lattice(ROOT / "examples/toy_ring/toy_ring.sad", "RING", radiation=False).table
