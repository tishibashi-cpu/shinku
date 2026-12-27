"""Tests of shinku.sadcheck.

Without SAD only the analytic parts run. With SAD:
  SHINKU_SAD        any SAD: every check must decide (no 'unknown')
  SHINKU_SAD_BUGGY  a SAD without either patch (e.g. before 2026-12)
  SHINKU_SAD_FIXED  a SAD with both patches
"""

import os

import pytest

from shinku.sadcheck import Status, run_checks
from shinku.sadcheck.checks import classify
from shinku.sadcheck.fix import apply_patch, patch_file


def test_classify():
    assert classify(1.03, 1.0, 2.0, 0.1) is Status.OK
    assert classify(1.95, 1.0, 2.0, 0.1) is Status.BUG
    assert classify(1.5, 1.0, 2.0, 0.1) is Status.UNKNOWN


def test_patches_are_packaged():
    for name in ("tphrec_direction.patch", "tbende_exit_ramp.patch"):
        text = patch_file(name).read_text()
        assert "KEK Accelerator Laboratory" in text
        assert "--- a/src/" in text


def test_apply_patch_refuses_non_sad_tree(tmp_path):
    assert "not a SAD source tree" in apply_patch(tmp_path, "tbende_exit_ramp.patch")


def test_apply_patch_reports_mismatch(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "tbende.f").write_text("      end\n")
    assert "does not apply" in apply_patch(tmp_path, "tbende_exit_ramp.patch",
                                          dry_run=True)


def _statuses(sad):
    return {r.name: r.status for r in run_checks(sad=sad)}


@pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SHINKU_SAD not set")
def test_checks_decide():
    for name, status in _statuses(os.environ["SHINKU_SAD"]).items():
        assert status is not Status.UNKNOWN, name


@pytest.mark.skipif(not os.environ.get("SHINKU_SAD_BUGGY"), reason="SHINKU_SAD_BUGGY not set")
def test_buggy_sad():
    s = _statuses(os.environ["SHINKU_SAD_BUGGY"])
    assert s["tphrec_direction"] is Status.BUG
    assert s["tbende_exit_ramp"] is Status.DIFFERS


@pytest.mark.skipif(not os.environ.get("SHINKU_SAD_FIXED"), reason="SHINKU_SAD_FIXED not set")
def test_fixed_sad():
    s = _statuses(os.environ["SHINKU_SAD_FIXED"])
    assert s["tphrec_direction"] is Status.OK
    assert s["tbende_exit_ramp"] is Status.OK


def test_experimental_patch_needs_its_own_option(monkeypatch, capsys, tmp_path):
    from shinku.sadcheck import cli
    from shinku.sadcheck.checks import CheckResult

    def found_(name, patch, status=Status.BUG):
        return CheckResult(name, status, 2.0, 1.0, 2.0, "", patch=patch,
                           experimental=status is Status.DIFFERS)

    found = [found_("a", "one.patch"), found_("b", "two.patch", Status.DIFFERS),
             found_("c", "two.patch", Status.DIFFERS), found_("d", None)]
    calls = []
    monkeypatch.setattr(cli.cache, "resolve", lambda sad: tmp_path)
    monkeypatch.setattr(cli.cache, "fingerprint", lambda gs: "k")
    monkeypatch.setattr(cli, "run_checks", lambda sad, names: found)
    monkeypatch.setattr(cli, "apply_patch", lambda src, p, dry_run: calls.append(p) or p)
    args = ["--check", "tphrec_direction", "--quiet", "--fix", str(tmp_path)]
    assert cli.main(args) == 1
    assert calls == ["one.patch"]
    assert "add --experimental" in capsys.readouterr().out
    calls.clear()
    cli.main(args + ["--experimental"])
    assert calls == ["one.patch", "two.patch"]


def test_command_without_sad(tmp_path, capsys):
    from shinku.sadcheck.cli import main
    assert main(["--sad", str(tmp_path / "gs")]) == 2
    assert "SAD executable not found" in capsys.readouterr().err
