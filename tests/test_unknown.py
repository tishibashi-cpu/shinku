import json
import math

from shinku.sadcheck import cli
from shinku.sadcheck.checks import CheckResult, Status


def test_unknown_is_not_success(monkeypatch, capsys, tmp_path):
    def simulate(sad, names):
        return [CheckResult("probe", Status.UNKNOWN, math.nan, 1.0, 2.0, "")]

    monkeypatch.setattr(cli.cache, "resolve", lambda sad: tmp_path)
    monkeypatch.setattr(cli.cache, "fingerprint", lambda gs: "test")
    monkeypatch.setattr(cli, "run_checks", simulate)
    assert cli.main(["--no-cache", "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["results"][0]["value"] is None
    assert cli.main(["--no-cache", "--fix", "--dry-run"]) == 2
    out = capsys.readouterr()
    assert "nothing to fix" not in out.out and "no patch was applied" in out.err
