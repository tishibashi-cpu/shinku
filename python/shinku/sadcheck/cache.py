"""Remember check results for each SAD executable."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from ..sad import find_sad
from .checks import CHECKS, CheckResult, Status

# Bump when a check changes, so that old cached results are not reused.
CHECKS_VERSION = 4


def sad_root(gs: Path) -> Path:
    """Root of the SAD tree that holds bin/gs."""
    return gs.resolve().parent.parent


def sad_executables(gs: Path) -> list[Path]:
    """The binaries that bin/gs may run (obj/<arch>/sad1.exe, one for each architecture that was
    built), or gs itself if it is a binary; empty if they are somewhere else."""
    exes = sorted(sad_root(gs).glob("obj/*/sad1.exe"))
    if exes:
        return exes
    with open(gs, "rb") as f:
        return [] if f.read(2) == b"#!" else [gs.resolve()]


def fingerprint(gs: Path) -> str | None:
    """Version of the checks and hash of the SAD executable, of all of them if there are several:
    any new build changes it. None: only a script was found, and a new build would not show."""
    exes = sad_executables(gs)
    if not exes:
        return None
    h = hashlib.sha256()
    for exe in exes:
        with open(exe, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return f"v{CHECKS_VERSION}-{h.hexdigest()}"


def cache_path() -> Path:
    """The file with remembered results."""
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "shinku" / "sadcheck.json"


def load(key: str | None) -> list[CheckResult] | None:
    """Remembered results, or None if there are none or they are not complete: each check once,
    with a result."""
    try:
        rows = json.loads(cache_path().read_text())[key]
        out = [CheckResult(**{**d, "status": Status(d["status"])}) for d in rows]
        numbers = [float(x) for r in out for x in (r.value, r.expected_ok, r.expected_bug)]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if sorted(r.name for r in out) != sorted(CHECKS) or not all(map(math.isfinite, numbers)) \
            or any(r.status == Status.UNKNOWN for r in out):
        return None
    return out


def store(key: str, results: list[dict]) -> None:
    """Remember results."""
    path = cache_path()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[key] = results
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def resolve(sad=None) -> Path:
    """The SAD executable; as ``find_sad``."""
    return find_sad(sad)
