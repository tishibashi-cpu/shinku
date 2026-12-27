"""Remember check results for each SAD executable."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..sad import find_sad

# Bump when a check changes, so that old cached results are not reused.
CHECKS_VERSION = 4


def sad_root(gs: Path) -> Path:
    """Root of the SAD tree that holds bin/gs."""
    return gs.resolve().parent.parent


def sad_executable(gs: Path) -> Path:
    """The binary that bin/gs runs (obj/<arch>/sad1.exe), or gs itself."""
    exes = sorted(sad_root(gs).glob("obj/*/sad1.exe"))
    return exes[0] if len(exes) == 1 else gs.resolve()


def fingerprint(gs: Path) -> str:
    """Version of the checks and hash of the SAD executable."""
    h = hashlib.sha256()
    with open(sad_executable(gs), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return f"v{CHECKS_VERSION}-{h.hexdigest()}"


def cache_path() -> Path:
    """The file with remembered results."""
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "shinku" / "sadcheck.json"


def load(key: str) -> list[dict] | None:
    """Remembered results, or None."""
    try:
        return json.loads(cache_path().read_text()).get(key)
    except (OSError, ValueError):
        return None


def store(key: str, results: list[dict]) -> None:
    """Remember results."""
    path = cache_path()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    data[key] = results
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def resolve(sad=None) -> Path:
    """The SAD executable; as ``find_sad``."""
    return find_sad(sad)
