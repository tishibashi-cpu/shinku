"""Run a SAD script and collect the values it prints.

A script reports results with lines of the form ``RES key value [value ...]``
(``Print["RES key ", x]`` in SADScript). Everything else in SAD's output is
kept as the log. SAD folds lines of more than about 130 characters and the values behind the fold
are lost: print long lists one value at a time.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path


class SadError(RuntimeError):
    """SAD could not be found, failed, or did not report what was expected."""


@dataclass
class SadResult:
    """What ``run_sad`` gives: the values that a script printed as ``Print["RES key ", x]``, by key;
    the text of the files it wrote, by name; the output of SAD."""

    values: dict[str, list[str]] = field(default_factory=dict)
    log: str = ""
    returncode: int = 0
    files: dict[str, str] = field(default_factory=dict)

    def float(self, key: str, index: int = 0) -> float:
        """One value of a key as a number."""
        try:
            return _sad_float(self.values[key][index])
        except KeyError as exc:
            raise SadError(f"SAD did not report {key!r}\n{self.log[-2000:]}") from exc

    def floats(self, key: str) -> list[float]:
        """All values of a key as numbers."""
        if key not in self.values:
            raise SadError(f"SAD did not report {key!r}\n{self.log[-2000:]}")
        return [_sad_float(v) for v in self.values[key]]


def _sad_float(text: str) -> float:
    # SAD may print exponents as 1.2e-3 or 1.2*^-3
    return float(text.replace("*^", "e"))


def find_sad(explicit: str | os.PathLike | None = None) -> Path:
    """Locate the SAD executable (``gs``).

    Order: the argument, ``$SHINKU_SAD``, then ``gs`` on ``PATH``.
    """
    for cand in (explicit, os.environ.get("SHINKU_SAD")):
        if cand:
            p = Path(cand).expanduser().absolute()     # SAD runs in another directory
            if p.is_file() and os.access(p, os.X_OK):
                return p
            raise SadError(f"SAD executable not found or not executable: {p}")
    which = shutil.which("gs")
    if which:
        # Ghostscript is also called gs; SAD's wrapper is a shell script.
        p = Path(which).absolute()
        if p.read_bytes()[:2] == b"#!":
            return p
    raise SadError("SAD not found: set SHINKU_SAD to the path of SAD's bin/gs")


def select_line(lattice: str, line: str | None = None) -> str:
    """The text of a lattice followed by the command that selects a line.

    Files from a control room often end with a session of their own, from FFS USE=... to END, which
    calls programs of that site; SAD would stop there. With ``line``, such a session is left out,
    with everything after it: only the elements, lines and parameters in front of it count.
    A session that is not closed is kept."""
    if not line:
        return lattice + "\n"
    m = re.search(r"(?im)^[ \t]*FFS\b(?!\s*\[)", lattice)
    if m and re.search(r"(?im)^[ \t]*(END|STOP|ABORT|QUIT|EXIT)[ \t]*;", lattice[m.end():]):
        lattice = lattice[:m.start()]
    return f"{lattice}\nFFS USE={line};\n"


def _saved_path(script: str) -> Path | None:
    """The file of the saved answer to a script, in the folder ``$SHINKU_SAD_SAVED``."""
    folder = os.environ.get("SHINKU_SAD_SAVED")
    if not folder:
        return None
    asked = re.sub(r"(?m)^NPARA=\d+;$", "", script)      # processes: they do not change the answer
    return Path(folder).expanduser() / (hashlib.sha256(asked.encode()).hexdigest()[:32] + ".json.gz")


def _load(path: Path) -> SadResult:
    try:
        d = json.loads(gzip.decompress(path.read_bytes()))
        return SadResult(d["values"], d["log"], d["returncode"], d["files"])
    except (OSError, EOFError, ValueError, KeyError) as exc:
        raise SadError(f"damaged answer of SAD, delete it: {path}") from exc


def _save(path: Path, script: str, res: SadResult):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"script": script, "values": res.values, "log": res.log,
                       "returncode": res.returncode, "files": res.files})
    part = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
    part.write_bytes(gzip.compress(text.encode(), mtime=0))
    os.replace(part, path)              # complete or not there, also with several at once


def run_sad(script: str, sad: str | os.PathLike | None = None, timeout: float = 600,
            workdir: str | os.PathLike | None = None, files=(), saved: bool = True) -> SadResult:
    """Run SAD on the text of a script (lattice and commands in one file).

    files: names of files that the script writes into the folder where it runs; their text comes
    back in ``SadResult.files``, without those that SAD did not write.
    saved: with the environment variable ``SHINKU_SAD_SAVED`` = a folder, the answer of SAD is kept
    there, and the same script later gets it from there without SAD. An answer without one of
    ``files`` is not enough: SAD runs again. Not with ``workdir``."""
    asked = files = (files,) if isinstance(files, str) else tuple(files)
    store = _saved_path(script) if saved and workdir is None else None
    missing = ()
    if store and store.is_file():
        res = _load(store)
        missing = [n for n in files if n not in res.files]
        if not missing:
            res.files = {n: res.files[n] for n in files}
            return res
        files = tuple(dict.fromkeys((*files, *res.files)))      # the new answer replaces the old one
    try:
        exe = find_sad(sad)
    except SadError as exc:
        if missing:
            raise SadError(f"{exc}; and the saved answer {store} has no file "
                           f"{', '.join(missing)}") from None
        if store:
            raise SadError(f"{exc}; and no saved answer to this in {store.parent}") from None
        raise
    with tempfile.TemporaryDirectory(prefix="shinku_sad_") as tmp:
        cwd = Path(workdir) if workdir else Path(tmp)
        path = Path(tmp) / "run.sad"
        path.write_text(script)
        try:
            proc = subprocess.run([str(exe), str(path)], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, errors="replace", cwd=cwd,
                                  timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise SadError(f"SAD timed out after {timeout} s") from exc
        written = {n: (cwd / n).read_text(errors="replace") for n in files if (cwd / n).is_file()}
    log = proc.stdout + proc.stderr
    values: dict[str, list[str]] = {}
    for line in log.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "RES":
            values[parts[1]] = parts[2:]
    res = SadResult(values, log, proc.returncode, written)
    if store and not proc.returncode and all(n in written for n in asked):
        _save(store, script, res)
    res.files = {n: written[n] for n in asked if n in written}
    return res
