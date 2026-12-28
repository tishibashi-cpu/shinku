"""Run a SAD script and collect the values it prints.

A script reports results with lines of the form ``RES key value [value ...]``
(``Print["RES key ", x]`` in SADScript). Everything else in SAD's output is
kept as the log. SAD folds lines of more than about 130 characters and the values behind the fold
are lost: print long lists one value at a time.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


class SadError(RuntimeError):
    """SAD could not be found, failed, or did not report what was expected."""


@dataclass
class SadResult:
    """What ``run_sad`` gives: the values that a script printed as ``Print["RES key ", x]``, by key."""

    values: dict[str, list[str]] = field(default_factory=dict)
    log: str = ""
    returncode: int = 0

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


def run_sad(script: str, sad: str | os.PathLike | None = None,
            timeout: float = 600, workdir: str | os.PathLike | None = None) -> SadResult:
    """Run SAD on the text of a script (lattice and commands in one file)."""
    exe = find_sad(sad)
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
    log = proc.stdout + proc.stderr
    values: dict[str, list[str]] = {}
    for line in log.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "RES":
            values[parts[1]] = parts[2:]
    return SadResult(values=values, log=log, returncode=proc.returncode)
