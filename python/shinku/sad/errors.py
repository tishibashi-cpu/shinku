"""``shinku-errors errors.toml``: random magnet errors of a chosen size (docs/errors.md).

Draws alignment, roll and strength errors, scales them until the beta beat and the vertical
emittance are those asked for, sets the tunes back with chosen quadrupoles, and writes one file of
FFS commands for each seed. The files name every magnet, so they give the same errors in any run of
SAD, also after elements have been inserted.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from ..inputfile import EACH, NEED, InputError, _filled, _number, _pair, only, read_toml
from .export import ElementTable, export_lattice, with_errors
from .runner import SadError, run_sad, select_line

TABLES = {
    "lattice": {"file": NEED, "line": EACH, "setup": EACH},
    "target": {"beat": EACH, "emittance_y": EACH, "tolerance": 0.05},
    "trim": {"elements": NEED, "tolerance": 2e-4},
    "output": {"folder": EACH, "workers": 2},
}
ERROR = {"elements": NEED, "dx": 0.0, "dy": 0.0, "roll": 0.0, "k1": 0.0, "without": EACH}
COMMAND = {"dx": "DELX", "dy": "DELY", "roll": "DTHETA", "k1": "DK"}
QUADS = ("QUAD", "MULT")                        # DK changes K1 of these
MAGNETS = ("BEND", "QUAD", "SEXT", "OCT", "DECA", "DODECA", "MULT")
FLAT, SKEW = ("dx", "k1"), ("dy", "roll")       # scaled for the beat, for the vertical emittance

_SCRIPT = """
{setup}
CELL; RAD; RADCOD; CALC6D; CALC;
r=Emittance[];
f=OpenWrite["{out}"];
num[x_]:=If[RealQ[x],ToString[x,CForm],"nan"];
WriteString[f,StringJoin@@((" "//num[#])&/@(Emittances/.r)),"\\n"];
NOCALC6D; NORAD; CALC;
WriteString[f," ",num[Twiss["NX","$$$"]/2/Pi]," ",num[Twiss["NY","$$$"]/2/Pi],"\\n"];
Scan[Function[{{p}},WriteString[f,StringJoin@@((" "//num[Twiss[#,p]])&/@
  {{"BX","BY","EX","EY","DX","DY"}}),"\\n"]],Range[LINE["LENGTH"]]];
Close[f];
abort;
"""


@dataclass
class Linear:
    """Emittances [m], tunes, and beta_x, beta_y, eta_x, eta_y, x, y at every element."""

    emittance: np.ndarray
    tunes: np.ndarray
    along: np.ndarray


def linear_optics(lattice: str, line=None, setup="", sad=None, timeout: float = 600) -> Linear:
    """One run of SAD: emittances with radiation, tunes and optics without. The lattice must select
    the line itself when ``line`` is not given."""
    with tempfile.TemporaryDirectory(prefix="shinku_errors_") as tmp:
        out = Path(tmp) / "optics.dat"
        head = select_line(lattice, line) + with_errors(setup)
        res = run_sad(_SCRIPT.format(setup=head, out=out), sad, timeout)
        rows = [[float(v.replace("*^", "e")) for v in q.split()]
                for q in out.read_text().splitlines()] if out.exists() else []
    if len(rows) < 3 or not all(np.all(np.isfinite(q)) for q in rows):
        raise SadError("SAD found no stable optics\n" + res.log[-2000:])
    return Linear(np.array(rows[0]), np.array(rows[1]), np.array(rows[2:]))


def components(table: ElementTable) -> list:
    """The name of each position as SAD tells repeated elements apart: Q.1, Q.2, ..."""
    n, k, out = Counter(table.name), Counter(), []
    for name in table.name:
        k[name] += 1
        out.append(f"{name}.{k[name]}" if n[name] > 1 else name)
    return out


def _match(name, patterns):
    return any(fnmatchcase(name, p) for p in patterns)


def draw(table: ElementTable, groups, seed, cut=3.0) -> dict:
    """{(component, key): error}, normal with the rms of the groups and nothing beyond ``cut`` rms.
    groups: rows of [[error]]; a later group takes the magnets that it names from an earlier one.
    Pieces of the same magnet, in a row with nothing of any length between them, are named by the
    first one, as in SAD's error commands."""
    rng = np.random.default_rng(seed)
    names, end = components(table), float(table.s[-1])
    out, last = {}, None
    for i in range(len(table.s) - 1):
        if table.s[i + 1] - table.s[i] < 1e-9:
            continue
        if table.name[i] == last or table.type[i] not in MAGNETS:
            last = table.name[i]
            continue
        last = table.name[i]
        g = rng.standard_normal(4)          # for every magnet: a group changes no other
        while np.any(np.abs(g) > cut):
            g = np.where(np.abs(g) > cut, rng.standard_normal(4), g)
        row = next((r for r in reversed(groups) if _match(table.name[i], r["elements"])), None)
        if row is None or any((table.s[i] - a) % end <= (b - a) % end
                              for a, b in row.get("without", [])):
            continue
        for x, k in zip(g, ("dx", "dy", "roll", "k1")):
            if row[k] and (k != "k1" or table.type[i] in QUADS and table.param["K1"][i]):
                out[names[i], k] = float(row[k] * x)
    return out


def commands(errors, trim=None) -> str:
    """FFS commands. trim: {component: relative change of K1}.

    SAD's error commands are used, because ``LINE["DX","Q.3"]=...`` does not last for elements that
    occur more than once: the next CALC gives all of them the value of the first."""
    k1 = dict(trim or {})
    out = []
    for (n, k), v in errors.items():
        if k == "k1":
            k1[n] = (1 + k1.get(n, 0.0)) * (1 + v) - 1
        elif v:
            out.append(f"{COMMAND[k]} ADD UNIFORM {v:.10g} {n};")
    out += [f"DK ADD UNIFORM {v:.10g} {n};" for n, v in k1.items() if v]
    return "\n".join(out) + "\n"


@dataclass
class ErrorSet:
    """Errors of one seed with what they do to the ring."""

    seed: int
    setup: str                  # the FFS commands
    optics: Linear
    beat: np.ndarray            # rms of beta / beta without errors - 1, x and y
    scale: tuple                # on dx and k1, on dy and roll
    trim: np.ndarray            # relative change of the focusing and the defocusing quadrupoles
    runs: int
    good: bool                  # all targets reached


def _reach(past, goal):
    """The scale that adds ``goal`` to the emittance: a v + b v^2 through the last results (a: the
    errors add to dispersion and coupling that are there already)."""
    v, y = np.array(past[-2:]).T
    if len(v) == 2 and abs(v[0] / v[1] - 1) > 1e-3:
        a, b = np.linalg.solve(np.stack([v, v * v], 1), y)
        if b > 0:
            return (-a + math.sqrt(a * a + 4 * b * goal)) / (2 * b)
    return v[-1] * math.sqrt(goal / max(y[-1], 0.01 * goal))


class Ring:
    """The ring without errors, and error sets for it."""

    def __init__(self, lattice, line=None, setup="", trim=(), sad=None):
        self.lattice, self.line, self.setup, self.sad = lattice, line, setup, sad
        self.table = export_lattice(lattice, line, sad=sad, setup=setup)
        self.bare = self.run("")
        t = self.table
        self.length = np.diff(np.r_[t.s, t.s[-1]])
        k = t.param["K1"] * np.cos(2 * t.param["ROTATE"])
        names = components(t)
        thick = [i for i in range(len(t.s)) if self.length[i] > 1e-9]
        first = [i for h, i in zip([None, *thick], thick) if h is None or t.name[h] != t.name[i]]
        self.quads = [[names[i] for i in first if f * k[i] > 0 and t.type[i] in QUADS
                       and _match(t.name[i], trim)] for f in (1, -1)]
        if trim:
            if not all(self.quads):
                raise ValueError("the quadrupoles that set the tunes must include focusing and "
                                 "defocusing ones")
            h = 1e-4
            j = [(self.run(commands({}, self._trim(x))).tunes - self.bare.tunes) / h
                 for x in ((h, 0), (0, h))]
            self.response = np.array(j).T

    def run(self, extra) -> Linear:
        """Linear optics after the FFS commands ``extra``."""
        return linear_optics(self.lattice, self.line, self.setup + "\n" + extra, self.sad)

    def _trim(self, x):
        return {n: v for q, v in zip(self.quads, x) if v for n in q}

    def beat(self, o: Linear) -> np.ndarray:
        """rms of the beta beat along the ring, for both planes."""
        d = o.along[:, :2] / self.bare.along[:, :2] - 1
        return np.sqrt(self.length @ d**2 / self.length.sum())

    @staticmethod
    def _near(b, o, beat, emittance_y, tolerance):
        """Beat and square root of the emittance within the tolerance."""
        return (beat is None or abs(np.sqrt(np.mean(b**2)) / beat - 1) < tolerance) and (
            emittance_y is None
            or abs(np.sqrt(max(o.emittance[1], 0) / emittance_y) - 1) < tolerance)

    def errors(self, groups, seed, beat=None, emittance_y=None, tolerance=0.05,
               tune_tolerance=2e-4, most=20) -> ErrorSet:
        """One set of errors. beat: rms over the ring and both planes; emittance_y: of mode 2 [m],
        all of it. Without a target the errors keep the size of the groups."""
        base = self.bare.emittance[1]
        if emittance_y is not None and emittance_y <= base:
            raise ValueError(f"emittance_y: the ring without errors already has {base:.3g} m")
        e = draw(self.table, groups, seed)
        for target, keys, name in ((beat, FLAT, "dx or k1"), (emittance_y, SKEW, "dy or roll")):
            if target is not None and not any(k in keys for _, k in e):
                raise ValueError(f"a target needs errors that change it: {name}")
        f, x, best, past = np.ones(2), np.zeros(2), None, []
        for n in range(1, most + 1):
            now = {(m, k): v * f[0 if k in FLAT else 1] for (m, k), v in e.items()}
            text = commands(now, self._trim(x))
            try:
                o = self.run(text)
            except SadError:
                if best is None and beat is None and emittance_y is None:
                    raise
                f, x = 0.5 * f, np.zeros(2)     # too large: no closed orbit or no stable optics
                continue
            b = self.beat(o)
            off = self.bare.tunes - o.tunes
            g = np.ones(2)
            if beat is not None:
                g[0] = beat / max(np.sqrt(np.mean(b**2)), 1e-9)
            if emittance_y is not None:
                past.append((f[1], o.emittance[1] - base))
                g[1] = _reach(past, emittance_y - base) / f[1]
            good = self._near(b, o, beat, emittance_y, tolerance) and not (
                self.quads[0] and np.abs(off).max() > tune_tolerance)
            best = ErrorSet(seed, text, o, b, tuple(f), x, n, bool(good))
            if good:
                break
            f = f * np.clip(g, 0.1, 10)
            if self.quads[0]:
                x = x + np.linalg.solve(self.response, off)
        if best is None:
            raise SadError(f"seed {seed}: no stable optics with these errors, also when reduced")
        best.setup = (self.setup.rstrip() + "\n" if self.setup.strip() else "") + best.setup
        return best


def complete(data) -> dict:
    """The input with all defaults filled in; raises ``InputError``."""
    only(data, {"title", "seeds", "error", *TABLES}, "file")
    out = {"title": str(data.get("title", "Magnet errors")), "seeds": data.get("seeds", [1])}
    if "lattice" not in data:
        raise InputError("[lattice] is missing")
    for k, spec in TABLES.items():
        if k != "trim" or k in data:
            out[k] = _filled(data.get(k, {}), spec, f"[{k}]", k)
    q = out["seeds"]
    if not isinstance(q, list) or not q or not all(type(v) is int and v >= 0 for v in q) \
            or len(set(q)) < len(q):
        raise InputError("seeds is a list of different whole numbers")
    rows = data.get("error", [])
    if not isinstance(rows, list) or not rows:
        raise InputError("[[error]] is missing")
    out["error"] = [_filled(r, ERROR, f"[[error]] number {i + 1}", "error")
                    for i, r in enumerate(rows)]
    for r in [*out["error"], *([out["trim"]] if "trim" in out else [])]:
        if isinstance(r["elements"], str):
            r["elements"] = [r["elements"]]
        if not r["elements"] or not all(isinstance(v, str) for v in r["elements"]):
            raise InputError('elements is a name or a list of names, like ["QF*", "QD*"]')
    for i, r in enumerate(out["error"]):
        where = f"[[error]] number {i + 1}"
        if any(r[k] < 0 for k in (*FLAT, *SKEW)) or not any(r[k] for k in (*FLAT, *SKEW)):
            raise InputError(f"{where}: give an rms above 0 for dx, dy, roll or k1")
        if "without" in r:
            w = r["without"]
            r["without"] = w = w if w and isinstance(w, list) and isinstance(w[0], list) else [w]
            for v in w:
                _pair(v, f"{where} without", up=False)
    for t, k in (("target", "beat"), ("target", "emittance_y"), ("target", "tolerance"),
                 ("trim", "tolerance"), ("output", "workers")):
        v = out.get(t, {}).get(k, 1)
        if not (_number(v) and v > 0):
            raise InputError(f"[{t}]: {k} is a number above 0")
    return out


HEAD = ["seed", "file", "targets_reached", "beat_x", "beat_y", "emittance_1_m", "emittance_2_m",
        "tune_1", "tune_2", "eta_y_rms_m", "orbit_x_rms_m", "orbit_y_rms_m", "scale_dx_k1",
        "scale_dy_roll", "trim_focusing", "trim_defocusing", "sad_runs"]


def run(d, folder=".", out=None, say=None) -> list:
    """All seeds of the input d (``complete``); files into ``out`` if given."""
    say = say or (lambda text: None)
    folder = Path(folder)

    def read(name):
        if not (folder / name).exists():
            raise InputError(f"cannot find {folder / name}")
        return (folder / name).read_text(encoding="utf-8", errors="replace")

    q, t = d["lattice"], d["target"]
    say("ring without errors (SAD)")
    ring = Ring(read(q["file"]), q.get("line"), read(q["setup"]) if "setup" in q else "",
                d.get("trim", {}).get("elements", ()))

    def one(seed):
        r = ring.errors(d["error"], seed, t.get("beat"), t.get("emittance_y"), t["tolerance"],
                        d.get("trim", {}).get("tolerance", 2e-4))
        say(f"seed {seed}: beta beat {100 * r.beat[0]:.2g} % and {100 * r.beat[1]:.2g} %, "
            f"emittance of mode 2 {r.optics.emittance[1]:.3g} m, tunes {r.optics.tunes[0]:.4f} "
            f"{r.optics.tunes[1]:.4f}" + ("" if r.good else "; TARGETS NOT REACHED"))
        return r

    with ThreadPoolExecutor(int(d["output"]["workers"])) as pool:
        sets = list(pool.map(one, d["seeds"]))
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "errors.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(HEAD)
            for r in sets:
                name = f"errors_{r.seed}.sad"
                (out / name).write_text(f"! {d['title'].splitlines()[0]}, seed {r.seed}, written by"
                                        f" shinku-errors\n{r.setup}", encoding="utf-8")
                y = np.sqrt(ring.length @ (r.optics.along - ring.bare.along)[:, 3:]**2
                            / ring.length.sum())
                x = np.sqrt(ring.length @ (r.optics.along - ring.bare.along)[:, 4]**2
                            / ring.length.sum())
                w.writerow([r.seed, name, "yes" if r.good else "no",
                            *(f"{v:.6g}" for v in (*r.beat, *r.optics.emittance[:2])),
                            *(f"{v:.6f}" for v in r.optics.tunes),
                            *(f"{v:.6g}" for v in (y[0], x, y[2], *r.scale, *r.trim)), r.runs])
    return sets


def main(argv=None) -> int:
    """The command ``shinku-errors``."""
    p = argparse.ArgumentParser(prog="shinku-errors", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="input file (TOML), see docs/errors.md")
    p.add_argument("-o", "--out", help="folder for the files")
    a = p.parse_args(argv)
    path = Path(a.input)
    try:
        d = complete(read_toml(path))
        out = Path(a.out) if a.out else path.parent / d["output"].get("folder", path.stem + "_out")
        sets = run(d, path.parent, out, lambda t: print(t, file=sys.stderr))
    except (OSError, SadError, ValueError) as e:
        print(f"shinku-errors: {e}", file=sys.stderr)
        return 1
    print(f"{len(sets)} files in {out}")
    return 0 if all(r.good for r in sets) else 1
