"""The input file of ``shinku-kagero`` (docs/kagero.md): names, defaults and checks."""

from __future__ import annotations

import math

from ..inputfile import EACH, NEED, InputError, _filled, _number, _pair, only, read_toml
from .scatter import atoms

TABLES = {
    "lattice": {"file": NEED, "line": EACH, "radiation": True, "step": 0.25, "setup": EACH,
                "seed": EACH},
    "aperture": {"wall": EACH, "two_jx": EACH, "two_jy": EACH, "momentum": EACH, "range": EACH,
                 "momentum_range": EACH},
    "beam": {"current": EACH, "other_lifetime": EACH, "measured_lifetime": EACH},
    "touschek": {"bunches": NEED, "emittance_x": EACH, "emittance_y": EACH, "bunch_length": EACH,
                 "energy_spread": EACH, "scan": EACH},
    "tracking": {"turns": 1000, "places": 60, "highest": EACH, "directions": 9},
    "output": {"folder": EACH, "figures": True, "samples": 4000, "seed": 1, "temperature": 293.15},
}
LISTS = {
    "collimator": {"name": NEED, "s": NEED, "x": EACH, "y": EACH, "replace": 0.0},
    "nonlinear": {"name": NEED, "s": NEED, "collimator": NEED, "k2": 0.0, "sk2": 0.0},
    "pressure": {"name": NEED, "s": EACH, "value": EACH, "file": EACH, "column": EACH,
                 "gauges": EACH, "readings": EACH, "smooth": 0.0, "lowest": 0.0,
                 "gases": EACH, "factor": 1.0, "current": EACH, "base": 0.0,
                 "range": EACH, "scan": EACH, "period": EACH},
    "section": {"name": NEED, "s": NEED},
}


def _positive(row, names, where):
    for k in names:
        if k in row and not (_number(row[k]) and math.isfinite(row[k]) and row[k] > 0):
            raise InputError(f"{where}: {k} is a number above 0")


def _factor(row, k, where):
    """A range of a factor around 1."""
    if k in row:
        _pair(row[k], f"{where} {k}")
        if not 0 < row[k][0] <= 1 <= row[k][1]:
            raise InputError(f"{where}: {k} is [low, high] of a factor, with 1 in between")


def _ranges(row, where):
    """s as a list of ranges."""
    q = row["s"] if row["s"] and isinstance(row["s"], list) and isinstance(row["s"][0], list) \
        else [row["s"]]
    for r in q:
        _pair(r, f"{where} s", up=False)
        if r[0] == r[1]:
            raise InputError(f"{where}: s needs two different ends")
    row["s"] = q


def complete(data) -> dict:
    """The input with all defaults filled in; raises ``InputError``."""
    only(data, {"title", *TABLES, *LISTS}, "file")
    if "lattice" not in data:
        raise InputError("[lattice] is missing")
    out = {"title": str(data.get("title", "Kagero"))}
    for k, spec in TABLES.items():
        if k in ("touschek", "tracking") and k not in data:
            continue
        out[k] = _filled(data.get(k, {}), spec, f"[{k}]", k)
    for k, spec in LISTS.items():
        rows = data.get(k, [])
        if not isinstance(rows, list):
            raise InputError(f"write [[{k}]], with two brackets")
        out[k] = [_filled(r, spec, f"[[{k}]] number {i + 1}", k) for i, r in enumerate(rows)]
        names = [r["name"] for r in out[k]]
        if len(set(names)) < len(names):
            raise InputError(f"[[{k}]]: two have the same name")
    _positive(out["lattice"], ["step"], "[lattice]")
    _positive(out["aperture"], ["two_jx", "two_jy", "momentum"], "[aperture]")
    _positive(out["beam"], ["current", "other_lifetime", "measured_lifetime"], "[beam]")
    if "touschek" in out:
        q = out["touschek"]
        _positive(q, [k for k in TABLES["touschek"] if k != "scan"], "[touschek]")
        if "scan" in q and not (isinstance(q["scan"], list) and q["scan"]
                                and all(_number(v) and v > 0 for v in q["scan"])):
            raise InputError("[touschek]: scan is a list of vertical emittances [m]")
        if "current" not in out["beam"]:
            raise InputError("[touschek] also needs [beam] current")
    if "tracking" in out:
        if "touschek" not in out:
            raise InputError("[tracking] goes with [touschek]")
        _positive(out["tracking"], ["turns", "places", "highest"], "[tracking]")
        q = out["tracking"]
        if not all(isinstance(q[k], int) for k in ("turns", "places", "directions")) \
                or q["directions"] < 0:
            raise InputError("[tracking]: turns, places and directions are whole numbers")
        if "wall" not in out["aperture"] and not out["collimator"]:
            raise InputError("[tracking] needs a wall or [[collimator]]")
    _positive(out["output"], ["temperature", "samples"], "[output]")
    _factor(out["aperture"], "range", "[aperture]")
    _factor(out["aperture"], "momentum_range", "[aperture]")
    if not {"wall", "two_jx", "two_jy"} & set(out["aperture"]) and not out["collimator"]:
        raise InputError("[aperture]: give wall, two_jx and two_jy, or [[collimator]]")
    for r in out["collimator"]:
        where = f"[[collimator]] {r['name']}"
        if not _number(r["s"]) or not {"x", "y"} & set(r):
            raise InputError(f"{where}: s and x = [from, to] or y = [from, to]")
        for k in ("x", "y"):
            if k in r:
                _pair(r[k], f"{where} {k}")
    known = {r["name"] for r in out["collimator"]}
    for r in out["nonlinear"]:
        if not (_number(r["collimator"]) or r["collimator"] in known):
            raise InputError(f"[[nonlinear]] {r['name']}: collimator is the name of a "
                             "[[collimator]] or a place s in the wall [m]")
    for r in out["pressure"]:
        _pressure(r, out)
    if not out["pressure"]:
        raise InputError("[[pressure]] is missing")
    for r in out["section"]:
        _ranges(r, f"[[section]] {r['name']}")
    return out


def _pressure(r, out):
    where = f"[[pressure]] {r['name']}"
    if {"value", "file", "gauges"} & set(r) not in ({"value"}, {"file"}, {"gauges"},
                                                    {"file", "gauges"}):
        raise InputError(f"{where}: one of value, file and gauges, or file and gauges together")
    if not ("file" in r and "gauges" in r) and ("readings" in r or r["smooth"] or r["lowest"]):
        raise InputError(f"{where}: readings, smooth and lowest go with file and gauges together")
    if isinstance(r.get("gauges"), dict):
        from ..kiryu.gauges import SERIES, check_series
        w = f"{where} gauges"
        only(r["gauges"], ("file", "places", *SERIES), w)
        check_series(r["gauges"], w)
        if "file" not in r and not isinstance(r["gauges"].get("places"), str):
            raise InputError(f"{w}: places is missing, a table with gauge and s_m")
        if "file" in r and "places" in r["gauges"]:
            raise InputError(f"{w}: the places come from readings; leave out places")
        if "column" in r:
            raise InputError(f"{where}: column does not go with a table against time; use columns")
    elif "gauges" in r and not isinstance(r["gauges"], str):
        raise InputError(f"{where}: gauges is a file or a table {{ file = ..., current = [from, to] }}")
    if not all(_number(r[k]) and r[k] >= 0 for k in ("smooth", "lowest")):
        raise InputError(f"{where}: smooth [m] and lowest [Pa] are numbers from 0")
    if "s" in r:
        _ranges(r, where)
    _positive(r, ["value", "factor", "current", "period"], where)
    if "period" in r and ("file" not in r or "gauges" in r):
        raise InputError(f"{where}: period goes with file, without gauges")
    if "file" in r and "gases" in r:
        raise InputError(f"{where}: the file holds the gases; leave out gases")
    if "file" not in r:
        r.setdefault("gases", {"N2": 1.0})
        g = r["gases"]
        if not isinstance(g, dict) or not g or not all(_number(v) and math.isfinite(v) and v >= 0
                                                     for v in g.values()) \
                or sum(g.values()) <= 0:
            raise InputError(f"{where}: gases is a table of shares, like {{H2 = 0.7, CO = 0.3}}")
        for k in g:
            try:
                atoms(k)
            except ValueError as e:
                raise InputError(f"{where}: {e}") from None
    if "current" in r and "current" not in out["beam"]:
        raise InputError(f"{where}: current also needs [beam] current")
    if not (_number(r["base"]) and math.isfinite(r["base"]) and r["base"] >= 0):
        raise InputError(f"{where}: base is a pressure [Pa]")
    _factor(r, "range", where)
    if "scan" in r and ("value" not in r or not isinstance(r["scan"], list) or not r["scan"]
                        or not all(_number(v) and math.isfinite(v) and v > 0 for v in r["scan"])):
        raise InputError(f"{where}: scan is a list of pressures and goes with value")


def read_input(path) -> dict:
    """Read an input file and fill in the defaults (``complete``)."""
    return complete(read_toml(path))
