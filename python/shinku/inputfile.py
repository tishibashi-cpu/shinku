"""The input file of ``shinku run`` (docs/run.md): names, defaults and checks."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

NEED = object()     # no default
EACH = object()     # optional, left out unless given

TABLES = {
    "lattice": {"file": NEED, "line": EACH, "radiation": True, "bend_ramps": False},
    "beam": {"current": NEED, "bunches": EACH, "direction": "+s", "size": "equilibrium"},
    "wall": {"file": NEED, "range": NEED, "upstream": 50.0, "precision": {}},
    "light": {"method": "auto", "spacing": 2e-3, "e_min": 10.0, "reflection": True,
              "reflect_above": 0.0, "photons": 1_000_000, "seed": 1},
    "pressure": {"model": "3d", "cell": NEED, "angles": 16, "rays": 1024, "temperature": 293.15,
                 "gases": ["H2", "CO", "CO2", "CH4"], "ends": "closed", "seed": 1,
                 "check": False},
    "dose": {"ampere_hours": NEED, "width": EACH, "angles": 90},
    "output": {"folder": EACH, "step": 0.05, "region": {}, "gauge_factors": {
        "H2": 0.45, "CO": 1.05, "CO2": 1.4, "CH4": 1.4, "H2O": 1.0, "N2": 1.0, "Ar": 1.3},
        "figures": True, "wall3d": True, "photon_list": False, "save_light": True},
}
LISTS = {
    "surface": {"part": EACH, "material": EACH, "density": EACH, "layers": [], "table": EACH,
                "roughness": 0.0, "correlation": 1e-6, "model": "kirchhoff"},
    "desorption": {"part": EACH, "yields": NEED, "factor": 1.0},
    "gas": {"name": EACH, "part": EACH, "rate": EACH, "total": EACH, "energy": EACH,
            "reference": EACH, "temperature": EACH, "heating": EACH},
    "pump": {"name": NEED, "part": NEED, "speed": EACH, "sticking": EACH, "gauge": EACH},
}
JOIN = {"crossing_angle": NEED, "common": NEED, "margin": 3e-4}
RING = {"name": NEED, "file": NEED, "s": NEED}
SAME = ("model", "gases", "temperature", "angles", "rays", "seed")     # [pressure] of joined rings
PART = {"s", "angle", "chamber"}
CHOICES = {("beam", "direction"): ("+s", "-s"), ("light", "method"): ("auto", "montecarlo"),
           ("pressure", "model"): ("3d", "1d"), ("pressure", "ends"): ("closed", "periodic"),
           ("surface", "model"): ("kirchhoff", "facet")}
PRECISION = {"n_theta": 360, "tol": 1e-5, "tol_shape": 2e-4}


class InputError(ValueError):
    """Something in the input file is wrong; the message says where."""


def only(row, names, where):
    """Raise ``InputError`` unless ``row`` is a table with no other entries than ``names``.
    where: what the message calls it."""
    if not isinstance(row, dict):
        raise InputError(f"{where}: this must be a table")
    extra = sorted(set(row) - set(names))
    if extra:
        raise InputError(f"{where}: unknown entry {', '.join(extra)}; "
                         f"possible: {', '.join(sorted(names))}")


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _pair(x, where, up=True):
    if not (isinstance(x, list) and len(x) == 2 and all(_number(v) for v in x)):
        raise InputError(f"{where}: two numbers [from, to]")
    if up and not x[0] < x[1]:
        raise InputError(f"{where}: the smaller value comes first")


def _filled(row, spec, where, section):
    only(row, spec, where)
    out = {}
    for k, d in spec.items():
        if k in row:
            v = row[k]
            if d is not NEED and d is not EACH:
                same = _number(v) if _number(d) else isinstance(v, type(d))
                if not same and (section, k) != ("beam", "size"):
                    raise InputError(f"{where}: {k} must be like {json.dumps(d)}")
            if (section, k) in CHOICES and v not in CHOICES[section, k]:
                raise InputError(f"{where}: {k} is one of {', '.join(CHOICES[section, k])}")
            out[k] = copy.deepcopy(v)
        elif d is NEED:
            raise InputError(f"{where}: {k} is missing")
        elif d is not EACH:
            out[k] = copy.deepcopy(d)
    return out


def complete(data) -> dict:
    """The input with all defaults filled in; raises ``InputError``."""
    only(data, {"title", "parts", *TABLES, *LISTS}, "file")
    for k in ("lattice", "beam", "wall"):
        if k not in data:
            raise InputError(f"[{k}] is missing")
    out = {"title": str(data.get("title", "Shinku"))}
    for k, spec in TABLES.items():
        if k in data or k in ("light", "output"):
            out[k] = _filled(data.get(k, {}), spec, f"[{k}]", k)
    out["wall"]["precision"] = _filled(out["wall"]["precision"], PRECISION, "[wall] precision", "")
    _pair(out["wall"]["range"], "[wall] range")
    for x, where in ((out["beam"]["current"], "[beam] current"),
                     (out["light"]["spacing"], "[light] spacing"),
                     (out["output"]["step"], "[output] step")):
        if not (_number(x) and x > 0):
            raise InputError(f"{where}: a number above 0")
    low, count = out["light"]["reflect_above"], out["light"]["e_min"]
    if not (_number(low) and _number(count) and 0 <= low <= max(count, 0)):
        raise InputError("[light] reflect_above: from 0 to e_min, or photons that count are missing")
    size = out["beam"]["size"]
    if isinstance(size, dict):
        only(size, {"emit_x", "emit_y"}, "[beam] size")
    elif size not in ("equilibrium", "none"):
        raise InputError('[beam] size: "equilibrium", "none" or {emit_x = ..., emit_y = ...}')
    parts = out["parts"] = copy.deepcopy(data.get("parts", {}))
    if not isinstance(parts, dict):
        raise InputError("[parts]: name = {s = [from, to], ...}")
    for name, p in parts.items():
        where = f"[parts] {name}"
        only(p, PART, where)
        if name in ("all", "default", "wall", "end"):
            raise InputError(f"{where}: this name is taken; choose another")
        if not p:
            raise InputError(f"{where}: give s, angle or chamber")
        if "s" in p:
            _pair(p["s"], f"{where}: s")
        if "angle" in p:
            _pair(p["angle"], f"{where}: angle", up=False)
    for name, r in out["output"]["region"].items():
        _pair(r, f"[output] region {name}")
    names = []
    for k, spec in LISTS.items():
        rows = data.get(k, [])
        if not isinstance(rows, list):
            raise InputError(f"{k}: write [[{k}]] with double brackets")
        out[k] = []
        for i, row in enumerate(rows, 1):
            where = f"[[{k}]] {row.get('name', i) if isinstance(row, dict) else i}"
            row = _filled(row, spec, where, k)
            if row.get("part") == "all" and k != "pump":
                del row["part"]
            if "part" in row and row["part"] not in parts:
                raise InputError(f"{where}: there is no part {row['part']!r} in [parts]")
            _CHECK[k](row, where, out)
            if k in ("pump", "gas") and "name" in row:
                if row["name"] in names:
                    raise InputError(f"{where}: this name appears twice")
                names.append(row["name"])
            out[k].append(row)
    if out["light"]["reflection"] and not out["surface"]:
        raise InputError("reflection needs a [[surface]]; or set reflection = false in [light]")
    if "pressure" in out:
        _pressure(out)
    elif out["desorption"] or out["gas"] or out["pump"]:
        raise InputError("[[desorption]], [[gas]] and [[pump]] need [pressure]")
    return out


def complete_joined(data) -> dict:
    """The same for a file that joins two rings, each with an input file of its own."""
    only(data, {"title", "join", "ring", "output"}, "file")
    if not isinstance(data.get("join"), dict):
        raise InputError("two rings need [join] with crossing_angle and common")
    out = {"title": str(data.get("title", "Shinku")),
           "join": _filled(data["join"], JOIN, "[join]", "join"), "ring": []}
    j = out["join"]
    if not all(_number(v) for v in j.values()) or j["common"] <= 0 or j["margin"] < 0:
        raise InputError("[join]: numbers; common above 0")
    rows = data.get("ring")
    if not (isinstance(rows, list) and len(rows) == 2):
        raise InputError("[[ring]]: exactly two, each with name, file and s")
    for i, row in enumerate(rows, 1):
        row = _filled(row, RING, f"[[ring]] {i}", "ring")
        if not (isinstance(row["name"], str) and re.fullmatch(r"[A-Za-z0-9_-]+", row["name"])):
            raise InputError(f"[[ring]] {i}: a name of letters, digits, - and _ (it names a folder)")
        if not isinstance(row["file"], str) or not _number(row["s"]):
            raise InputError(f"[[ring]] {row['name']}: file is a name, s a number")
        out["ring"].append(row)
    if out["ring"][0]["name"] == out["ring"][1]["name"]:
        raise InputError("[[ring]]: the two names are the same")
    out["output"] = _filled(data.get("output", {}), {"folder": EACH, "figures": True}, "[output]", "")
    return out


def check_pair(join, a, b):
    """Two completed inputs that are to be joined must fit together."""
    for row, d in zip(join["ring"], (a, b)):
        where = f"[[ring]] {row['name']}"
        if "pressure" not in d:
            raise InputError(f"{where}: its input has no [pressure]")
        if d["pressure"]["model"] != "3d":
            raise InputError(f'{where}: joined rings need model = "3d" in [pressure]')
        if d["pressure"]["check"]:
            raise InputError(f"{where}: [pressure] check is only for one ring")
        lo, hi = d["wall"]["range"]
        if row["s"] - join["join"]["common"] <= lo or row["s"] + join["join"]["common"] >= hi:
            raise InputError(f"{where}: the common part, s = {row['s']:g} +- "
                             f"{join['join']['common']:g} m, must lie inside the range {[lo, hi]}")
    for k in SAME:
        if a["pressure"][k] != b["pressure"][k]:
            raise InputError(f"[pressure] {k}: the same in both files, not {a['pressure'][k]} and "
                             f"{b['pressure'][k]}")
    n = [_count(d["dose"]["ampere_hours"]) for d in (a, b) if d["desorption"]]
    if len(set(n)) > 1:
        raise InputError("[dose] ampere_hours: as many values in both files; they belong together "
                         "one by one")


def _count(x):
    return len(x) if isinstance(x, list) else 1


def _by_gas(q, where, out):
    if not (isinstance(q, dict) and q and all(_number(v) and v >= 0 for v in q.values())):
        raise InputError(f"{where}: one number for each gas, {{H2 = ..., CO = ...}}")
    missing = set(q) - set(out.get("pressure", {}).get("gases", q))
    if missing:
        raise InputError(f"{where}: {', '.join(sorted(missing))} is not in gases of [pressure]")


def _surface(row, where, out):
    if ("material" in row) == ("table" in row):
        raise InputError(f"{where}: give either material or table")
    if "table" in row and (row["layers"] or "density" in row):
        raise InputError(f"{where}: layers and density belong to a material, not to a table")
    for q in row["layers"]:
        if not (isinstance(q, list) and len(q) in (2, 3) and isinstance(q[0], str)
                and all(_number(x) and x > 0 for x in q[1:])):
            raise InputError(f'{where}: a layer is ["Cu2O", thickness in m] or with its density '
                             "in g/cm^3 as third value")


def _desorption(row, where, out):
    y = row["yields"]
    if not (_number(row["factor"]) and row["factor"] >= 0):
        raise InputError(f"{where}: factor is a number, 0 or more")
    if isinstance(y, str):
        from .kiryu.gas import YIELDS
        if y not in YIELDS:
            raise InputError(f"{where}: yields is one of {', '.join(YIELDS)}, or a table by gas")
        return
    if not isinstance(y, dict):
        raise InputError(f"{where}: yields = {{H2 = {{eta0 = ..., alpha = ..., dose0 = ...}}}}")
    gases = out.get("pressure", {}).get("gases", y)
    for g, q in y.items():
        only(q, {"eta0", "alpha", "dose0", "floor"}, f"{where}: {g}")
        if g not in gases:
            raise InputError(f"{where}: {g} is not in gases of [pressure]")
        if "eta0" not in q or "alpha" not in q:
            raise InputError(f"{where}: {g} needs eta0 and alpha")


def _gas(row, where, out):
    if ("rate" in row) == ("total" in row):
        raise InputError(f"{where}: give either rate [Pa m^3/(s m^2)] or total [Pa m^3/s]")
    _by_gas(row.get("rate", row.get("total")), where, out)
    if "temperature" in row and "heating" in row:
        raise InputError(f"{where}: give either temperature or heating")
    warm = "temperature" in row or "heating" in row
    if warm != ("energy" in row) or "reference" in row and not warm:
        raise InputError(f"{where}: a warm wall needs energy [kJ/mol] and temperature or heating")
    if "heating" in row:
        h = row["heating"]
        only(h, {"loss_factor", "resistance"}, f"{where}: heating")
        if set(h) != {"loss_factor", "resistance"}:
            raise InputError(f"{where}: heating needs loss_factor and resistance")
        if "bunches" not in out["beam"]:
            raise InputError(f"{where}: heating needs bunches in [beam]")
    if isinstance(row.get("energy"), dict):
        _by_gas(row["energy"], f"{where}: energy", out)
        if set(row["energy"]) != set(row.get("rate", row.get("total"))):
            raise InputError(f"{where}: energy must name the same gases")


def _pump(row, where, out):
    if ("speed" in row) == ("sticking" in row):
        raise InputError(f"{where}: give either speed [m^3/s] or sticking")
    _by_gas(row.get("speed", row.get("sticking")), where, out)
    if "gauge" in row:
        g = row["gauge"]
        only(g, {"name", "ratio"}, f"{where}: gauge")
        if "name" not in g:
            raise InputError(f"{where}: the gauge needs a name")
        if "ratio" in g:
            _by_gas(g["ratio"], f"{where}: gauge ratio", out)


_CHECK = {"surface": _surface, "desorption": _desorption, "gas": _gas, "pump": _pump}


def _pressure(out):
    from .kiryu.gas import MOLAR_MASS
    p = out["pressure"]
    bad = [g for g in p["gases"] if g not in MOLAR_MASS]
    if bad or not p["gases"]:
        raise InputError(f"[pressure] gases: from {', '.join(MOLAR_MASS)}")
    cell = p["cell"] if isinstance(p["cell"], dict) else {"default": p["cell"]}
    if "default" not in cell or not all(_number(h) and h > 0 for h in cell.values()):
        raise InputError("[pressure] cell: a length above 0, or {default = ..., part = ...}")
    for name in set(cell) - {"default"}:
        if "s" not in out["parts"].get(name, {}):
            raise InputError(f"[pressure] cell: {name} must be one of [parts] with a range s")
    if p["ends"] == "periodic" and p["model"] != "1d":
        raise InputError('[pressure] ends = "periodic" needs model = "1d"')
    if not out["pump"]:
        raise InputError("[pressure] needs a [[pump]]")
    if not out["desorption"] and not out["gas"]:
        raise InputError("[pressure] needs [[desorption]] or [[gas]]")
    if out["desorption"]:
        if "dose" not in out:
            raise InputError("[[desorption]] needs [dose]")
        d = out["dose"]["ampere_hours"]
        for x in d if isinstance(d, list) else [d]:
            if not (_number(x) and x >= 0):
                raise InputError("[dose] ampere_hours: a number, or a list of numbers")
        if d == []:
            raise InputError("[dose] ampere_hours: the list is empty")
        if not (isinstance(out["dose"]["angles"], int) and out["dose"]["angles"] >= 1):
            raise InputError("[dose] angles: a whole number, 1 or more")
    factors = out["output"]["gauge_factors"]
    missing = [g for g in p["gases"] if g not in factors]
    if missing and any("gauge" in q for q in out["pump"]):
        raise InputError(f"[output] gauge_factors: {', '.join(missing)} is missing")


def check_pumped(*rings):
    """Every gas needs a pump: without one there is no steady state. rings: completed inputs that
    share their gas."""
    pumped = {g for d in rings for u in d["pump"] for k in ("speed", "sticking")
              for g, x in (u.get(k) or {}).items() if x}
    missing = [g for g in rings[0]["pressure"]["gases"] if g not in pumped]
    if missing:
        raise InputError(f"[pressure] gases: nothing pumps {', '.join(missing)}: there is no steady "
                         "state; give a pump a speed for it, or leave it out of gases")


def read_toml(path) -> dict:
    """The tables of a TOML file; raises ``InputError``."""
    try:
        import tomllib
    except ImportError:             # Python 3.10
        try:
            import tomli as tomllib
        except ImportError:
            raise InputError("this needs Python 3.11, or pip install tomli") from None
    try:
        return tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise InputError(f"{path} is not valid TOML: {e}") from e


def read_input(path) -> dict:
    """The completed input of a file; one that joins two rings has the entry "ring"."""
    data = read_toml(path)
    return complete_joined(data) if "ring" in data or "join" in data else complete(data)


# ---- writing ----

def _key(k):
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k, ensure_ascii=False)


def _value(v):
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + " }" if v else "{}"
    if isinstance(v, list):
        return "[" + ", ".join(map(_value, v)) + "]"
    if isinstance(v, (bool, str)):
        return json.dumps(v, ensure_ascii=False)
    return repr(v)


def write_toml(data) -> str:
    """Text of a completed input."""
    rows = {k: [v] if isinstance(v, dict) else v if isinstance(v, list) and any(
        isinstance(q, dict) for q in v) else [] for k, v in data.items()}
    out = [f"{_key(k)} = {_value(v)}" for k, v in data.items()
           if not rows[k] and v != []]
    for k, v in data.items():
        for row in rows[k]:
            if row or isinstance(v, list):
                out += ["", f"[[{k}]]" if isinstance(v, list) else f"[{k}]"]
                out += [f"{_key(a)} = {_value(b)}" for a, b in row.items()]
    return "\n".join(out) + "\n"
