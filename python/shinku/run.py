"""``shinku run ring.toml``: light, gas and pressure from one input file (docs/run.md)."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
import warnings
import zipfile
import zlib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from .constants import C_LIGHT, K_BOLTZMANN
from .inputfile import InputError, check_pumped, complete, read_input, write_toml
from .kosen.cut import cut_scene
from .kosen.wall3d import Wall3D
from .result import Result, no_window, save

# densities [g/cm^3] of what is found on chamber walls; others are given in the file
DENSITY = {"Cu": 8.96, "Al": 2.70, "Fe": 7.87, "Ni": 8.90, "Ti": 4.51, "Nb": 8.57, "Au": 19.3,
           "Ta": 16.65, "W": 19.3, "Ag": 10.49, "Be": 1.85, "C": 2.0, "TiN": 5.4, "Cu2O": 6.0,
           "CuO": 6.31, "Al2O3": 3.95}
MAX_TRIANGLES = 600_000         # in a 3D page
LIGHT_FORMAT = 1


@dataclass(repr=False)
class Run(Result):
    """What ``run`` computed. ``light`` and ``direct``: ``Deposits`` (photons above e_min);
    ``cases``: one ``Case`` for each beam dose."""

    input: dict
    table: object = None
    wall: Wall3D = None
    scene: object = None            # the lit wall, with the upstream part
    sources: object = None
    light: object = None
    direct: object = None
    arriving: object = None
    patches: object = None
    photons: np.ndarray = None      # absorbed per patch [1/s]
    cases: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    gas_parent: tuple = ()          # (objects of ``scene``, triangle maps) in the gas model
    first: int = 0                  # number of the first of them there
    mine: np.ndarray = None         # patches of this ring (all, unless two are joined)
    number: int = 0                 # of the ring in the gas model
    fine: object = None             # the narrower patches on which photons per area are counted,
    photons_fine: np.ndarray = None     # the photons of this beam on them [1/s],
    fine_to: np.ndarray = None      # and the patch under each of their strips
    beam: object = None             # its size at the sources (``kosen.beam.Beam``)
    made: str = ""                  # the versions of Shinku and SAD that computed the light
    folder: object = "."            # where the relative paths of the input start

    def report(self) -> str:
        """Power, gas, pumped gas, pressures, gauges and notes, as text."""
        return report(self)

    def write(self, out):
        """All result files into the folder ``out`` (docs/run.md)."""
        write(self, out, self.folder)

    def _drawings(self) -> dict:
        return _drawings(self)


@dataclass
class Case:
    """Gas and pressure after one beam dose. ampere_hours: the dose, None without
    photon-stimulated desorption."""

    ampere_hours: float | None
    orbit: object                   # ``Profile`` along the beam
    gas: dict                       # {gas: [Pa m^3/s] by patch}
    by_source: dict                 # {gas: {source: Pa m^3/s}}
    pumped: dict                    # {gas: {pump: Pa m^3/s}}
    wall: dict                      # {gas: pressure by patch [Pa]}
    gauges: list                    # (name, s, reading, total and as N2 at the beam) [Pa]
    seen: dict = field(default_factory=dict)   # {gauge: {source: part of the reading [Pa]}}
    coarser: object = None          # ``Profile`` with cells twice as long ([pressure] check)


def _path(folder, name):
    p = Path(name).expanduser()
    return p if p.is_absolute() else Path(folder) / p


def _read_text(folder, name, where):
    try:
        return _path(folder, name).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise InputError(f"{where}: cannot read {name} ({e.strerror})") from e


def _read_wall(d, folder):
    text = _read_text(folder, d["wall"]["file"], "[wall] file")
    wall = Wall3D.parse(text)
    if not wall.sections:
        raise InputError("[wall] file: no sections; it must be a wall file as of synrad3d")
    names = {q.sub or "main" for q in wall.sections}
    lo, hi = d["wall"]["range"]
    main = [q.s for q in wall.sections if not q.sub]
    ring = abs(main[0]) < 1e-6
    if lo < main[0] - 1e-6 and not ring or hi > main[-1] + 1e-6 or lo < main[0] - main[-1]:
        raise InputError(f"[wall] range: the wall reaches from {main[0]:g} to {main[-1]:g} m"
                         + (" (in a ring the range may start below 0)" if ring else ""))
    for k, p in d["parts"].items():
        if "chamber" in p and p["chamber"] not in names:
            raise InputError(f"[parts] {k}: the wall has no chamber {p['chamber']!r}; it has "
                             + ", ".join(sorted(names)))
        if "s" in p and (p["s"][0] < lo - 1e-9 or p["s"][1] > hi + 1e-9):
            raise InputError(f"[parts] {k}: s = {p['s']} is not inside the range {[lo, hi]} of "
                             "[wall]")
    return wall, text


def _lit_range(d, wall, notes, circumference=None):
    from .kosen.light import lit_range
    return lit_range(wall, d["wall"]["range"], d["wall"]["upstream"], d["beam"]["direction"], notes,
                     circumference)


def _split(o, local, faces, tags, parts, scene, rules, n0):
    m = local[faces].mean(axis=1)
    phi = np.degrees(np.arctan2(m[:, 2], m[:, 1]))
    out = tags.copy()
    for name in rules:
        p = parts[name]
        k = np.ones(len(faces), dtype=bool)
        if "s" in p:
            k &= (m[:, 0] > p["s"][0]) & (m[:, 0] < p["s"][1])
        if "angle" in p:
            a, b = p["angle"]
            k &= (phi - a) % 360.0 <= (b - a if b - a == 360 else (b - a) % 360)
        if "chamber" in p:
            k &= scene.chambers.get(o) == p["chamber"]
        out[k] = n0[name]
    return out


def _build_scene(d, wall, table, notes):
    lo, hi = _lit_range(d, wall, notes, table.s[-1])
    whole = wall.to_scene(table, s_range=(lo, hi), **d["wall"]["precision"])
    rules = [q["part"] for q in d["surface"] if "part" in q]
    places = [*d["wall"]["range"], lo, hi,
              *(x for r in rules for x in d["parts"][r].get("s", []))]
    scene, _, _ = cut_scene(whole, places, (lo, hi))
    num = {r: scene.tag(r) for r in rules}
    for o, ob in enumerate(scene.objects):
        v, f, t = scene.parts[ob[1]]
        t = _split(o, scene.vertex_data["sxy"][o], f, t, d["parts"], scene, rules, num)
        scene.parts[ob[1]] = (v, f, t.astype(np.int32))
    scene._core = None
    return scene, (lo, hi)


def _surfaces(d, folder):
    from .kosen.optics import Layer, Reflectivity
    from .kosen.reflect import Surface

    def layer(q, where):
        name, rest = q[0], q[1:]
        rho = rest[1] if len(rest) > 1 else DENSITY.get(name)
        if rho is None:
            raise InputError(f"{where}: the density of {name} [g/cm^3] is not known; give it")
        return Layer(name, rho, *rest[:1])

    out, seen = {}, {}
    for i, q in enumerate(d["surface"], 1):
        where = f"[[surface]] {i}"
        key = json.dumps([q.get(k) for k in ("material", "density", "layers", "table")])
        if key not in seen:
            if "table" in q:
                _read_text(folder, q["table"], where)
                seen[key] = Reflectivity.read_synrad3d(_path(folder, q["table"]))
            else:
                base = layer([q["material"], np.inf, q["density"]] if "density" in q
                             else [q["material"]], where)
                try:
                    seen[key] = Reflectivity.from_layers(
                        [layer(x, where) for x in q["layers"]] + [base])
                except KeyError as e:
                    raise InputError(f"{where}: {e.args[0]}") from e
        out[q.get("part", "default")] = Surface(seen[key], q["roughness"], q["correlation"],
                                                q["model"])
    return out if "default" in out else out | {"default": Surface()}


def _beam(r, d, text, say):
    """The size of the beam at the sources, or None."""
    from .kosen.beam import beam_sigma
    b = d["beam"]
    if b["size"] == "none":
        return None
    say("beam size (SAD)")
    em = None if b["size"] == "equilibrium" else \
        (b["size"].get("emit_x"), b["size"].get("emit_y"), None)
    return beam_sigma(text, r.sources, r.table, d["lattice"].get("line"), em,
                      radiation=d["lattice"]["radiation"])


def _light(r, d, folder, lit, say):
    """Direct and reflected light as ``Deposits``: (absorbed, direct, arriving)."""
    from .kosen.direct import direct_light
    from .kosen.light import sources_in
    from .kosen.post import deposits
    from .kosen.reflect import reflect_light

    b, li = d["beam"], d["light"]
    select = sources_in(r.sources.s, lit, r.table.s[-1])
    if not np.any(r.sources.power[select] > 0):
        r.notes.append("no magnet in the range emits light")
    say("direct light")
    hits = direct_light(r.sources, r.table, r.scene, b["current"], select, li["spacing"],
                        beam=r.beam, seed=li["seed"], reverse=b["direction"] == "-s",
                        method=li["method"])
    light = hits
    if li["reflection"]:
        surfaces = _surfaces(d, folder)
        say("reflected light")
        light = reflect_light(hits, r.scene, surfaces, li["photons"], li["seed"],
                              e_min=li["reflect_above"])

    def get(kind):
        q = deposits(light, r.scene, r.sources, r.table, kind)
        n = deposits(light, r.scene, r.sources, r.table, kind, li["e_min"]).photons
        return replace(q, photons=n, e_min=li["e_min"], point=None)

    a = get("absorbed")
    return (a, get("direct") if li["reflection"] else a,
            get("arriving") if li["reflection"] else a)


COLUMNS = ("s", "x", "y", "power", "photons", "order", "source", "history", "tag", "object",
           "triangle")


def _save_light(path, key, light, made=""):
    cols = {"made": np.array(made)}
    for name, q in zip(("absorbed", "direct", "arriving"), light):
        for c in COLUMNS:
            a = getattr(q, c)
            cols[f"{name}_{c}"] = a if a.dtype.kind == "f" else a.astype(np.int32)
        cols[f"{name}_n"] = np.array(q.n_photons)
    path = Path(path)
    # open() and not tempfile, whose files nobody else can read
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, key=np.array(key), **cols)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


_CACHE_ERRORS = (OSError, KeyError, ValueError, EOFError, TypeError, OverflowError,
                 zipfile.BadZipFile, zlib.error)


def _cached_columns(z, name):
    cols = {c: z[f"{name}_{c}"] for c in COLUMNS}
    if any(a.ndim != 1 or a.shape != cols["s"].shape or a.dtype.kind not in "fiu"
           for a in cols.values()):
        raise ValueError("inconsistent light columns")
    return cols


def _saved(path, key):
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) != key:
                return False
            for name in ("absorbed", "direct", "arriving"):
                int(z[f"{name}_n"])
                _cached_columns(z, name)
            return True
    except _CACHE_ERRORS:
        return False


def _made(path):
    """What computed the light that is kept in a file."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return str(z["made"])
    except _CACHE_ERRORS:
        return ""


def _program():
    """This version of Shinku and the SAD in use, for the report."""
    from . import __version__
    from .sad import SadError, find_sad
    from .sadcheck.cache import fingerprint
    try:
        key = fingerprint(find_sad())
        sad = f"SAD {key.split('-')[1][:16]}" if key else "SAD without a visible binary"
    except (SadError, OSError):
        sad = "no SAD"
    if os.environ.get("SHINKU_SAD_SAVED"):
        sad += ", saved answers in use"
    return f"Shinku {__version__}, {sad}"


def _load_light(path, key, r):
    from .kosen.post import Deposits
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) != key:
                return None
            return tuple(Deposits(point=None, n_photons=int(z[f"{n}_n"]), sources=r.sources,
                                  table=r.table, e_min=r.input["light"]["e_min"],
                                  **_cached_columns(z, n))
                         for n in ("absorbed", "direct", "arriving"))
    except FileNotFoundError:
        return None
    except _CACHE_ERRORS as exc:
        warnings.warn(f"cannot read light cache {path}: {exc}; recalculating", stacklevel=2)
        return None


def _numbers(x):
    """All numbers of a dataclass such as ``ElementTable``, for a hash."""
    for f in fields(x):
        v = getattr(x, f.name)
        for k, a in sorted(v.items()) if isinstance(v, dict) else [("", v)]:
            yield f"{f.name} {k}".encode()
            yield json.dumps(a).encode() if isinstance(a, list) else np.asarray(a).tobytes()


def _key(d, texts, scene, table=None, sources=None):
    """What the light depends on, without the size of the beam. With the triangles of the wall: the
    hits are kept by their numbers, which another version of Shinku may give in another order. With
    the numbers from SAD: another build can give others for the same lattice."""
    used = {k: d[k] for k in ("lattice", "beam", "wall", "light", "surface", "parts")}
    used["beam"] = {k: v for k, v in used["beam"].items() if k != "bunches"}
    if not used["light"]["reflect_above"]:       # the light of an earlier version can still be used
        used["light"] = {k: v for k, v in used["light"].items() if k != "reflect_above"}
    names = {q.get("part") for q in d["surface"]}
    used["parts"] = {k: v for k, v in used["parts"].items() if k in names}
    out = hashlib.sha256(json.dumps([LIGHT_FORMAT, used, texts], sort_keys=True).encode())
    for ob in scene.objects:
        v, f, _ = scene.parts[ob[1]]
        out.update(np.round(np.asarray(v, dtype=float), 9).tobytes())
        out.update(np.asarray(f, dtype=np.int64).tobytes())
    for x in (table, sources):
        for b in _numbers(x) if x is not None else ():
            out.update(b)
    return out.hexdigest()


def _with_beam(key, beam):
    if beam is None:
        return key
    return hashlib.sha256(key.encode() + np.asarray(beam.sigma5).tobytes()).hexdigest()


# ---- gas ----

def _cell_length(d, s):
    """Length of the cells wanted at s: the shortest of the parts there, else the default."""
    h = d["pressure"]["cell"]
    if not isinstance(h, dict):
        return np.full(np.shape(s), float(h))
    out = np.full(np.shape(s), np.inf)
    for name, x in h.items():
        if name != "default":
            lo, hi = d["parts"][name]["s"]
            out = np.where((s >= lo) & (s <= hi), np.minimum(out, x), out)
    return np.where(np.isinf(out), h["default"], out)


def _edges(*ds):
    """Cells along s: even in each stretch, with the borders of the parts among them. For
    several rings with the same s: fine enough for each."""
    ends, places, cuts = [], [], []
    for d in ds:
        lo, hi = d["wall"]["range"]
        h = d["pressure"]["cell"]
        own = [x for k in h if k != "default" for x in d["parts"][k]["s"]] if isinstance(h, dict) else []
        ends += [lo, hi]
        places += [x for x in own if lo <= x <= hi]
        used = {q["part"] for k in ("pump", "gas", "desorption", "surface") for q in d[k]
                if "part" in q}
        cuts += [x for p in used for x in d["parts"][p].get("s", []) if lo + 1e-6 < x < hi - 1e-6]

    def length(s):
        each = [np.where((s >= d["wall"]["range"][0] - 1e-9) & (s <= d["wall"]["range"][1] + 1e-9),
                         _cell_length(d, s), np.inf) for d in ds]
        return np.min(each, axis=0)

    ends = np.unique(np.round(ends, 9))
    places = np.unique(np.round([*ends, *places], 9))
    e = []
    for a, b in zip(places, places[1:]):
        h = length(0.5 * (a + b))           # inf between two rings that are apart in s
        n = max(2 if len(places) == 2 else 1, int(round((b - a) / h)))
        e.append(np.linspace(a, b, n + 1))
    e = np.unique(np.concatenate(e))
    cut = np.setdiff1d(np.unique(np.round(cuts, 9)), ends)
    if len(cut):
        near = np.abs(e[:, None] - cut).min(axis=1) < length(e) / 3
        near[np.isin(np.round(e, 9), ends)] = False
        e = np.union1d(e[~near], cut)
    return e


def _strips(patches, d, name, objects):
    """Mask over the strips of a part (None: all) of the walls of one ring, without the closed
    ends. objects: these walls."""
    p = patches
    mine = np.isin(p.object[p.strip_tri], objects)
    if name is None:
        return mine
    q = d["parts"][name]
    angle = q.get("angle")
    if angle is not None:
        a, b = angle
        angle = (a, a + (b - a if b - a == 360 else (b - a) % 360))
    m = p.select(s=q.get("s"), angle=angle) & mine
    if "chamber" in q:
        names = np.array([p.scene.chambers.get(o) for o in range(len(p.scene.objects))], dtype=object)
        m &= names[p.object[p.strip_tri]] == q["chamber"]
    if not m.any():
        raise InputError(f"[parts] {name}: no wall there; look at --check and the angles")
    return m


def _real_area(p, n=16):
    """Area of the patches without what lies inside another chamber."""
    if not p.scene.unions:
        return p.area.copy()
    k = np.arange(len(p.strip_tri))
    ok = np.zeros(len(k))
    for i in range(n):
        x, y = (i + 0.5) / n, (i * 0.6180339887) % 1.0
        _, t, bary = p.points(k, np.full(len(k), x), np.full(len(k), y))
        ok += p.valid(t, bary)
    return np.bincount(p.strip_patch, p.strip_area * ok / n, len(p))


class _Line1D:
    """The same patches, gas and pumps, with one pressure in each cell of s."""

    def __init__(self, kiryu, table, periodic):
        from .kiryu.conductance import duct
        from .kosen.post import aperture
        self.k = kiryu
        p = kiryu.patches
        mid = 0.5 * (p.s_edges[1:] + p.s_edges[:-1])
        a = np.arange(0, 360, 1.0)
        rad = aperture(p.scene, table, mid, a)
        if not np.isfinite(rad).all():
            raise ValueError("the wall has gaps: no cross-section for the conductance")
        u, inv = np.unique(np.round(rad, 4), axis=0, return_inverse=True)
        c, sn = np.cos(np.radians(a)), np.sin(np.radians(a))
        self.duct = np.array([duct(np.column_stack([q * c, q * sn]), "N2", kiryu.temperature, 1024)
                              for q in u])[inv.ravel()]
        self.periodic = periodic

    def solve(self, source, gas):
        from .kiryu.gas import mean_speed
        from .kiryu.line import Line
        from .kiryu.solve import Solution
        k, p = self.k, self.k.patches
        c, each = k.capture(gas)
        v, vn = mean_speed(gas, k.temperature), mean_speed("N2", k.temperature)
        n = len(p.s_edges) - 1
        kt = K_BOLTZMANN * k.temperature
        line = Line(p.s_edges, self.duct * v / vn, ring=self.periodic)
        line.speed = np.bincount(p.cell, c * k.exchange.area * v / 4, n)
        line.gas = np.bincount(p.cell, source, n) * kt
        if not np.any(line.speed > 0):
            raise ValueError(f"nothing pumps {gas}: there is no steady state")
        self.p = line.solve()
        rate = self.p[p.cell] * v / (4 * kt)
        s = Solution(k.exchange, gas, k.temperature, rate, rate, np.asarray(source))
        s.pumped = {q: float((w * k.exchange.area * rate).sum()) for q, w in each.items()}
        s.cells = self.p
        return s


def _temperature(row, d, folder, p, table, where):
    """Wall temperature [K] of the patches for a [[gas]] entry, or None."""
    from .kiryu.thermal import bunch_heating
    if "heating" in row:
        h = row["heating"]
        beta = np.sqrt(1 - 1 / table.gamma**2)
        w = bunch_heating(d["beam"]["current"], d["beam"]["bunches"],
                          beta * C_LIGHT / table.s[-1], h["loss_factor"])
        return row.get("reference", d["pressure"]["temperature"]) + h["resistance"] * w
    t = row.get("temperature")
    if not isinstance(t, str):
        return t
    rows = []
    for line in _read_text(folder, t, where).splitlines():
        try:
            rows.append([float(x) for x in line.replace(",", " ").split()[:2]])
        except ValueError:
            continue
    rows = np.array([q for q in rows if len(q) == 2])
    if len(rows) < 2 or np.any(np.diff(rows[:, 0]) <= 0):
        raise InputError(f"{where}: {t} must have two columns, s [m] increasing and T [K]")
    return np.interp(p.s, *rows.T)


def _yields(q):
    from .kiryu.gas import YIELDS, Yield
    if isinstance(q, str):
        return YIELDS[q]
    return {g: Yield(y["eta0"], y["alpha"], y.get("dose0", 1e20), y.get("floor", 0.0))
            for g, y in q.items()}


def _gas_wall(r):
    """The lit wall without its upstream part: (scene, objects, triangle maps)."""
    lo_hi = r.input["wall"]["range"]
    scene, objects, parents = cut_scene(r.scene, lo_hi, lo_hi)
    if r.input["pressure"]["model"] == "3d":
        for o, name in scene.chambers.items():
            s = scene.vertex_data["sxy"][o][:, 0]
            if name != "main" and (s.min() < lo_hi[0] + 1e-6 or s.max() > lo_hi[1] - 1e-6):
                raise InputError(f"[wall] range: its end cuts through the chamber {name}; choose "
                                 "an end where there is only the main chamber")
    return scene, objects, parents


def _gas(rings, say, scene=None, names=None, places=None):
    """Gas and pressure of one ring, or of several whose walls are joined in one scene.

    rings: ``Run``s with their light; the results go into them. For several: scene, names, and
    places = [function from the frame of the ring's lattice to that of the scene]; ``first`` and
    ``gas_parent`` of each run must be set."""
    from .kiryu.axis import on_orbit, orbit_offset
    from .kiryu.desorb import dose
    from .kiryu.patches import Exchange, Patches, close_ends, exchange
    from .kiryu.profile import Profile
    from .kiryu.solve import Kiryu, view
    from .kiryu.thermal import Outgassing

    joined = len(rings) > 1
    q = rings[0].input["pressure"]
    three = q["model"] == "3d"
    if not joined:
        r = rings[0]
        scene, *r.gas_parent = _gas_wall(r)
        names, places = [""], [lambda x: x]
    walls = [np.arange(r.first, r.first + len(r.gas_parent[0])) for r in rings]
    groups = [list(w) for w in walls]
    if three:
        for g in groups:
            g += close_ends(scene, objects=list(g))
    edges = _edges(*(r.input for r in rings))
    p = Patches(scene, edges, q["angles"], chambers=groups)
    say(f"gas: {len(p)} patches")
    for i, r in enumerate(rings):
        r.patches, r.number, r.mine = p, i, p.chamber[p.patch_object] == i
        if three:
            _cell_note(r, r.input)
    ex = exchange(p, q["rays"], q["seed"]) if three else Exchange(p, None, _real_area(p), 0.0, 0)
    k = Kiryu(ex, q["temperature"])
    if joined and not ex.G[rings[0].mine][:, rings[1].mine].nnz:
        raise InputError("[join]: no molecule gets from one ring to the other; look at s, "
                         "crossing_angle and common")

    def label(i, text):
        return f"{names[i]}: {text}" if joined else text

    masks = {}
    for i, r in enumerate(rings):
        for u in r.input["pump"]:
            m = masks[label(i, u["name"])] = _strips(p, r.input, u["part"], walls[i])
            try:
                k.add_pump(label(i, u["name"]), m, u.get("speed"), u.get("sticking"))
                for g in q["gases"]:
                    k.capture(g)
            except ValueError as e:
                raise InputError(f"[[pump]] {label(i, u['name'])}: {e}") from e
    solver = k if three else _Line1D(k, rings[0].table, q["ends"] == "periodic")

    # light: photons and doses on patches of their own, narrow enough for the band of the light
    width = [r.input.get("dose", {}).get("width") for r in rings]
    around = max([q["angles"], *(r.input["dose"]["angles"] for r, w in zip(rings, width) if w)])
    fine = p if around == q["angles"] else Patches(scene, edges, around, chambers=groups)
    nb = len(edges) - 1
    key = [x.strip_tri * nb + x.cell[x.strip_patch] for x in (p, fine)]
    order = np.argsort(key[0])
    to = p.strip_patch[order[np.searchsorted(key[0], key[1], sorter=order)]]    # of fine strips
    part = fine.strip_area / fine.area[fine.strip_patch]
    real = np.bincount(fine.strip_patch, fine.strip_area * (ex.area[to] > 0), len(fine)) > 0
    if joined:
        real &= _real_area(fine) > 0
    light = []
    for i, r in enumerate(rings):
        n = _photons(r, fine)
        hidden = n * ~real
        n = n * real
        if joined and hidden.any():
            n += _move(fine, hidden, real)
            r.notes.append(f"{100 * hidden.sum() / n.sum():.2g}% of the photons were found on wall "
                           "that is open to the other ring; they were put on the nearest real wall")
        light.append(n)
        r.fine, r.photons_fine, r.fine_to = fine, n, to
        r.photons = np.bincount(to, (n[fine.strip_patch] * part), len(p))
    # what belongs to a desorption rule; later rules replace earlier ones
    rules, rule = [], np.full(len(fine.strip_tri), -1)
    for i, r in enumerate(rings):
        for j, u in enumerate(r.input["desorption"], 1):
            rule[_strips(fine, r.input, u.get("part"), walls[i])] = len(rules)
            rules.append((i, u, f"light on {u.get('part', 'the wall')}"
                          + (f" ({j})" if "part" not in u and j > 1 else "")))
    for r, n in zip(rings, light):
        dark = float((n[fine.strip_patch] * part)[rule < 0].sum())
        if rules and dark > 1e-6 * max(n.sum(), 1e-300):
            r.notes.append(f"{100 * dark / n.sum():.2g}% of the photons land on parts without "
                           "[[desorption]]")
    kt = K_BOLTZMANN * k.temperature
    fixed = {g: {} for g in q["gases"]}
    for i, r in enumerate(rings):
        for j, u in enumerate(r.input["gas"], 1):
            where = f"[[gas]] {u.get('name', j)}"
            m = _strips(p, r.input, u.get("part"), walls[i])
            a = np.bincount(p.strip_patch[m], k.strip_area[m], len(p))
            t = _temperature(u, r.input, r.folder, p, r.table, where)
            for g, x in u.get("rate", u.get("total")).items():
                w = a if "rate" in u else a / a.sum()
                if t is not None:
                    e = u["energy"][g] if isinstance(u["energy"], dict) else u["energy"]
                    w = w * Outgassing(1.0, 1e3 * e, u.get("reference", q["temperature"])).factor(t)
                name = u.get("name", u.get("part", "") + f" gas {j}").strip()
                fixed[g][label(i, name)] = x * w / kt
            if t is not None:
                r.notes.append(f"{where}: wall at {np.min(t):.1f} to {np.max(t):.1f} K")

    beams = []
    for r, place in zip(rings, places):
        lo, hi = r.input["wall"]["range"]
        at = np.linspace(lo, hi, max(2, int(round((hi - lo) / r.input["output"]["step"])) + 1))
        if three:
            eps = min(1e-3, 0.01 * (hi - lo))
            at = np.clip(at, lo + eps, hi - eps)
        points = place(on_orbit(r.table, at))
        beams.append((at, points, orbit_offset(r.table, at), view(p, points, 4096) if three else None))
    hours = []
    for r in rings:
        h = r.input["dose"]["ampere_hours"] if r.input["desorption"] else None
        hours.append(h if isinstance(h, list) else [h])
    count = max(map(len, hours))
    hours = [h * count if h == [None] else h for h in hours]
    gauges = any("gauge" in u for r in rings for u in r.input["pump"])
    say("pressure")
    for ah in zip(*hours):
        cases = [Case(h, None, {}, {}, {}, {}, []) for h in ah]
        D = np.zeros(len(fine))
        for r, n, h, w in zip(rings, light, ah, width):
            if h is not None:
                D += dose(fine, n, h * 3600 / r.input["beam"]["current"], w)
        D = D[fine.strip_patch]
        sol, each = {}, {}
        for g in q["gases"]:
            src = dict(fixed[g])
            for b, n in enumerate(light):               # the light of each beam on each ring
                n = n[fine.strip_patch] * part
                for j, (i, u, text) in enumerate(rules):
                    y, m = _yields(u["yields"]), rule == j
                    if g in y and (i == b or np.any(n[m] > 0)):
                        name = label(b, text) + ("" if i == b else f" of {names[i]}")
                        src[name] = u["factor"] * np.bincount(to[m], n[m] * y[g](D[m]), len(p))
            total = sum(src.values()) if src else np.zeros(len(p))
            if not np.any(total > 0):
                rings[0].notes.append(f"no source of {g}")
                total = np.zeros(len(p))
            try:
                sol[g] = s = solver.solve(total, g)
            except ValueError as e:
                raise InputError(f"[pressure] {g}: {e}") from e
            for case in cases:
                case.gas[g] = total * kt
                case.by_source[g] = {a: float(np.sum(v)) * kt for a, v in src.items()}
                case.pumped[g] = {a: v * kt for a, v in s.pumped.items()}
                case.wall[g] = s.pressure
            for a, v in src.items() if gauges else ():
                if np.any(v > 0):
                    each.setdefault(a, {})[g] = solver.solve(v, g).pressure
        for i, (r, case, (at, points, xy, look)) in enumerate(zip(rings, cases, beams)):
            prof = {g: s.pressure_at(look) if three else
                    np.interp(at, 0.5 * (p.s_edges[1:] + p.s_edges[:-1]), s.cells)
                    for g, s in sol.items()}
            case.orbit = Profile(at, prof, k.temperature, points, xy)
            f = r.input["output"]["gauge_factors"]
            for u in r.input["pump"]:
                if "gauge" not in u:
                    continue
                m, gn = masks[label(i, u["name"])], u["gauge"]
                w = np.bincount(p.strip_patch[m], k.strip_area[m], len(p))
                s0 = float(np.average(p.s, weights=w))

                def reading(pressure):
                    return sum(f[g] * gn.get("ratio", {}).get(g, 1.0) * np.average(v, weights=w)
                               for g, v in pressure.items())
                read = reading(case.wall)
                case.seen[gn["name"]] = {a: float(reading(v)) for a, v in each.items()}
                beam = float(np.interp(s0, at, case.orbit.total))
                eq = float(np.interp(s0, at, case.orbit.equivalent({g: f[g] for g in q["gases"]})))
                case.gauges.append((gn["name"], s0, float(read), beam, eq))
            r.cases.append(case)
    for r in rings:
        r.kiryu = k


def _move(p, photons, real):
    """Photons put on the nearest patches that are real."""
    from scipy.spatial import cKDTree
    k = np.arange(len(p.strip_tri))
    c = p.points(k, np.full(len(k), 0.5), np.full(len(k), 0.5))[0]
    mid = np.stack([np.bincount(p.strip_patch, p.strip_area * c[:, i], len(p)) for i in range(3)], 1)
    mid /= p.area[:, None]
    i, good = np.nonzero(photons)[0], np.nonzero(real)[0]
    return np.bincount(good[cKDTree(mid[good]).query(mid[i])[1]], photons[i], len(p))


def _cell_note(r, d):
    """Cells longer than the pipe is wide carry gas along the pipe too easily."""
    from .kosen.post import aperture
    lo, hi = d["wall"]["range"]
    s = np.linspace(lo, hi, 47)[1:-1]
    a = aperture(r.scene, r.table, s, np.arange(0, 180, 5.0))
    b = aperture(r.scene, r.table, s, np.arange(180, 360, 5.0))
    half = np.nanmin(0.5 * (a + b), axis=1)
    ratio = _cell_length(d, s) / half
    if np.nanmedian(ratio) > 1.3:
        i = np.nanargmin(np.abs(ratio - np.nanmedian(ratio)))
        r.notes.append(f"cells of {_cell_length(d, s)[i]:g} m are longer than half the height of the "
                       f"chamber ({half[i]:.3g} m at s = {s[i]:g} m): the pressure between the pumps "
                       "comes out too low; compare with shorter cells"
                       + ("" if d["pressure"]["check"] else ", or set [pressure] check = true"))
    elif np.any(ratio > 1.3):
        bad = np.nonzero(ratio > 1.3)[0]
        i = bad[np.argmax(ratio[bad])]
        r.notes.append(f"cells are longer than half the height of the chamber at {len(bad)} of "
                       f"{len(s)} places looked at, most at s = {s[i]:g} m "
                       f"({_cell_length(d, s)[i]:g} against {half[i]:.3g} m): give shorter cells "
                       "there, cell = {default = ..., part = ...}")


def _photons(r, p):
    """Absorbed photons per patch: the light was traced on the longer scene."""
    a = r.light
    lo, hi = r.input["wall"]["range"]
    out = np.zeros(len(p))
    for n, (o, old) in enumerate(zip(*r.gas_parent), r.first):
        m = np.nonzero((a.object == o) & (a.s >= lo) & (a.s <= hi) & (a.photons > 0))[0]
        # the piece with the same parent that holds the hit; the scene was already cut at the ends
        new = np.full(int(max(old.max(), a.triangle[m].max(initial=0))) + 1, -1)
        new[old] = np.arange(len(old))
        t = new[a.triangle[m]]
        ok = t >= 0
        i = p.find_s(p.offset[n] + t[ok], a.s[m][ok])
        out += np.bincount(i[i >= 0], a.photons[m][ok][i >= 0], len(p))
    return out


# ---- the whole ----

def run(data, folder=".", out=None, say=None, known: Run = None) -> Run:
    """Compute what an input describes. data: the input as a dictionary. folder: where its
    relative paths start. out: folder of an earlier run whose light may be used again, or known:
    its result. For two joined rings: ``shinku.joined.run``."""
    say = say or (lambda text: None)
    if "pressure" in data:
        check_pumped(complete(data))
    r = _lit(data, folder, out, say, known)
    if "pressure" in r.input:
        _gas([r], say)
        if r.input["pressure"]["check"]:
            _check_cells(r, say)
    return r


def _check_cells(r, say):
    """The pressure once more with cells twice as long: ``coarser`` of each case."""
    d = copy.deepcopy(r.input)
    q = d["pressure"]
    q["cell"] = {k: 2 * v for k, v in q["cell"].items()} if isinstance(q["cell"], dict) \
        else 2 * q["cell"]
    other = replace(r, input=d, cases=[], notes=[])
    say("check: cells twice as long")
    _gas([other], say)
    for c, b in zip(r.cases, other.cases):
        c.coarser = b.orbit


def _lit(data, folder, out, say, known=None) -> Run:
    """The first part of ``run``: lattice, wall and light."""
    from .kosen.sources import build_sources, with_bend_ramps
    from .sad.export import export_lattice

    d = complete(data)
    r = Run(d, folder=folder)
    text = _read_text(folder, d["lattice"]["file"], "[lattice] file")
    r.wall, wall_text = _read_wall(d, folder)
    extra = [_read_text(folder, q["table"], "[[surface]] table") for q in d["surface"] if "table" in q]
    say("lattice (SAD)")
    r.table = export_lattice(text, d["lattice"].get("line"), d["lattice"]["radiation"])
    if d["lattice"]["bend_ramps"]:
        r.table = with_bend_ramps(r.table)
    main = [q.s for q in r.wall.sections if not q.sub]
    if main[-1] > r.table.s[-1] + 0.01:
        raise InputError(f"the wall reaches to s = {main[-1]:g} m, the lattice only to "
                         f"{r.table.s[-1]:g} m")
    if d["wall"]["range"][0] < 0 and abs(main[-1] - r.table.s[-1]) > 0.01:
        raise InputError("[wall] range below 0: the wall must cover the whole ring")
    r.sources, _ = build_sources(r.table)
    r.scene, lit = _build_scene(d, r.wall, r.table, r.notes)
    r.optics_key = _key(d, [text, wall_text, *extra], r.scene, r.table, r.sources)
    # with the same optics from SAD as in the last run of this case, the beam is the same too
    r.beam = known.beam if known is not None and known.optics_key == r.optics_key else \
        _beam(r, d, text, say)
    key = _with_beam(r.optics_key, r.beam)
    light = None
    r.made = _program()
    if known is not None and known.key == key:
        say("light: from the last run")
        light = known.light, known.direct, known.arriving
        r.made = known.made
        if out is not None and d["output"]["save_light"] and not _saved(
                Path(out) / "light" / "light.npz", key):
            (Path(out) / "light").mkdir(parents=True, exist_ok=True)
            _save_light(Path(out) / "light" / "light.npz", key, light, r.made)
    elif out is not None and d["output"]["save_light"]:
        light = _load_light(Path(out) / "light" / "light.npz", key, r)
        if light:
            say("light: from the last run")
            r.made = _made(Path(out) / "light" / "light.npz") or "an unknown version"
            r.notes.append("the light was read from the last run; nothing that it depends on "
                           "has changed")
    if light is None:
        light = _light(r, d, folder, lit, say)
        if out is not None and d["output"]["save_light"]:       # at once: it took the longest
            (Path(out) / "light").mkdir(parents=True, exist_ok=True)
            _save_light(Path(out) / "light" / "light.npz", key, light, r.made)
    r.light, r.direct, r.arriving = light
    if d["light"]["reflection"] and d["light"]["reflect_above"]:
        r.notes.append(f"reflected photons below {d['light']['reflect_above']:g} eV were not "
                       "followed; the power lacks them")
    r.key = key
    r.files = {d["lattice"]["file"]: text, d["wall"]["file"]: wall_text}
    return r


def _table(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in row] for row in rows])


def _regions(d):
    lo, hi = d["wall"]["range"]
    return {"range": [lo, hi], **d["output"]["region"]}


def report(r: Run) -> str:
    """Summary of a run."""
    out = [r.input["title"], "", *_report_light(r)]
    for c in r.cases:
        out += _report_pressure(r, c) + _report_gas(c)
    if r.notes:
        out += ["", *(f"note: {x}" for x in dict.fromkeys(r.notes))]
    return "\n".join(out)


def _report_light(r):
    d, out = r.input, []
    b = d["beam"]
    lo, hi = d["wall"]["range"]
    out.append(f"beam {b['current']:g} A, direction {b['direction']}, wall from {lo:g} to {hi:g} m")
    for name, text in getattr(r, "files", {}).items():
        out.append(f"{name}: sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}")
    if r.made:
        out.append(f"light: {r.made}, seed {d['light']['seed']}")
    out += ["", f"light                    absorbed [W]   +- [W]   direct [W]  photons above "
            f"{r.light.e_min:g} eV [1/s]"]
    for k, (a, c) in _regions(d).items():
        m, q = (r.light.s >= a) & (r.light.s <= c), (r.direct.s >= a) & (r.direct.s <= c)
        w, e = r.light[m].total()
        out.append(f"  {k:20} {w:14.5g} {e:8.2g} {r.direct.power[q].sum():12.5g} "
                   f"{r.light.photons[m].sum():16.5g}")
    return out


def _report_pressure(r, c):
    """Along the beam, and the gauges."""
    d, o = r.input, c.orbit
    out = ["", "pressure" + (f" after {c.ampere_hours:g} A h" if c.ampere_hours is not None else ""),
           "  mean on the beam [Pa]  " + "".join(f"{g:>11}" for g in (*o.pressure, "total"))]
    for k, (a, z) in _regions(d).items():
        m = (o.s >= a) & (o.s <= z)
        if m.sum() > 1:
            q = replace(o, s=o.s[m], pressure={g: p[m] for g, p in o.pressure.items()})
            v = q.average()
            out.append(f"  {k:20}   " + "".join(f"{v[g]:11.3g}" for g in (*o.pressure, "total")))
    if c.coarser is not None:
        a, b = o.average(), c.coarser.average()
        out.append(f"  {'cells twice as long':20}   " + "".join(
            f"{100 * (b[g] / a[g] - 1):+9.1f} %" if a[g] > 0 else f"{'-':>11}"
            for g in (*o.pressure, "total")))
    for name, s0, read, beam, eq in c.gauges:
        out.append(f"  gauge {name} at s = {s0:.2f} m reads {read:.3g} Pa; at the beam there "
                   f"{beam:.3g} Pa, {eq:.3g} Pa as N2")
    if len(c.gauges) > 1:
        mean = np.mean([q[2] for q in c.gauges])
        f = d["output"]["gauge_factors"]
        v = o.average()["total"] / mean, replace(o, pressure={
            "N2": o.equivalent({g: f[g] for g in o.pressure})}).average()["total"] / mean
        out.append(f"  mean on the beam / mean of the gauges: {v[0]:.3g}, as N2 {v[1]:.3g}")
    return out


def _report_gas(c):
    out = []
    for head, rows in (("gas", c.by_source), ("pumped", c.pumped)):
        out.append(f"  {head + ' [Pa m^3/s]':20}   " + "".join(f"{g:>11}" for g in rows))
        for k in dict.fromkeys(x for g in rows.values() for x in g):
            out.append(f"  {k:20}   " + "".join(f"{q.get(k, 0.0):11.3g}" for q in rows.values()))
    return out


def write(r: Run, out, folder="."):
    """All result files of a run (docs/run.md)."""
    out = Path(out)
    (out / "light").mkdir(parents=True, exist_ok=True)
    d = json.loads(json.dumps(r.input))
    # paths as seen from the folder of the results, so that the copy runs as it is
    for row, k in [(d["lattice"], "file"), (d["wall"], "file"),
                   *((q, "table") for q in d["surface"] if "table" in q),
                   *((q, "temperature") for q in d["gas"] if isinstance(q.get("temperature"), str))]:
        row[k] = os.path.relpath(_path(folder, row[k]), out)
    d["output"].pop("folder", None)
    (out / "input.toml").write_text(write_toml(d), encoding="utf-8")
    (out / "report.txt").write_text(report(r) + "\n", encoding="utf-8")
    e = _steps(d)
    s, p, err = r.light.profile(e)
    _table(out / "light/along_s.csv",
           ["s_m", "direct_W_per_m", "absorbed_W_per_m", "error_W_per_m", "photons_absorbed_per_s_m",
            "photons_arriving_per_s_m"],
           np.column_stack([s, r.direct.profile(e)[1], p, err, r.light.profile(e, "photons")[1],
                            r.arriving.profile(e, "photons")[1]]).tolist())
    a = np.linspace(-180, 180, 73)
    from .kosen.post import cell_areas
    area = cell_areas(r.scene, r.table, e, a)
    pw, ph = r.light.unrolled(e, a), r.light.unrolled(e, a, "photons")
    mid = 0.5 * (a[1:] + a[:-1])
    _table(out / "light/wall_map.csv", ["s_m", "angle_deg", "area_m2", "power_W_per_m2",
                                        "photons_per_s_m2"],
           ([float(s[i]), float(mid[j]), float(area[i, j]), float(pw[i, j] / area[i, j]),
             float(ph[i, j] / area[i, j])] for i in range(len(s)) for j in range(len(mid))))
    rows = []
    for k, (x, y) in _regions(d).items():
        m = (r.light.s >= x) & (r.light.s <= y)
        if m.any():
            rows += [[k, q.name, q.power, q.error, q.photons, q.fraction]
                     for q in r.light[m].by_element("element")]
    _table(out / "light/by_magnet.csv", ["region", "magnet", "power_W", "error_W", "photons_per_s",
                                         "fraction"], rows)
    if d["output"]["save_light"] and not _saved(out / "light/light.npz", r.key):
        _save_light(out / "light/light.npz", r.key, (r.light, r.direct, r.arriving), r.made)
    if d["output"]["photon_list"]:
        q = r.light
        _table(out / "light/photons.csv", ["s_m", "x_m", "y_m", "reflections", "power_W",
                                           "photons_per_s", "emitted_at_m"],
               zip(q.s, q.x, q.y, q.order.tolist(), q.power, q.photons, q.emitted_at))
    if r.cases:
        _write_gas(r, d, out)
    if d["output"]["wall3d"]:
        _write_3d(r, out)
    if d["output"]["figures"]:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("shinku: no figures: they need matplotlib", file=sys.stderr)
        else:
            (out / "figures").mkdir(exist_ok=True)
            save(_drawings(r), out / "figures", bbox_inches="tight")


def _steps(d):
    """Places along s of the tables and figures."""
    lo, hi = d["wall"]["range"]
    return np.linspace(lo, hi, max(1, int(round((hi - lo) / d["output"]["step"]))) + 1)


def _name(r, c):
    return "" if len(r.cases) == 1 else f"_{c.ampere_hours:g}Ah"


def _write_gas(r, d, out):
    (out / "pressure").mkdir(exist_ok=True)
    p, area = r.patches, r.kiryu.exchange.area
    f = d["output"]["gauge_factors"]
    for c in r.cases:
        n, g = _name(r, c), list(c.orbit.pressure)
        if all(x in f for x in g):
            c.orbit.extra["p_N2_equivalent_Pa"] = c.orbit.equivalent({x: f[x] for x in g})
        c.orbit.write_csv(out / f"pressure/orbit{n}.csv")
        names = np.array([p.scene.chambers.get(o, "end") for o in range(len(p.scene.objects))])
        _table(out / f"pressure/wall{n}.csv",
               ["patch", "s_m", "angle_deg", "chamber", "area_m2", "photons_per_s",
                *(f"q_{x}_Pa_m3_per_s" for x in g), *(f"p_{x}_Pa" for x in g)],
               ([i, float(p.s[i]), float(np.degrees(p.patch_angle[i])), names[p.patch_object[i]],
                 float(area[i]), float(r.photons[i]), *(float(c.gas[x][i]) for x in g),
                 *(float(c.wall[x][i]) for x in g)] for i in np.nonzero(r.mine & (area > 0))[0]))
        _table(out / f"pressure/pumps{n}.csv", ["pump", *(f"{x}_Pa_m3_per_s" for x in g)],
               [[u, *(float(c.pumped[x][u]) for x in g)] for u in c.pumped[g[0]]])
        if c.gauges:
            _table(out / f"pressure/gauges{n}.csv", ["gauge", "s_m", "reading_Pa", "beam_total_Pa",
                                                     "beam_N2_equivalent_Pa", "beam_over_reading"],
                   [[*q, q[4] / q[2] if q[2] else float("nan")] for q in c.gauges])
            _table(out / f"pressure/gauge_sources{n}.csv", ["gauge", "source", "reading_Pa", "share"],
                   [[k, a, v, v / sum(x.values())] for k, x in c.seen.items() for a, v in x.items()])


def _write_3d(r, out):
    """3D pages and a VTK file: the wall in the cells of the pressure, or of 5 cm."""
    from .kiryu.model import write_page
    lo, hi = r.input["wall"]["range"]
    e = r.patches.s_edges[(r.patches.s_edges >= lo) & (r.patches.s_edges <= hi)] \
        if r.patches is not None else np.linspace(lo, hi, int((hi - lo) / 0.05) + 2)
    scene, objects, parents = cut_scene(r.scene, e, (lo, hi))
    size = sum(len(q[1]) for q in scene.parts)
    if size > MAX_TRIANGLES:
        msg = (f"no 3D pages: {size} triangles; a smaller n_theta in [wall] precision or longer "
               "cells help")
        r.notes.append(msg)
        with open(out / "report.txt", "a", encoding="utf-8") as fh:
            fh.write(f"note: {msg}\n")
        return
    corner, power, photons, tag, patch = [], [], [], [], []
    a = r.light
    base = {}
    if r.patches is not None:
        base = {o: (n, old) for n, (o, old) in enumerate(zip(*r.gas_parent), r.first)}
    for n, (o, old) in enumerate(zip(objects, parents)):
        v, f, t = scene.parts[scene.objects[n][1]]
        sm = scene.vertex_data["sxy"][n][f, 0].mean(axis=1)
        x = v[f]
        size = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
        # light on each cell of an old triangle, spread evenly over its pieces there
        nc = len(e) - 1
        cell = np.clip(np.searchsorted(e, sm, side="right") - 1, 0, nc - 1)
        key = old.astype(np.int64) * nc + cell
        u, inv = np.unique(key, return_inverse=True)
        inv = inv.ravel()
        whole = np.bincount(inv, size)
        m = np.nonzero(a.object == o)[0]
        m = m[(a.s[m] >= lo) & (a.s[m] <= hi)]
        kh = a.triangle[m].astype(np.int64) * nc + np.clip(
            np.searchsorted(e, a.s[m], side="right") - 1, 0, nc - 1)
        i = np.minimum(np.searchsorted(u, kh), len(u) - 1)
        good = u[i] == kh
        flat = np.where(whole > 0, whole, 1.0)
        power.append((np.bincount(i[good], a.power[m][good], len(u)) / flat)[inv])
        photons.append((np.bincount(i[good], a.photons[m][good], len(u)) / flat)[inv])
        if r.patches is not None:
            k, was = base[o]
            new = np.full(max(was.max(), old.max()) + 1, -1)
            new[was] = np.arange(len(was))
            patch.append(r.patches.find_s(r.patches.offset[k] + new[old], sm))
        ok = size > 0
        if scene.unions:
            third = np.full(len(f), 1 / 3)
            for objs, test in scene.unions:
                if n in objs:
                    ok &= ~test(scene, np.full(len(f), n), np.arange(len(f)), third, third)
        corner.append(x[ok])
        tag.append(t[ok])
        power[-1], photons[-1] = power[-1][ok], photons[-1][ok]
        if patch:
            patch[-1] = patch[-1][ok]
    corner, tag = np.concatenate(corner), np.concatenate(tag)
    data = {"power_W_per_m2": np.concatenate(power), "photons_per_s_m2": np.concatenate(photons)}
    title = r.input["title"]
    write_page(out / "light.html", title + ": light", corner, {"power": data["power_W_per_m2"]}, tag,
               scene.tags, {"W/m2": 1.0, "W/mm2": 1e-6})
    if patch:
        patch = np.concatenate(patch)
        for c in r.cases:
            q = {g: np.where(patch >= 0, v[patch], 0.0) for g, v in c.wall.items()}
            total = sum(q.values())
            write_page(out / f"pressure{_name(r, c)}.html", title + ": pressure", corner,
                       {"total": total, **q}, tag, scene.tags)
            data |= {f"p_{g}_Pa{_name(r, c)}": v for g, v in q.items()}
    _vtk(out / "wall.vtk", corner, data)


def _vtk(path, corners, data):
    v, inv = np.unique(np.round(corners.reshape(-1, 3), 9), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 3.0\nShinku\nASCII\nDATASET POLYDATA\n"
                 f"POINTS {len(v)} float\n")
        np.savetxt(fh, v, "%.8g")
        fh.write(f"POLYGONS {len(f)} {4 * len(f)}\n")
        np.savetxt(fh, np.column_stack([np.full(len(f), 3), f]), "%d")
        fh.write(f"CELL_DATA {len(f)}\n")
        for name, q in data.items():
            fh.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            np.savetxt(fh, q, "%.6g")


def _drawings(r) -> dict:
    """The figures by name, each as a function of the axes."""
    from .kosen import plots
    d, edges, up = r.input, _steps(r.input), r.wall.up
    lo, hi = d["wall"]["range"]
    made = {}
    if r.light is None:
        return made
    here = r.light[(r.light.s >= lo) & (r.light.s <= hi)]
    if here.power.sum() > 0:
        cases = {"absorbed": r.light}
        if d["light"]["reflection"]:
            cases = {"direct": r.direct, "absorbed": r.light}
        made = {"power": lambda ax: plots.plot_profile(cases, edges, ax),
                "photons": lambda ax: plots.plot_profile(
                    {f"above {r.light.e_min:g} eV": r.light}, edges, ax, weight="photons"),
                "power_map": lambda ax: plots.plot_unrolled(
                    r.light, edges, np.arange(-180, 181, 4), scene=r.scene, ax=ax, up=up),
                "magnets": lambda ax: plots.plot_origins(here.by_element("element"), ax)}
    for c in r.cases:
        made[f"pressure{_name(r, c)}"] = lambda ax, c=c: _draw_pressure(c, ax)
        made[f"pressure_map{_name(r, c)}"] = lambda ax, c=c: _draw_map(r, c, ax)
    return made


def _draw_pressure(c, ax):
    from .kiryu.plots import plot_pressure
    ax = plot_pressure(c.orbit, ax, title=f"after {c.ampere_hours:g} A h" if c.ampere_hours
                       is not None else None, xlabel="s [m]")
    for name, s0, read, _, _ in c.gauges:
        ax.plot([s0], [read], "o", mfc="white", mec="black")
        ax.annotate(name, (s0, read), xytext=(4, -11), textcoords="offset points", fontsize=8)
    return ax


def _draw_map(r, c, ax):
    from .kiryu.plots import plot_wall_map
    return plot_wall_map(r.patches, sum(c.wall.values()), ax, chamber=r.number)


def check(data, folder, out=None) -> str:
    """Read the files, check names and ranges and draw the wall into ``out``; no SAD, no light."""
    from .kosen.builder import check_wall
    from .kosen.view import write_html
    d = complete(data)
    if "pressure" in d:
        check_pumped(d)
    _read_text(folder, d["lattice"]["file"], "[lattice] file")
    wall, _ = _read_wall(d, folder)
    notes = []
    lit = _lit_range(d, wall, notes)
    for i, q in enumerate(d["surface"], 1):
        if "table" in q:
            _read_text(folder, q["table"], f"[[surface]] {i}")
    for i, q in enumerate(d["gas"], 1):
        if isinstance(q.get("temperature"), str):
            _read_text(folder, q["temperature"], f"[[gas]] {i}")
    lo, hi = d["wall"]["range"]
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        write_html(out / "wall.html", wall, s_range=(lo, hi), title=d["title"])
    found = [str(x) for x in check_wall(wall)]
    text = [f"{d['title']}: the input is complete", f"wall from {lo:g} to {hi:g} m, light from "
            f"{lit[0]:g} to {lit[1]:g} m"]
    if "pressure" in d:
        q = d["pressure"]
        text.append(f"pressure: {q['model']}, {len(_edges(d)) - 1} cells along s, "
                    f"{', '.join(q['gases'])}, {len(d['pump'])} pumps")
    return "\n".join([*text, *(f"note: {x}" for x in notes), *(f"wall: {x}" for x in found[:20]),
                      *([] if out is None else [f"wrote {out / 'wall.html'}"])])


def main(argv=None) -> int:
    """The command ``shinku``."""
    ap = argparse.ArgumentParser(prog="shinku", description="Synchrotron light, gas and pressure "
                                 "of an accelerator from one input file.")
    sub = ap.add_subparsers(dest="command", required=True)
    q = sub.add_parser("run", help="compute what an input file describes")
    q.add_argument("input", help="TOML file, see docs/run.md")
    q.add_argument("-o", "--output", help="folder for the results")
    q.add_argument("--check", action="store_true",
                   help="only read the files, check the input and draw the wall")
    a = ap.parse_args(argv)
    path, t0 = Path(a.input), time.time()
    no_window()

    def say(text):
        print(f"[{time.time() - t0:6.1f} s] {text}", file=sys.stderr, flush=True)

    from .sad.runner import SadError
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        try:
            d = read_input(path)
            out = Path(a.output) if a.output else path.parent / d["output"].get("folder", path.stem)
            if "ring" in d:
                from . import joined as how
            else:
                how = sys.modules[__name__]
            if a.check:
                print(how.check(d, path.parent, out))
                return 0
            r = how.run(d, path.parent, out, say)
            r.notes += dict.fromkeys(str(w.message) for w in notes
                                     if not issubclass(w.category, DeprecationWarning))
            say("writing")
            how.write(r, out, path.parent)
        except (InputError, SadError, OSError) as e:
            print(f"shinku: {e}", file=sys.stderr)
            return 1
    print(how.report(r))
    print(f"\nwrote {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
