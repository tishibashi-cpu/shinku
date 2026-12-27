"""``shinku run`` for two rings that share a chamber, as at an interaction point (docs/run.md).

Each ring has an input file of its own. Its light is traced on its own wall. Then both walls
are put into one frame, what lies inside the other ring's chamber is taken as open, and gas
and pressure are computed for the whole."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import run as single
from .inputfile import InputError, check_pair, check_pumped, read_input, write_toml
from .kosen.scene import Scene
from .kosen.wall import reference_frame, unrolled_table
from .kosen.wall3d import _clip, _UnionTest
from .result import Result, save

STRAIGHT = 1e-4     # [m] that the reference orbit may leave a straight line in the common part


@dataclass(repr=False)
class Joined(Result):
    """What ``run`` computed: ``rings`` {name: ``shinku.run.Run``}. The gas, the pumps and the
    wall pressures in their cases are those of the whole, the orbits and gauges their own."""

    input: dict
    rings: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    folder: object = "."

    def report(self) -> str:
        """Summary of both rings."""
        return report(self)

    def write(self, out):
        """The result files into ``out``: a folder for each ring, and the summary of both."""
        write(self, out, self.folder)

    def _drawings(self) -> dict:
        return _drawings(self)


class _Straight:
    """Frame of a ring's reference orbit in the common part: origin where the rings meet, rows
    x, y, s."""

    def __init__(self, r, s0, half, name):
        t = unrolled_table(r.table) if s0 - half < 0 else r.table
        at = s0 + half * np.array([0.5, -0.99, -0.5, 0.99])
        f = [reference_frame(t, s) for s in at]
        self.s0, self.axes = s0, np.array(f[0][1:])
        self.origin = f[0][0] - (at[0] - s0) * self.axes[2]
        off = max(np.linalg.norm(q[0] - self.origin - (s - s0) * self.axes[2])
                  for s, q in zip(at, f))
        turn = max(np.abs(np.array(q[1:]) - self.axes).max() for q in f) * half
        if max(off, turn) > STRAIGHT:
            raise InputError(f"[join] common: the reference orbit of {name} is not straight within "
                             f"{half:g} m of s = {s0:g} m; choose a smaller value")


class _InOther:
    """Is a hit on the wall of one ring inside the chamber of the other?"""

    def __init__(self, rings, place, half, margin):
        self.rings, self.place, self.half, self.margin = rings, place, half, margin

    def __call__(self, scene, obj, prim, u, v):
        bad = np.zeros(len(obj), dtype=bool)
        for i in (0, 1):
            objects, s0, _, _ = self.rings[i]
            _, there, wall, tubes = self.rings[1 - i]
            m = np.nonzero(np.isin(obj, objects))[0]
            if not len(m):
                continue
            q = scene.interpolate("sxy", obj[m], prim[m], u[m], v[m])
            near = np.abs(q[:, 0] - s0) < self.half
            m, q = m[near], q[near]
            if not len(m):
                continue
            # the frames of the rings differ by a turn about y where they meet
            c, d = self.place
            d = d if i == 0 else -d
            x, s = q[:, 1], q[:, 0] - s0
            x, s = c * x - d * s, d * x + c * s
            for secs in tubes:
                r, w = wall.radius_at(secs, s + there, x, q[:, 2])
                bad[m] |= np.nan_to_num(r, nan=np.inf) < np.nan_to_num(w, nan=0.0) - self.margin
        return bad


def _join(d, runs):
    """Both walls in the frame of the first ring's lattice: the scene, and for each ring the
    function that takes points from its own frame to this one."""
    j, scene = d["join"], Scene()
    angle, half = j["crossing_angle"], float(j["common"])
    c, s = np.cos(angle), np.sin(angle)
    frames = [_Straight(r, q["s"], half, q["name"]) for r, q in zip(runs, d["ring"])]
    a, b = frames
    turned = np.array([c * a.axes[0] - s * a.axes[2], a.axes[1], s * a.axes[0] + c * a.axes[2]])
    turn = b.axes.T @ turned

    def second(x):
        return a.origin + (x - b.origin) @ turn

    places, rings = [lambda x: x, second], []
    for r, q, place in zip(runs, d["ring"], places):
        own, *r.gas_parent = single._gas_wall(r)
        r.first = len(scene.objects)
        tags = np.array([scene.tag(t) for t, _ in sorted(own.tags.items(), key=lambda z: z[1])])
        for o, ob in enumerate(own.objects):
            v, f, t = own.parts[ob[1]]
            n = scene.add_mesh(place(v), f, tags[t])
            scene.vertex_data.setdefault("sxy", {})[n] = own.vertex_data["sxy"][o]
            scene.chambers[n] = own.chambers[o]
        for objs, test in own.unions:
            scene.add_union([o + r.first for o in objs],
                            _UnionTest(test.wall, {o + r.first: x for o, x in test.rings_of.items()}))
        wall = r.wall.unrolled(r.table.s[-1]) if q["s"] - half < 0 else r.wall
        tubes = [_clip(x, q["s"] - half, q["s"] + half) for _, x in wall.tubes()
                 if x[-1].s > q["s"] - half and x[0].s < q["s"] + half]
        rings.append((np.arange(r.first, len(scene.objects)), q["s"], wall,
                      [x for x in tubes if len(x) > 1]))
    scene.add_union(np.concatenate([x[0] for x in rings]), _InOther(rings, (c, s), half, j["margin"]))
    return scene, places


def _inputs(d, folder):
    """[(input, folder)] of the two rings."""
    out = []
    for q in d["ring"]:
        p = single._path(folder, q["file"])
        try:
            x = read_input(p)
        except (InputError, OSError) as e:
            raise InputError(f"[[ring]] {q['name']}, {q['file']}: {e}") from e
        if "ring" in x:
            raise InputError(f"[[ring]] {q['name']}: {q['file']} joins rings itself")
        out.append((x, p.parent))
    check_pair(d, *(x for x, _ in out))
    check_pumped(*(x for x, _ in out))
    return out


def run(data, folder=".", out=None, say=None, known: Joined = None) -> Joined:
    """Compute what an input with two [[ring]] describes (``read_input``). out: folder of an
    earlier run whose light may be used again, or known: its result."""
    say = say or (lambda text: None)
    r = Joined(data, folder=folder)
    for q, (x, where) in zip(data["ring"], _inputs(data, folder)):
        r.rings[q["name"]] = single._lit(x, where, None if out is None else Path(out) / q["name"],
                                         lambda text, n=q["name"]: say(f"{n}: {text}"),
                                         known and known.rings.get(q["name"]))
    runs = list(r.rings.values())
    scene, places = _join(data, runs)
    single._gas(runs, say, scene, list(r.rings), places)
    return r


def report(r: Joined) -> str:
    """Summary of both rings."""
    j, names = r.input["join"], list(r.rings)
    out = [r.input["title"], "", " and ".join(
        f"{q['name']} at s = {q['s']:g} m" for q in r.input["ring"])
        + f" meet at {1e3 * j['crossing_angle']:g} mrad"]
    for name, x in r.rings.items():
        out += ["", f"---- {name}: {x.input['title']}", *single._report_light(x)]
    for cases in zip(*(x.cases for x in r.rings.values())):
        for name, x, c in zip(names, r.rings.values(), cases):
            head = single._report_pressure(x, c)
            out += ["", f"---- {name}: {head[1]}", *head[2:]]
        out += ["", "---- both rings", *single._report_gas(cases[0])]
    notes = dict.fromkeys([*r.notes, *(f"{n}: {t}" for n, x in r.rings.items() for t in x.notes)])
    return "\n".join([*out, *([""] if notes else []), *(f"note: {t}" for t in notes)])


def write(r: Joined, out, folder="."):
    """The result files: a folder for each ring, and the summary of both."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(json.dumps(r.input))
    for q, x in zip(d["ring"], r.rings.values()):
        single.write(x, out / q["name"], x.folder)
        q["file"] = os.path.join(q["name"], "input.toml")
    d["output"].pop("folder", None)
    (out / "input.toml").write_text(write_toml(d), encoding="utf-8")
    (out / "report.txt").write_text(report(r) + "\n", encoding="utf-8")
    if d["output"]["figures"]:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            return
        save(_drawings(r), out, bbox_inches="tight")


def _drawings(r) -> dict:
    """Both beams against the distance from the place where they meet, for each dose."""
    from .kiryu.plots import plot_pressure

    def draw(cases, ax):
        rows = list(zip(r.input["ring"], cases))
        ax = plot_pressure({f"beam of {q['name']}": (c.orbit.s - q["s"], c.orbit.total)
                            for q, c in rows}, ax, xlabel="s from the crossing [m]",
                           title=", ".join(f"{q['name']} after {c.ampere_hours:g} A h"
                                           for q, c in rows if c.ampere_hours is not None) or None)
        for (q, c), line in zip(rows, ax.get_lines()):
            for name, s0, read, _, _ in c.gauges:
                ax.plot([s0 - q["s"]], [read], "o", mfc="white", mec=line.get_color())
                ax.annotate(name, (s0 - q["s"], read), xytext=(4, -11), textcoords="offset points",
                            fontsize=8)
        return ax

    first = next(iter(r.rings.values()))
    return {f"pressure{single._name(first, cases[0])}": lambda ax, c=cases: draw(c, ax)
            for cases in zip(*(x.cases for x in r.rings.values()))}


def check(data, folder, out=None) -> str:
    """``shinku run --check`` for both rings; whether the walls meet is only seen in the run."""
    text = [f"{data['title']}: two rings, crossing angle "
            f"{1e3 * data['join']['crossing_angle']:g} mrad"]
    for q, (x, where) in zip(data["ring"], _inputs(data, folder)):
        text += ["", f"---- {q['name']}",
                 single.check(x, where, None if out is None else Path(out) / q["name"])]
    return "\n".join(text)
