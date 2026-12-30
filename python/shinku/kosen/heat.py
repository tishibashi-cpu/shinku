"""Temperature of chamber parts heated by synchrotron light (steady state).

A part is described by blocks, in x, y, z (``HeatModel("box")``) or in r, phi,
z (``HeatModel("cylinder")``). Faces are insulated unless they are cooled::

    m = HeatModel("box", cell=1.5e-3)
    m.add("gasket", 390, (0, 1e-3), (0, 40e-3), (0, 20e-3))
    m.add("flange", 320, (1e-3, 30e-3), (0, 40e-3), (0, 20e-3))
    m.contact("gasket", "flange", 3e4)
    m.cool(9000, 0, 30e-3)                       # the face at x = 30 mm
    m.refine(0, 0.0, 0.05e-3)                    # small cells near x = 0
    m.heat(points, power)                        # where the light is absorbed
    r = m.solve()
    print(r)

All lengths are in m, angles in rad, powers in W. Temperatures are rises above
the water (or the temperature given to ``cool``); with one water temperature
they are proportional to the power, thus to the beam current.

Method: finite volumes. The cells follow the block boundaries, are small where
``refine`` asks for it and grow away from there. The heat flowing between two
cells is that of one-dimensional conduction between their centres, with the
resistances of contacts and water films in series. Heat is conserved
exactly. Light is absorbed at the surface; the conductivity does not depend on
the temperature; there is no radiation.

``wall_load`` gives position and power of the light from ``direct_light`` or
``reflect_light``. ``thin_shell`` is a series solution for a thin cylinder
heated at its edge. scipy is needed; pyamg, if installed, makes large models
much faster.
"""

from __future__ import annotations

import base64
import html
import itertools
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TWO_PI = 2 * math.pi

# Typical thermal conductivities near 20 C [W/m/K]; use the data of the real
# material where it matters. Copper: product data for C10200, 383 to 391 (the fit
# of NIST for OFHC copper with RRR = 100 gives 397). Chromium copper: product data
# for C18200, 320 to 324; it depends on the heat treatment. The others: fits of NIST
# (trc.nist.gov/cryogenics) for 6061-T6, 6063-T5 and 304/316 at 293 K.
CONDUCTIVITY = {
    "copper": 390.0,
    "chromium copper": 320.0,
    "aluminum 6061": 155.0,
    "aluminum 6063": 201.0,
    "stainless steel": 15.0,
}


# ---- light on the wall --------------------------------------------------------

@dataclass
class WallLoad:
    """Absorbed power [W] at the wall coordinates s, x, y [m] of the lattice."""
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    power: np.ndarray

    def __len__(self):
        return len(self.s)

    def __getitem__(self, mask) -> "WallLoad":
        return WallLoad(self.s[mask], self.x[mask], self.y[mask], self.power[mask])


def wall_load(light, scene) -> WallLoad:
    """Position and absorbed power of light on a wall made by
    ``Wall3D.to_scene``. light: ``Hits`` of ``direct_light`` (all of it is
    absorbed) or the result of ``reflect_light`` (first and later hits).
    Light on parts of the scene without wall coordinates is left out, with
    a warning."""
    parts = [light.first, light] if hasattr(light, "first") else [light]
    sxy = np.concatenate([scene.interpolate("sxy", q.object, q.triangle, q.u, q.v)
                          for q in parts])
    p = np.concatenate([q.power for q in parts])
    ok = np.isfinite(sxy[:, 0])
    if p[~ok].sum() > 0:
        warnings.warn(f"{p[~ok].sum():.4g} W on parts without wall coordinates are left out",
                      stacklevel=2)
    return WallLoad(*sxy[ok].T, p[ok])


# ---- model --------------------------------------------------------------------

def _interval(q, what):
    a, b = (float(v) for v in q)
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise ValueError(f"{what}: {a:g} to {b:g} is not a range")
    return a, b


@dataclass
class _Cooling:
    name: str
    h: float
    planes: list          # (axis, position)
    box: list             # range or None per axis
    temperature: float


class HeatModel:
    """Blocks, cooling and heat; ``solve`` gives the temperature.

    kind: "box" (x, y, z) or "cylinder" (r, phi, z; r > 0; closed around if
    phi covers 2 pi). cell: largest cell size, one number or one per axis
    (for a cylinder three: m, rad, m). growth: how fast cells may grow away
    from the refined places (size per distance). mirror: axis with a mirror
    plane at 0. The model then has only the positive half; heat at negative
    positions is moved there. All powers, given and returned, are those of
    both halves together."""

    def __init__(self, kind="box", cell=2e-3, growth=0.2, mirror=None):
        if kind not in ("box", "cylinder"):
            raise ValueError(f"unknown kind {kind!r}")
        if kind == "cylinder" and np.ndim(cell) == 0:
            raise ValueError("a cylinder needs three cell sizes (r [m], phi [rad], z [m])")
        if mirror not in ((None, 0, 1, 2) if kind == "box" else (None, 1, 2)):
            raise ValueError(f"no mirror plane possible for axis {mirror!r}")
        self.kind, self.mirror, self.growth = kind, mirror, float(growth)
        self.cell = [float(v) for v in np.broadcast_to(cell, 3)]
        if min(self.cell) <= 0 or self.growth < 0:
            raise ValueError("cell must be positive and growth not negative")
        self.blocks, self.contacts, self.cooling = [], {}, []
        self.refinements, self.points, self.areas = [], [], []

    # -- description

    def add(self, name, k, a, b, c) -> "HeatModel":
        """A block of conductivity k [W/m/K] over the ranges a, b, c of the
        three axes. A later block replaces earlier ones where they overlap.
        Blocks of one name are one part."""
        if name is not None and not (math.isfinite(k) and k > 0):
            raise ValueError(f"conductivity {k}")
        box = [_interval(q, name or "removed block") for q in (a, b, c)]
        if self.kind == "cylinder":
            if box[0][0] <= 0:
                raise ValueError("a cylinder starts at r > 0")
            if box[1][1] - box[1][0] > TWO_PI + 1e-9:
                raise ValueError("phi covers more than 2 pi")
        if self.mirror is not None and box[self.mirror][0] < 0:
            raise ValueError("with a mirror plane, blocks are given for the positive half")
        self.blocks.append((name, float(k), box))
        return self

    def remove(self, a, b, c) -> "HeatModel":
        """Take the material out of a block."""
        return self.add(None, 0.0, a, b, c)

    def contact(self, one, other, h) -> "HeatModel":
        """Heat transfer coefficient [W/m^2/K] of the contact between two
        parts; without it they are one piece."""
        if not h > 0 or one == other:
            raise ValueError("a contact needs two different parts and h > 0")
        self.contacts[frozenset((one, other))] = float(h)
        return self

    def cool(self, h, axis, at, a=None, b=None, c=None, name=None,
             temperature=0.0) -> "HeatModel":
        """Cool the free faces at the position `at` of an axis, within the
        ranges a, b, c of the axes (None: everywhere). h: heat transfer
        coefficient [W/m^2/K], or math.inf for a fixed temperature."""
        box = [None if q is None else _interval(q, "cooling") for q in (a, b, c)]
        return self._cool(h, [(axis, float(at))], box, name, temperature)

    def channel(self, h, a, b, c, name=None, temperature=0.0, fins=()) -> "HeatModel":
        """A rectangular cooling channel: the block is removed and the faces
        around it are cooled. fins: blocks (part, k, a, b, c) that stay inside
        the channel; their faces are cooled as well. Where the channel ends at the
        border of the material added so far it is open: the ends of the fins there
        are not cooled."""
        solid = [q for n, _, q in self.blocks if n is not None]
        ends = [{f(q[i][j] for q in solid) for j, f in ((0, min), (1, max))} if solid else set()
                for i in range(3)]
        self.remove(a, b, c)
        box = self.blocks[-1][2]
        planes = [(i, x) for i in range(3) for x in box[i] if not fins or x not in ends[i]]
        for fin in fins:
            self.add(*fin)
            inner = self.blocks[-1][2]
            if any(p < q or r > s for (p, r), (q, s) in zip(inner, box)):
                raise ValueError("a fin must be inside its channel")
            planes += [(i, x) for i in range(3) for x in inner[i] if x not in ends[i]]
        return self._cool(h, list(dict.fromkeys(planes)), box, name, temperature)

    def _cool(self, h, planes, box, name, temperature):
        if not h > 0:
            raise ValueError("the heat transfer coefficient must be positive")
        name = name or f"cooling {len(self.cooling) + 1}"
        if name in [q.name for q in self.cooling]:
            raise ValueError(f"two coolings are called {name!r}")
        self.cooling.append(_Cooling(name, float(h), planes, box, float(temperature)))
        return self

    def refine(self, axis, at, size) -> "HeatModel":
        """Cells of this size at a position, or a range, of an axis."""
        lo, hi = (at, at) if np.ndim(at) == 0 else at
        if not size > 0 or hi < lo:
            raise ValueError("refine needs size > 0 and an ordered range")
        self.refinements.append((axis, float(lo), float(hi), float(size)))
        return self

    def heat(self, points, power, tol=1e-5) -> "HeatModel":
        """Heat absorbed at points (n, 3) on the surface. Each goes to the
        nearest free face, which must be within tol [m]. The result reports
        what lies outside the model (``outside``) and what is inside its
        limits but on no face (``missed``, with a warning)."""
        x = np.array(points, dtype=float).reshape(-1, 3)
        p = np.array(np.broadcast_to(np.asarray(power, dtype=float), len(x)))
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(p))):
            raise ValueError("positions and powers must be finite")
        self.points.append((x, p, float(tol)))
        return self

    def heat_area(self, power, axis, at, a=None, b=None, c=None) -> "HeatModel":
        """Power spread evenly over the free faces at a position of an axis,
        within the ranges a, b, c."""
        box = [None if q is None else _interval(q, "heated area") for q in (a, b, c)]
        self.areas.append((float(power), axis, float(at), box))
        return self

    # -- solution

    def _edges(self, axis, scale):
        fixed = [v for _, _, box in self.blocks for v in box[axis]]
        lo, hi = min(fixed), max(fixed)
        for q in self.cooling:
            fixed += list(q.box[axis] or ()) + [x for i, x in q.planes if i == axis]
        for _, i, x, box in self.areas:
            fixed += list(box[axis] or ()) + ([x] if i == axis else [])
        same = 1e-9 * (hi - lo)
        fixed = np.unique([v for v in fixed if lo <= v <= hi])
        fixed = fixed[np.r_[True, np.diff(fixed) > same]]
        ref = [q[1:] for q in self.refinements if q[0] == axis]

        def size(x):
            return scale * min([self.cell[axis]] + [
                h + self.growth * max(a - x, 0.0, x - b) for a, b, h in ref])

        out = [fixed[0]]
        for x0, x1 in zip(fixed, fixed[1:]):
            # number of cells from x0 to x: the integral of dx / size(x)
            x, n = [x0], [0.0]
            while x[-1] < x1:
                h = size(x[-1])
                ahead = [a - x[-1] for a, _, _ in ref if a > x[-1] + 1e-3 * h]
                step = min([0.1 * h, x1 - x[-1]] + ahead)
                x.append(x1 if step >= x1 - x[-1] else x[-1] + step)
                n.append(n[-1] + (x[-1] - x[-2]) / size(0.5 * (x[-1] + x[-2])))
            m = max(1, math.ceil(n[-1] - 1e-6))
            out += list(np.interp(np.linspace(0, n[-1], m + 1)[1:-1], n, x)) + [x1]
        return np.array(out)

    def solve(self, scale=1.0, check=True, tol=1e-9) -> "HeatResult":
        """Steady temperature. scale: factor on all cell sizes. check: solve
        also with cells twice as large, and give the change of the highest
        temperature (``grid_change``). tol: of the linear solver."""
        if not any(n is not None for n, _, _ in self.blocks):
            raise ValueError("the model has no blocks")
        if not self.cooling:
            raise ValueError("nothing is cooled")
        r = _Solver(self, scale).solve(tol)
        if check:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r.grid_change = r.peak().T - _Solver(self, 2 * scale).solve(tol).peak().T
        return r


@dataclass
class Peak:
    """The hottest place."""

    T: float                 # [K]
    position: tuple          # in the coordinates of the model
    part: str


@dataclass
class HeatResult:
    """Temperatures and heat, result of ``HeatModel.solve``."""

    edges: list              # cell boundaries of the three axes
    T: np.ndarray            # temperature of the cells, nan outside the material
    part: np.ndarray         # index into `names`, -1 outside
    names: list
    heat_in: float           # [W]
    heat_out: dict           # to each cooling [W]
    outside: float           # heat at points outside the model [W]
    missed: float            # heat inside the limits of the model but on no face [W]
    power: dict              # heat absorbed by each part [W]
    grid_change: float = math.nan      # peak minus that with cells twice as large [K]
    _faces: tuple = field(default=None, repr=False)     # heated: T, positions, part
    kind: str = "box"
    mirror: int | None = None

    @property
    def centers(self) -> list:
        """Centres of the cells along the three axes."""
        return [0.5 * (e[1:] + e[:-1]) for e in self.edges]

    @property
    def balance(self) -> float:
        """Heat that is not accounted for, relative to the heat."""
        q = sum(self.heat_out.values()) - self.heat_in
        return q / self.heat_in if self.heat_in else q

    def peak(self, name=None, surface=False) -> Peak:
        """Highest temperature of a part, or of all, at the centres of the
        cells. surface: also on the heated faces, half a cell further out; only
        for heat that is smooth from cell to cell, such as that of
        ``heat_area`` (single photons in small cells give false peaks)."""
        if name is not None and name not in self.names:
            raise ValueError(f"no part is called {name!r}")
        i = None if name is None else self.names.index(name)
        t = np.where(self.part >= 0 if i is None else self.part == i, self.T, -np.inf)
        k = np.unravel_index(int(np.argmax(t)), t.shape)
        best = Peak(float(t[k]), tuple(float(c[j]) for c, j in zip(self.centers, k)),
                    self.names[self.part[k]])
        tf, pos, part = self._faces
        if not surface:
            return best
        m = np.ones(len(tf), dtype=bool) if i is None else part == i
        if m.any():
            j = int(np.argmax(np.where(m, tf, -np.inf)))
            if tf[j] > best.T:
                best = Peak(float(tf[j]), tuple(float(v) for v in pos[j]), self.names[part[j]])
        return best

    def at(self, points) -> np.ndarray:
        """Temperature of the cells that contain the points (nan outside)."""
        x = np.asarray(points, dtype=float).reshape(-1, 3)
        k, ok = [], np.ones(len(x), dtype=bool)
        for i, e in enumerate(self.edges):
            ok &= (x[:, i] >= e[0]) & (x[:, i] <= e[-1])
            k.append(np.clip(np.searchsorted(e, x[:, i], side="right") - 1, 0, len(e) - 2))
        return np.where(ok, self.T[tuple(k)], np.nan)

    def save(self, path):
        """Temperatures, parts and cell boundaries into a NumPy file (npz)."""
        np.savez_compressed(path, T=self.T, part=self.part, names=np.array(self.names),
                            **{f"edges{i}": e for i, e in enumerate(self.edges)})

    def write_vtk(self, path):
        """The temperature and the part of every cell for ParaView and similar programs
        (binary legacy VTK, structured grid; empty cells have part -1 and T nan)."""
        a, b, c = np.meshgrid(*self.edges, indexing="ij")
        if self.kind == "cylinder":
            a, b = a * np.cos(b), a * np.sin(b)
        points = np.stack([v.ravel(order="F") for v in (a, b, c)], axis=1)
        n = [len(e) for e in self.edges]
        with open(path, "wb") as fh:
            fh.write(("# vtk DataFile Version 3.0\nShinku/Kosen temperature\nBINARY\n"
                      "DATASET STRUCTURED_GRID\nDIMENSIONS {} {} {}\n".format(*n)
                      + f"POINTS {len(points)} float\n").encode())
            fh.write(points.astype(">f4").tobytes())
            fh.write(f"\nCELL_DATA {self.T.size}\n".encode())
            for name, kind, v in (("T", "float", self.T.astype(">f4")),
                                  ("part", "int", self.part.astype(">i4"))):
                fh.write(f"SCALARS {name} {kind} 1\nLOOKUP_TABLE default\n".encode())
                fh.write(v.ravel(order="F").tobytes() + b"\n")

    def write_html(self, path, title="Temperature", scale=1.0, offset=0.0, unit="K",
                   marks=None, axes=None, up=1, cuts=(None, None, None), view=(35, 25, 1.0),
                   left_handed=False):
        """A page with the temperature in 3D: turn it, cut it along the three axes, hide
        parts, read values. It needs no network.

        Shown is (T - offset) * scale in this unit, for example 1 / current and "K/A".
        marks: {text: position}. up: the axis (0, 1, 2) that points upwards. cuts: range
        per axis that is shown at first. view: azimuth and elevation of the camera [deg]
        and zoom. left_handed: the axes of the model are a left-handed system; without it
        such a model is drawn as its mirror image. The page contains the shape of the model."""
        t = (self.T - offset) * scale
        ok = self.part >= 0
        lo, hi = float(t[ok].min()), float(t[ok].max())
        hi = hi if hi > lo else lo + 1.0
        if len(self.names) > 255:
            raise ValueError("more than 255 parts")
        q = np.full(t.shape, 65535, dtype="<u2")
        q[ok] = np.round((t[ok] - lo) / (hi - lo) * 65534)
        cylinder = self.kind == "cylinder"
        data = dict(
            edges=[[float(f"{v:.9g}") for v in e] for e in self.edges], lo=lo, hi=hi,
            T=base64.b64encode(q.tobytes()).decode(),
            part=base64.b64encode(np.where(ok, self.part, 255).astype("u1").tobytes()).decode(),
            left=bool(left_handed), names=list(self.names), kind=self.kind, mirror=self.mirror,
            unit=unit, quantity=f"T [{unit}]", up=int(up), view=list(view),
            around=bool(cylinder and np.ptp(self.edges[1]) > TWO_PI - 1e-6),
            axes=list(axes or (("r", "phi", "z") if cylinder else ("x", "y", "z"))),
            cuts=[None if c is None else [float(v) for v in c] for c in cuts],
            marks=[[str(n), *(float(v) for v in p)] for n, p in (marks or {}).items()])
        page = Path(__file__).with_name("heat.html").read_text(encoding="utf-8")
        page = page.replace("__TITLE__", html.escape(title))
        text = json.dumps(data).replace("</", "<\\/")
        Path(path).write_text(page.replace("__DATA__", text), encoding="utf-8")

    def __str__(self):
        out = [f"{int((self.part >= 0).sum())} cells, {self.heat_in:.4g} W absorbed "
               f"(balance {self.balance:.1e})"]
        for n in self.names:
            p = self.peak(n)
            at = ", ".join(f"{v:.4g}" for v in p.position)
            out.append(f"  {n}: {self.power[n]:.4g} W, highest {p.T:.3f} K at ({at})")
        out += [f"  to {n}: {q:.4g} W" for n, q in self.heat_out.items()]
        if self.outside or self.missed:
            out.append(f"  not used: {self.outside:.4g} W outside the model, "
                       f"{self.missed:.4g} W on no face")
        if math.isfinite(self.grid_change):
            out.append(f"  change of the highest temperature from cells twice as large: "
                       f"{self.grid_change:+.3f} K")
        return "\n".join(out)


class _Solver:
    def __init__(self, model: HeatModel, scale):
        self.m = model
        self.e = [model._edges(i, scale) for i in range(3)]
        self.shape = tuple(len(e) - 1 for e in self.e)
        c = [0.5 * (e[1:] + e[:-1]) for e in self.e]
        self.names = list(dict.fromkeys(n for n, _, _ in model.blocks if n is not None))
        self.part = np.full(self.shape, -1)
        self.k = np.zeros(self.shape)
        for n, k, box in model.blocks:
            sel = np.ix_(*[(x > a) & (x < b) for x, (a, b) in zip(c, box)])
            self.part[sel] = -1 if n is None else self.names.index(n)
            self.k[sel] = k
        self.solid = self.part >= 0
        self.c = c
        phi = self.e[1]
        self.around = model.kind == "cylinder" and phi[-1] - phi[0] > TWO_PI - 1e-9
        if self.around and model.mirror == 1:
            raise ValueError("with a mirror plane in phi, give phi from 0 to pi")

    # -- geometry of cells; arrays that broadcast to the shape of the grid

    def _along(self, axis, v):
        return np.reshape(v, [-1 if i == axis else 1 for i in range(3)])

    def _half(self, axis, side):
        """Conductance / k between the centre of a cell and its lower (0) or
        upper (1) face."""
        d = [self._along(i, np.diff(e)) for i, e in enumerate(self.e)]
        if self.m.kind == "box":
            i, j = [q for q in range(3) if q != axis]
            return d[i] * d[j] / (0.5 * d[axis])
        r0, r1 = (self._along(0, v) for v in (self.e[0][:-1], self.e[0][1:]))
        rc = 0.5 * (r0 + r1)
        if axis == 0:
            return d[1] * d[2] / (np.log(r1 / rc) if side else np.log(rc / r0))
        if axis == 1:
            return d[2] * np.log(r1 / r0) / (0.5 * d[1])
        return 0.5 * (r1**2 - r0**2) * d[1] / (0.5 * d[2])

    def _area(self, axis, side):
        d = [self._along(i, np.diff(e)) for i, e in enumerate(self.e)]
        i, j = [q for q in range(3) if q != axis]
        if self.m.kind == "box" or axis == 1:
            return d[i] * d[j]
        if axis == 0:
            return self._along(0, self.e[0][1:] if side else self.e[0][:-1]) * d[1] * d[2]
        r = self.e[0]
        return self._along(0, 0.5 * (r[1:]**2 - r[:-1]**2)) * d[1]

    def _free(self, axis):
        """Faces between material and vacuum, in an array with one more entry
        along the axis: 1 if the material is below the face, -1 if above."""
        s = np.moveaxis(self.solid, axis, 0).astype(int)
        wrap = self.around and axis == 1
        end = np.zeros_like(s[:1])
        below = np.concatenate([s[-1:] if wrap else end, s])
        above = np.concatenate([s, s[:1] if wrap else end])
        f = below - above
        if wrap:
            f[-1] = 0                       # the same face as the first
        if self.m.mirror == axis:
            if abs(self.e[axis][0]) < 1e-12:
                f[0] = 0
            if self.m.kind == "cylinder" and axis == 1 and abs(self.e[1][-1] - math.pi) < 1e-9:
                f[-1] = 0
        return np.moveaxis(f, 0, axis)

    def _select(self, axis, at, box):
        """(cell index arrays, side) of free faces on a plane within a box."""
        i = int(np.argmin(np.abs(self.e[axis] - at)))
        out = []
        if abs(self.e[axis][i] - at) > 1e-9 * (self.e[axis][-1] - self.e[axis][0]):
            return out
        f = np.moveaxis(self.free[axis], axis, 0)[i].copy()
        others = [j for j in range(3) if j != axis]
        for pos, j in enumerate(others):
            if box[j] is not None:
                keep = (self.c[j] > box[j][0]) & (self.c[j] < box[j][1])
                f *= keep[:, None] if pos == 0 else keep[None, :]
        for side in (0, 1):
            a, b = np.nonzero(f == (1 if side else -1))
            if len(a):
                cell = [None] * 3
                cell[others[0]], cell[others[1]] = a, b
                cell[axis] = np.full(len(a), (i - side) % self.shape[axis])
                out.append((tuple(cell), side))
        return out

    # -- heat

    def _metric(self, x):
        """Length per unit of each coordinate at the points x."""
        g = np.ones((len(x), 3))
        if self.m.kind == "cylinder":
            g[:, 1] = x[:, 0]
        return g

    def _deposit(self, x, p, tol):
        """Heat of points to the nearest free faces."""
        x = x.copy()
        if self.m.mirror is not None:
            x[:, self.m.mirror] = np.abs(x[:, self.m.mirror])
        if self.m.kind == "cylinder":
            lo = self.e[1][0]
            q = lo + np.mod(x[:, 1] - lo, TWO_PI)
            # just below the start of the range, not a full turn above it
            x[:, 1] = np.where(q > lo + TWO_PI - 1e-9, lo, q)
        g = self._metric(x)
        gone = np.zeros(len(x), dtype=bool)
        for i, e in enumerate(self.e):
            gone |= np.maximum(e[0] - x[:, i], x[:, i] - e[-1]) * g[:, i] > tol
        best = np.full(len(x), np.inf)
        cell = np.zeros((len(x), 3), dtype=int)
        face = np.zeros((len(x), 2), dtype=int)               # axis, side
        for shift in itertools.product((0, -1, 1), repeat=2):
            todo = np.nonzero(~gone & (np.isinf(best) if any(shift) else True))[0]
            if len(todo) == 0:
                break
            for axis in range(3):
                others = [j for j in range(3) if j != axis]
                d2, k = np.zeros(len(todo)), np.zeros((len(todo), 3), dtype=int)
                for j, sh in zip(others, shift):
                    e, v = self.e[j], x[todo, j]
                    k[:, j] = np.clip(np.searchsorted(e, v + sh * tol / g[todo, j], "right") - 1,
                                      0, len(e) - 2)
                    d2 += (np.maximum(np.maximum(e[k[:, j]] - v, v - e[k[:, j] + 1]), 0)
                           * g[todo, j])**2
                f = self.free[axis]
                for i in np.nonzero(np.any(f != 0, axis=tuple(others)))[0]:
                    near = d2 + ((x[todo, axis] - self.e[axis][i]) * g[todo, axis])**2
                    q = np.nonzero((near <= tol**2) & (near < best[todo]))[0]
                    k[:, axis] = i
                    s = f[tuple(k[q].T)]
                    q, s = q[s != 0], s[s != 0]
                    t = todo[q]
                    best[t] = near[q]
                    cell[t] = k[q]
                    cell[t, axis] = (i - (s > 0)) % self.shape[axis]
                    face[t] = np.stack([np.full(len(t), axis), s > 0], axis=1)
        ok = np.isfinite(best)
        for axis, side in itertools.product(range(3), (0, 1)):
            q = ok & (face[:, 0] == axis) & (face[:, 1] == side)
            np.add.at(self.q[axis, side], tuple(cell[q].T), p[q])
        return float(p[gone].sum()), float(p[~gone & ~ok].sum())

    # -- equations

    def solve(self, tol) -> HeatResult:
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components

        m = self.m
        share = 1.0 if m.mirror is None else 0.5      # heat of the modelled half
        self.free = [self._free(i) for i in range(3)]
        self.q = {f: np.zeros(self.shape) for f in itertools.product(range(3), (0, 1))}
        outside = missed = 0.0
        for x, p, near in m.points:
            a, b = self._deposit(x, share * p, near)
            outside, missed = outside + a, missed + b
        for p, axis, at, box in m.areas:
            sel = self._select(axis, at, box)
            if not sel:
                raise ValueError(f"no free face at {at:g} of axis {axis} to heat")
            area = [np.broadcast_to(self._area(axis, side), self.shape)[cell]
                    for cell, side in sel]
            total = sum(a.sum() for a in area)
            for (cell, side), a in zip(sel, area):
                self.q[axis, side][cell] += share * p * a / total
        if missed != 0:
            warnings.warn(f"{missed / share:.4g} W are inside the limits of the model but on no "
                          "free face", stacklevel=3)
        heat = sum(self.q.values())

        n = int(self.solid.sum())
        index = np.full(self.shape, -1)
        index[self.solid] = np.arange(n)
        rows, cols, vals = [], [], []
        diag, rhs = np.zeros(n), heat[self.solid].copy()
        with np.errstate(divide="ignore"):
            for axis in range(3):
                up = 1 / (self._half(axis, 1) * self.k)       # resistances of half cells
                lo = 1 / (self._half(axis, 0) * self.k)
                area = np.broadcast_to(self._area(axis, 1), self.shape)
                a = [np.moveaxis(v, axis, 0) for v in (index, up, self.part, area)]
                b = [np.moveaxis(v, axis, 0) for v in (index, lo, self.part)]
                if self.around and axis == 1:
                    b = [np.roll(v, -1, axis=0) for v in b]
                else:
                    a, b = [v[:-1] for v in a], [v[1:] for v in b]
                ok = (a[0] >= 0) & (b[0] >= 0)
                if self.around and axis == 1 and self.shape[1] == 1:
                    ok[:] = False
                i, j = a[0][ok], b[0][ok]
                r = a[1][ok] + b[1][ok]
                for pair, h in m.contacts.items():
                    q = [self.names.index(v) for v in pair if v in self.names]
                    if len(q) < 2:
                        raise ValueError(f"contact of parts that do not exist: {sorted(pair)}")
                    at = ((a[2][ok] == q[0]) & (b[2][ok] == q[1])) | \
                         ((a[2][ok] == q[1]) & (b[2][ok] == q[0]))
                    r[at] += 1 / (h * a[3][ok][at])
                rows += [i, j]
                cols += [j, i]
                vals += [-1 / r, -1 / r]
                diag += np.bincount(i, 1 / r, n) + np.bincount(j, 1 / r, n)
        links, film = [], []                # film: d(conductance) / d(h) of the cooled faces
        used = {f: np.zeros(self.shape, dtype=bool) for f in self.q}
        for w in m.cooling:
            cells, cond, by_h = [], [], []
            for axis, at in w.planes:
                for cell, side in self._select(axis, at, w.box):
                    if used[axis, side][cell].any():
                        raise ValueError(f"{w.name}: a face is cooled twice")
                    used[axis, side][cell] = True
                    half = np.broadcast_to(self._half(axis, side), self.shape)[cell]
                    area = np.broadcast_to(self._area(axis, side), self.shape)[cell]
                    cells.append(index[cell])
                    cond.append(1 / (1 / (half * self.k[cell]) + 1 / (w.h * area)))
                    by_h.append((cond[-1] / w.h)**2 / area)
            if not cells:
                raise ValueError(f"{w.name}: there is no free face to cool")
            i, g = np.concatenate(cells), np.concatenate(cond)
            diag += np.bincount(i, g, n)
            rhs += np.bincount(i, g * w.temperature, n)
            links.append((w, i, g))
            film.append(np.concatenate(by_h))
        rows, cols, vals = (np.concatenate(v) for v in (rows, cols, vals))
        a = sp.csr_matrix((np.r_[vals, diag], (np.r_[rows, np.arange(n)],
                                               np.r_[cols, np.arange(n)])), shape=(n, n))
        pieces, label = connected_components(a, directed=False)
        cold = np.setdiff1d(np.arange(pieces), label[np.concatenate([i for _, i, _ in links])])
        if len(cold):
            bad = sorted({self.names[v] for v in self.part[self.solid][np.isin(label, cold)]})
            raise ValueError(f"no way for the heat from {', '.join(bad)} to any cooling")
        t = _linear(a, rhs, tol)
        self.system = a, t, links, film, share      # for shinku.research.heat

        temp = np.full(self.shape, np.nan)
        temp[self.solid] = t
        faces = [], [], []
        for (axis, side), q in self.q.items():
            cell = np.nonzero(q)
            if len(cell[0]) == 0:
                continue
            half = np.broadcast_to(self._half(axis, side), self.shape)[cell]
            faces[0].append(temp[cell] + q[cell] / (half * self.k[cell]))
            pos = np.stack([self.c[i][cell[i]] for i in range(3)], axis=1)
            pos[:, axis] = self.e[axis][cell[axis] + side]
            faces[1].append(pos)
            faces[2].append(self.part[cell])
        faces = tuple(np.concatenate(v) if v else np.zeros((0,) + s)
                      for v, s in zip(faces, ((), (3,), ())))
        return HeatResult(
            self.e, temp, self.part, self.names, float(heat.sum()) / share,
            {w.name: float((g * (t[i] - w.temperature)).sum()) / share for w, i, g in links},
            outside / share, missed / share,
            {v: float(heat[self.part == i].sum()) / share for i, v in enumerate(self.names)},
            _faces=faces, kind=self.m.kind, mirror=self.m.mirror)


def _linear(a, b, tol):
    """Solution of the symmetric positive definite equations a t = b."""
    import scipy.sparse.linalg as sla

    if len(b) < 5000:
        return sla.spsolve(a.tocsc(), b)
    if not np.any(b):
        return np.zeros(len(b))
    def left_of(t):
        return np.linalg.norm(a @ t - b) / np.linalg.norm(b)

    try:
        import pyamg
        t = np.zeros(len(b))
        for _ in range(5):      # pyamg starts from random numbers; about 1 in 100 times it stalls
            t = pyamg.smoothed_aggregation_solver(a).solve(b, x0=t, tol=tol, accel="cg", maxiter=200)
            left = left_of(t)
            if left < 100 * tol:
                break
    except ImportError:
        d = a.diagonal()
        t, _ = sla.cg(a, b, rtol=tol, atol=0, maxiter=20000,
                      M=sla.LinearOperator(a.shape, lambda v: v.ravel() / d))
        left = left_of(t)
    if not left < 100 * tol:
        raise RuntimeError(f"the linear equations did not converge (residual {left:.1e})")
    return t


# ---- thin cylinder --------------------------------------------------------------

@dataclass
class ThinShell:
    """Result of ``thin_shell``."""
    radius: float
    thickness: float
    length: float
    k: float
    power: float               # [W]
    _modes: np.ndarray = field(repr=False, default=None)
    _n: int = 0

    def T(self, z=0.0) -> np.ndarray:
        """Temperature [K] at the distance z from the heated edge, at the
        angles ``phi``."""
        n = np.arange(1, len(self._modes)) / self.radius
        g = np.empty(len(self._modes))
        g[0] = self.length - z
        g[1:] = (np.exp(-n * z) - np.exp(-n * (2 * self.length - z))) \
            / (1 + np.exp(-2 * n * self.length)) / n
        return np.fft.irfft(self._modes * g / (self.k * self.thickness), self._n)

    @property
    def phi(self) -> np.ndarray:
        """Angles of the points around the shell [rad]."""
        return TWO_PI * (np.arange(self._n) + 0.5) / self._n

    @property
    def peak(self) -> float:
        """Largest temperature."""
        return float(self.T().max())

    @property
    def even(self) -> float:
        """Temperature of the edge if the heat came evenly around it."""
        return self.power * self.length / (self.k * TWO_PI * self.radius * self.thickness)


def thin_shell(phi, power, radius, thickness, length, k, n=4096) -> ThinShell:
    """A thin cylinder heated at one edge, such as a step that faces the light,
    joined at the other end to a thick body (temperature 0): conduction around
    and along it, solved with a Fourier series. phi [rad], power [W]: where the
    heat enters, sorted into n parts of the circumference; heat enters the
    whole thickness evenly. radius: mean radius [m]."""
    if min(radius, thickness, length, k) <= 0:
        raise ValueError("sizes and conductivity must be positive")
    i = np.floor(np.mod(np.atleast_1d(phi), TWO_PI) / TWO_PI * n).astype(int) % n
    p = np.broadcast_to(np.asarray(power, dtype=float), i.shape)
    q = np.bincount(i, p, n) / (TWO_PI * radius / n)              # [W/m]
    return ThinShell(radius, thickness, length, k, float(p.sum()), np.fft.rfft(q), n)
