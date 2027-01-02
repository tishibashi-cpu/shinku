"""Sections of a ring from a file of its walls and a table of materials (docs/hamon.md)."""

import csv
import math
from dataclasses import dataclass, fields

import numpy as np

from .sections import APPROXIMATION, FORMULA, MISSING, Section
from .shape import goes_around, wall_current

_SLOPE = 0.1            # largest angle of a pipe against the reference orbit
_BEAM_STEP = 0.5        # distance of the places where the beam in the pipe is looked up [m]
_BEAM_GRID = 1e-4       # its position is rounded to this [m]
_STEP = 2e-3            # a change of the cross section within this length is called a step [m]


@dataclass(frozen=True)
class Material:
    """Wall from start to end [m] along the ring. conductivity [S/m], thickness [m]; permeability:
    relative to the vacuum. source: where this comes from. note: what it leaves out, e.g. a
    coating; the sections are then an "approximation"."""

    start: float
    end: float
    name: str
    conductivity: float
    thickness: float
    permeability: float = 1.0
    source: str = ""
    note: str = ""

    def __post_init__(self):
        numbers = (self.start, self.end, self.conductivity, self.thickness, self.permeability)
        if not (all(map(math.isfinite, numbers)) and 0 <= self.start < self.end
                and min(numbers[2:]) > 0 and str(self.name).strip()):
            raise ValueError(f"material {self.name!r} at {self.start} m: needs a name, 0 <= start < "
                             "end, and a conductivity, a thickness and a permeability above 0")


def read_materials(path) -> list:
    """Table (CSV) of ``Material`` whose first line has the names of the fields."""
    known = {x.name: x.type for x in fields(Material)}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        columns = rows.fieldnames or []
        if set(columns) - set(known) or len(set(columns)) < len(columns):
            raise ValueError(f"{path}: unknown or repeated columns: {sorted(set(columns) - set(known))}")
        out = []
        for row in rows:
            try:
                cells = {k: v.strip() for k, v in row.items() if k and v and v.strip()}
                out.append(Material(**{k: float(v) if known[k] is float else v
                                       for k, v in cells.items()}))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {rows.line_num}: {error}") from None
    return out


def _distance(p, q):
    """Largest distance of the corners of p from the closed polygon q."""
    d = np.roll(q, -1, axis=0) - q
    r = p[:, None] - q
    t = np.clip((r * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-300), 0, 1)
    return np.sqrt((((r - t[..., None] * d) ** 2).sum(-1)).min(axis=1).max())


def wall_sections(wall, materials, beam=(0.0, 0.0), places=(), same=1e-4,
                  circumference=None) -> list:
    """``Section`` list for ``Ring`` from the walls and the materials of a ring.

    wall: a ``shinku.kosen.wall3d.Wall3D``, or anything with its ``tubes()`` and ``shapes``. materials:
    ``Material`` list, without overlaps. beam: x, y of the beam in the coordinates of the wall [m], or
    rows s, x, y, e.g. the closed orbit, where the beam does not stay at one place.
    places: (s [m], name), e.g. magnets: each section then has the name of the nearest place, not
    that in the file of the walls. same: cross sections that differ by less [m] count as equal.
    circumference: of the lattice [m], to cut off a file that ends up to 1 mm behind it.

    Evaluated is the wall between two equal cross sections, with the radius of ``wall_current`` for the
    beam along it. They may lie beside each other if the pipe goes over at a small angle (up to 0.1). Not
    evaluated, with the reason in note: where the cross section changes, where a second tube (the jaws
    of a collimator) is in the first, where no material is given, and where the cross section does not go
    around the beam."""
    materials = sorted(materials, key=lambda m: m.start)
    for a, b in zip(materials, materials[1:]):
        if b.start < a.end:
            raise ValueError(f"materials {a.name!r} and {b.name!r} overlap at {b.start} m")
    places = sorted(places)
    at = np.array([p[0] for p in places], dtype=float)
    orbit = np.asarray(beam, dtype=float)
    orbit = np.r_[0.0, orbit][None] if orbit.shape == (2,) else orbit
    if orbit.ndim != 2 or orbit.shape[1] != 3 or not np.isfinite(orbit).all():
        raise ValueError("beam: x, y, or rows s, x, y")
    orbit = orbit[np.argsort(orbit[:, 0], kind="stable")]       # s can step back in a solenoid of SAD
    outlines, radii, equal = {}, {}, {}

    def outline(name):
        """Relative to the origin of the shape."""
        if name not in outlines:
            outlines[name] = wall.shapes[name].outline(math.radians(1.0))
        return outlines[name]

    def alike(a, b):
        if a != b and (a, b) not in equal:
            p, q = outline(a), outline(b)
            box = max(np.abs(p.min(0) - q.min(0)).max(), np.abs(p.max(0) - q.max(0)).max())
            equal[a, b] = box <= same and max(_distance(p, q), _distance(q, p)) <= same
        return a == b or equal[a, b]

    def radius(name, a, b, start, end):
        """For the pipe of this shape from section a to b, the mean power from start to end; None if the
        beam is not inside."""
        n = max(1, math.ceil((end - start) / _BEAM_STEP)) if len(orbit) > 1 or b.shape != a.shape else 1
        s = start + (end - start) * (np.arange(n) + 0.5) / n
        r0 = [np.asarray(wall.shapes[x.shape].r0, dtype=float) for x in (a, b)]
        part = (s - a.s) / (b.s - a.s)
        at = [np.interp(s, orbit[:, 0], orbit[:, k + 1]) - (1 - part) * r0[0][k] - part * r0[1][k]
              for k in (0, 1)]
        loss = 0.0
        for place in zip(*(np.rint(x / _BEAM_GRID).astype(int).tolist() for x in at)):
            if (name, place) not in radii:
                p, xy = outline(name), np.array(place) * _BEAM_GRID
                try:
                    radii[name, place] = wall_current(p, xy).radius if goes_around(p, xy) else None
                except ArithmeticError as error:
                    raise ArithmeticError(f"cross section {name!r} at {start} m: {error}") from None
            if radii[name, place] is None:
                return None
            loss += 1 / radii[name, place] / n
        return 1 / loss

    far = math.inf if circumference is None else float(circumference)
    if max(t[-1].s for _, t in wall.tubes()) > far + 1e-3:
        raise ValueError(f"the walls go on behind the circumference of {far} m")
    tubes = sorted(wall.tubes(), key=lambda t: t[1][0].s - t[1][-1].s)      # the longest first
    main, others = tubes[0][1], [(name, t[0].s, t[-1].s) for name, t in tubes[1:]]
    cuts = np.unique([x for m in materials for x in (m.start, m.end)]
                     + [x for _, *ends in others for x in ends])
    out, known = [], None
    for a, b in zip(main, main[1:]):
        aside = np.abs(np.subtract(wall.shapes[a.shape].r0, wall.shapes[b.shape].r0)).max()
        uniform = alike(a.shape, b.shape) and aside <= max(same, _SLOPE * (b.s - a.s))
        stop = min(b.s, far)
        if stop < a.s or stop == a.s and uniform:
            continue
        known = known if known is not None and alike(known, a.shape) else a.shape
        edges = [a.s, *cuts[(cuts > a.s) & (cuts < stop)].tolist(), stop]
        for start, end in zip(edges, edges[1:]):
            middle = (start + end) / 2
            name = places[int(np.abs(at - middle).argmin())][1] if places else a.name or a.shape
            inside = [n for n, low, high in others if low < end and high > start]
            r = radius(known, a, b, start, end) if uniform and end > start and not inside else None
            m = next((m for m in materials if m.start <= middle < m.end), None)
            row = dict(name=name, start=start, end=end, status=MISSING)
            if inside:
                row["note"] = "another tube inside"
            elif not uniform:
                row["note"] = "step" if b.s - a.s <= _STEP else "the cross section changes"
            elif m is None:
                row["note"] = "no material"
            elif r is None:
                row["note"] = "the beam is outside of the cross section"
            else:
                row.update(status=APPROXIMATION if m.note else FORMULA, radius=r,
                           conductivity=m.conductivity, thickness=m.thickness, shape=known,
                           permeability=m.permeability, material=m.name, source=m.source, note=m.note)
            last = out[-1] if out else None
            if last and last["end"] == start and all(
                    last.get(k) == row.get(k) for k in {*last, *row} - {"start", "end"}):
                last["end"] = end
            else:
                out.append(row)
    return [Section(**row) for row in out]
