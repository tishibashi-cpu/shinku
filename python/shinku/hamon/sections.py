"""Impedance of a ring made of sections with different radii and materials (docs/hamon.md).

Each section says how well it is known. What is not evaluated has no impedance here
(nan), is counted, and is never taken as 0 without a word: see ``Ring.coverage``."""

import csv
import math
from dataclasses import dataclass, fields

import numpy as np

from .impedance import frequency_range, wall_impedance

FORMULA, APPROXIMATION, MISSING = "formula", "approximation", "not evaluated"
STATUS = (FORMULA, APPROXIMATION, MISSING)
_NEAR = 1e-9            # positions closer than this are the same [m]


@dataclass(frozen=True)
class Section:
    """A piece of the ring from start to end [m].

    status: "formula" for a uniform beam pipe, round or with the radius of ``wall_current``;
    "approximation" where the real wall has been replaced by such a one, with the way it was done in
    note; "not evaluated", with the reason in note. The first two need the inner radius [m], the
    conductivity [S/m] and the thickness of the wall [m]. permeability: relative to the vacuum.
    name: of the device; the sections of one device have the same name. source: where the numbers
    come from. shape: name of the cross section. A device without length (end = start) is always
    "not evaluated"."""

    name: str
    start: float
    end: float
    status: str
    radius: float = None
    conductivity: float = None
    thickness: float = None
    permeability: float = 1.0
    material: str = ""
    source: str = ""
    note: str = ""
    shape: str = ""

    def __post_init__(self):
        where = f"section {self.name!r} at {self.start} m"
        if not str(self.name).strip():
            raise ValueError(f"{where}: no name")
        if self.status not in STATUS:
            raise ValueError(f"{where}: status {self.status!r} is none of {', '.join(STATUS)}")
        if not (math.isfinite(self.start) and math.isfinite(self.end) and 0 <= self.start <= self.end):
            raise ValueError(f"{where}: needs 0 <= start <= end; "
                             "cut a section that goes over the origin in two")
        if self.status != FORMULA and not self.note.strip():
            raise ValueError(f"{where}: {self.status!r} needs a note")
        if self.evaluated:
            if self.end == self.start:
                raise ValueError(f"{where}: a wall needs a length")
            for k in ("radius", "conductivity", "thickness", "permeability"):
                x = getattr(self, k)
                if x is None or not (math.isfinite(x) and x > 0):
                    raise ValueError(f"{where}: {k} must be finite and above 0, not {x}")

    @property
    def evaluated(self) -> bool:
        """Whether it has an impedance here."""
        return self.status != MISSING

    @property
    def length(self) -> float:
        """Length [m]."""
        return self.end - self.start


@dataclass(frozen=True)
class Coverage:
    """How much of a ring its impedance stands for. Lengths in m. The share of the length says nothing
    about the error: one short gap can count for more than all the rest."""

    formula: float
    approximation: float
    not_evaluated: float        # of the sections with this status
    not_listed: float           # of the ring where there is no section
    devices: tuple              # names of the devices with a part that is not evaluated
    steps: tuple                # positions [m] where the shape, or else the radius, jumps
    reasons: dict               # why not evaluated (note): number of sections and their length

    @property
    def complete(self) -> bool:
        """Whether every metre has an impedance and there are no steps, which are not evaluated."""
        return not (self.devices or self.steps) and self.not_listed == 0


class Ring:
    """Sections of a ring of the given circumference [m], in the order of their positions.

    Sections that overlap are refused, as their walls would count twice. Nothing is added for the
    steps between sections: ``coverage`` lists them."""

    def __init__(self, sections, circumference):
        if not (math.isfinite(circumference) and circumference > 0):
            raise ValueError("circumference must be finite and above 0")
        self.circumference = float(circumference)
        self.sections = tuple(sorted(sections, key=lambda s: (s.start, s.end)))
        if not self.sections:
            raise ValueError("no sections")
        last = None
        for s in self.sections:
            if s.end > self.circumference + _NEAR:
                raise ValueError(f"section {s.name!r} ends at {s.end} m, behind the circumference")
            if s.length == 0:               # a device at a point may sit in the wall of another
                continue
            if last is not None and s.start < last.end - _NEAR:
                raise ValueError(f"sections {last.name!r} and {s.name!r} overlap at {s.start} m")
            last = s

    def contributions(self, frequency):
        """Longitudinal impedance [ohm], complex, of each section: one row per section, each
        with the shape of frequency; nan where a section is not evaluated. frequency [Hz], 0 or
        above. Conventions of ``wall_impedance``."""
        f = np.asarray(frequency, dtype=float)
        out = np.full((len(self.sections), *f.shape), complex(np.nan, np.nan))
        for i, s in enumerate(self.sections):
            if s.evaluated:
                out[i] = wall_impedance(f, s.radius, s.conductivity, s.permeability) * s.length
        return out

    def impedance(self, frequency):
        """Sum over the evaluated sections [ohm], complex. It is that of the ring only as far as
        ``coverage`` says."""
        z = self.contributions(frequency)
        return z[[s.evaluated for s in self.sections]].sum(axis=0)

    def devices(self, frequency):
        """Impedance [ohm] at one frequency [Hz] of each device, over its evaluated sections:
        {name: complex}, the largest real part first. nan, at the end, for devices of which nothing
        is evaluated."""
        out = {}
        for s, z in zip(self.sections, self.contributions(float(frequency))):
            old = out.get(s.name)
            if old is None or np.isnan(old):
                out[s.name] = complex(z)
            elif s.evaluated:
                out[s.name] = old + complex(z)
        return dict(sorted(out.items(), key=lambda x: (np.isnan(x[1]), -x[1].real)))

    def coverage(self) -> Coverage:
        """Lengths by status, and what has no impedance here."""
        length = {k: math.fsum(s.length for s in self.sections if s.status == k) for k in STATUS}
        rest = self.circumference - math.fsum(length.values())
        walls = [s for s in self.sections if s.length > 0]
        steps = []
        for a, b in zip(walls, walls[1:] + walls[:1]):
            meet = (b.start - a.end) % self.circumference
            if (a.evaluated and b.evaluated and min(meet, self.circumference - meet) < _NEAR
                    and (a.shape != b.shape if a.shape and b.shape else a.radius != b.radius)):
                steps.append(b.start)
        reasons = {}
        for s in self.sections:
            if not s.evaluated:
                n, size = reasons.get(s.note, (0, 0.0))
                reasons[s.note] = (n + 1, size + s.length)
        return Coverage(length[FORMULA], length[APPROXIMATION], length[MISSING],
                        rest if rest > _NEAR * (len(walls) + 1) else 0.0,
                        tuple(dict.fromkeys(s.name for s in self.sections if not s.evaluated)),
                        tuple(steps), reasons)

    def outside_range(self, frequency, tolerance=0.01):
        """Whether the formula is off by more than tolerance (``frequency_range``), for each
        section and frequency [Hz]: bool, shape as for ``contributions``; False where a section is
        not evaluated."""
        f = np.asarray(frequency, dtype=float)
        out = np.zeros((len(self.sections), *f.shape), dtype=bool)
        for i, s in enumerate(self.sections):
            if s.evaluated:
                low, high = frequency_range(s.radius, s.conductivity, s.thickness, s.permeability,
                                            tolerance)
                out[i] = (f < low) | (f > high)
        return out

    def report(self, frequency, tolerance=0.01) -> str:
        """Text: the sum at one frequency [Hz], the devices by size, and what is missing."""
        f, c = float(frequency), self.coverage()
        z, devices = self.impedance(f), self.devices(f)
        bad = {s.name for s, x in zip(self.sections, self.outside_range(f, tolerance)) if x}
        lines = [f"{'ring' if c.complete else 'sum of the evaluated parts'} at {1e-9 * f:g} GHz: "
                 f"Z = {z.real:.4g} {z.imag:+.4g}i ohm",
                 f"length: formula {c.formula:g} m, approximation {c.approximation:g} m, not evaluated "
                 f"{c.not_evaluated:g} m, not listed {c.not_listed:g} m, of {self.circumference:g} m"]
        width = max(map(len, devices))
        rough = {s.name for s in self.sections if s.status == APPROXIMATION}
        for name, x in devices.items():
            text = (f"{'not evaluated':>12}" if np.isnan(x) else
                    f"{x.real:10.4g} ohm {100 * x.real / z.real if z.real else 0:6.1f} %")
            if name in c.devices and not np.isnan(x):
                text += "  (a part is not evaluated)"
            if name in rough:
                text += "  (approximation)"
            if name in bad:
                text += f"  (outside the range for {100 * tolerance:g} %)"
            lines.append(f"  {name:{width}} {text}")
        if c.steps:
            lines.append(f"steps of the radius, not evaluated: {len(c.steps)}")
        return "\n".join(lines)

    def write(self, path, frequency):
        """Table (CSV) of the sections with their inputs and, for each frequency [Hz], the real and the
        imaginary part [ohm]; empty where not evaluated. ``read_sections`` reads it again."""
        f = np.atleast_1d(np.asarray(frequency, dtype=float))
        if f.ndim != 1:
            raise ValueError("frequency must be a number or a list")
        names = [x.name for x in fields(Section)]
        with open(path, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(names + [f"{p} Z [ohm] at {x!r} Hz" for x in f.tolist() for p in ("Re", "Im")])
            for s, z in zip(self.sections, self.contributions(f)):
                values = [getattr(s, k) for k in names]
                w.writerow(["" if v is None else v for v in values]
                           + [y if s.evaluated else "" for x in z.tolist() for y in (x.real, x.imag)])


def read_sections(path) -> list:
    """Sections from a table (CSV) whose first line has the names of the fields of ``Section``. Empty
    cells take the default. Columns "Re Z ..." and "Im Z ..." of ``Ring.write`` are left out; any
    other unknown column is an error."""
    numbers = {"start", "end", "radius", "conductivity", "thickness", "permeability"}
    known = {x.name for x in fields(Section)}
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        columns = [k for k in rows.fieldnames or [] if not k.startswith(("Re Z [ohm]", "Im Z [ohm]"))]
        wrong = sorted(k for k in set(columns) if k not in known or columns.count(k) > 1)
        if wrong:
            raise ValueError(f"{path}: unknown or repeated columns: {wrong}")
        if {"name", "start", "end", "status"} - set(columns):
            raise ValueError(f"{path}: needs the columns name, start, end and status")
        for row in rows:
            try:
                if None in row:
                    raise ValueError("more cells than columns")
                cells = {k: (row[k] or "").strip() for k in columns}
                out.append(Section(**{k: float(v) if k in numbers else v for k, v in cells.items()
                                      if v or k in ("name", "start", "end", "status")}))
            except ValueError as error:
                raise ValueError(f"{path}, line {rows.line_num}: {error}") from None
    return out
