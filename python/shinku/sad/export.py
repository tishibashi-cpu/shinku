"""Export elements, closed orbit and geometry of a SAD lattice to Python.

SAD runs a script that writes one line per element position to a file;
``export_lattice`` reads it into an ``ElementTable``. Row i holds the element
parameters of position i and the closed orbit and geometry at its entrance;
the last row is the end of the line.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .runner import SadError, run_sad, select_line

# Element parameters read with LINE[key, i] (0 when an element lacks them).
ELEMENT_KEYS = ["L", "ANGLE", "K0", "K1", "K2", "K3", "SK0", "SK1", "SK2", "SK3",
                "E1", "E2", "AE1", "AE2",
                "F1", "FB1", "FB2", "FRINGE", "ROTATE", "DX", "DY", "BZ", "DBZ", "BOUND"]
# Closed orbit at the entrance, from Twiss[key, i]. DDP is delta = dp/p0.
ORBIT_KEYS = ["DX", "DPX", "DY", "DPY", "DZ", "DDP"]
# Global geometry at the entrance, from LINE[key, i].
GEOMETRY_KEYS = ["GX", "GY", "GZ", "GCHI1", "GCHI2", "GCHI3"]

_SCRIPT = """
{setup}
nl=LINE["LENGTH"];
f=OpenWrite["{out}"];
WriteString[f,"P0 ",ToString[MOMENTUM,CForm]," MASS ",ToString[MASS,CForm],
  " CHARGE ",ToString[CHARGE,CForm],"\\n"];
num[x_]:=If[RealQ[x],ToString[x,CForm],"0"];
Scan[Function[{{i}},
  WriteString[f,i," ",LINE["ELEMENT",i]," ",LINE["TYPENAME",i]," ",num[LINE["S",i]],
   StringJoin@@((" "//num[LINE[#,i]])&/@{ekeys}),
   StringJoin@@((" "//num[Twiss[#,i]])&/@{okeys}),
   StringJoin@@((" "//num[LINE[#,i]])&/@{gkeys}),"\\n"]],Range[nl]];
Close[f];
end;
STOP;
"""


def _sad_list(keys):
    return "{" + ",".join(f'"{k}"' for k in keys) + "}"


@dataclass
class ElementTable:
    """Per-position data of a SAD line (row i = entrance of position i)."""

    momentum: float                 # reference momentum p0 c [eV]
    mass: float                     # particle mass [eV]
    name: list[str]
    type: list[str]
    s: np.ndarray                   # s at the entrance [m]
    param: dict[str, np.ndarray] = field(default_factory=dict)   # ELEMENT_KEYS
    orbit: np.ndarray = None        # (n, 6): x, px, y, py, z, delta
    geometry: np.ndarray = None     # (n, 6): GX, GY, GZ, GCHI1, GCHI2, GCHI3
    charge: float = 1.0             # particle charge [e]

    def __len__(self) -> int:
        return len(self.name)

    @property
    def gamma(self) -> float:
        """Lorentz factor of the reference particle."""
        return float(np.hypot(self.momentum, self.mass) / self.mass)

    @property
    def energy(self) -> float:
        """Total energy of the reference particle [eV]."""
        return float(np.hypot(self.momentum, self.mass))


def parse_table(text: str) -> ElementTable:
    """``ElementTable`` from the text that SAD wrote for ``export_lattice``."""
    lines = text.splitlines()
    head = lines[0].split()
    p0, mass = float(head[1]), float(head[3])
    charge = float(head[5]) if len(head) > 5 else 1.0
    ncol = 4 + len(ELEMENT_KEYS) + len(ORBIT_KEYS) + len(GEOMETRY_KEYS)
    names, types, rows = [], [], []
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        if len(parts) == ncol - 1:  # end of line: no type name
            parts.insert(2, "END")
        names.append(parts[1])
        types.append(parts[2])
        rows.append([float(v.replace("*^", "e")) for v in parts[3:]])
    data = np.array(rows)
    ne, no = len(ELEMENT_KEYS), len(ORBIT_KEYS)
    return ElementTable(
        momentum=p0, mass=mass, charge=charge, name=names, type=types, s=data[:, 0],
        param={k: data[:, 1 + j] for j, k in enumerate(ELEMENT_KEYS)},
        orbit=data[:, 1 + ne:1 + ne + no],
        geometry=data[:, 1 + ne + no:])


def with_errors(setup: str) -> str:
    """FFS commands for magnet errors, with weights that let SAD find the closed orbit.

    SAD stops its search when the sum of the squared mismatches over the ring, each divided by a
    small width, grows from one step to the next. With RF and radiation the first step changes
    only z and delta. With vertical errors p_y then grows, and its width is so small (1e-8 rad)
    that the search ends although the orbit exists. Wider y and p_y in this test avoid that;
    the last steps converge quadratically, so that the orbit is as good as before. An own
    CODCONV in the commands takes precedence."""
    return f"CODCONV={{1,1,10,1000,1,1}};\n{setup}\n" if setup.strip() else ""


def export_lattice(lattice: str, use: str | None = None, radiation: bool = True,
                   sad=None, timeout: float = 600, setup: str = "") -> ElementTable:
    """Run SAD on a lattice and return its element table.

    lattice: SAD lattice text. If ``use`` is given, ``FFS USE=<use>;`` is
    added (``select_line``: a closed session at the end of the text is left
    out); otherwise the text must already select the line (FFS USE=...).
    radiation: closed orbit with radiation (RAD; RADCOD; CALC6D), i.e. the
    sawtooth orbit and the energy offset along the ring. Otherwise the
    closed orbit without radiation.
    setup: FFS commands after the line is selected, e.g. magnet errors.
    """
    setup = select_line(lattice, use) + with_errors(setup)
    setup += "CELL; RAD; RADCOD; CALC6D; CALC;\n" if radiation else "CELL; CALC;\n"
    with tempfile.TemporaryDirectory(prefix="shinku_export_") as tmp:
        out = Path(tmp) / "elements.dat"
        script = _SCRIPT.format(setup=setup, out=out, ekeys=_sad_list(ELEMENT_KEYS),
                                okeys=_sad_list(ORBIT_KEYS), gkeys=_sad_list(GEOMETRY_KEYS))
        res = run_sad(script, sad=sad, timeout=timeout)
        if not out.exists():
            raise SadError("SAD did not write the element table\n" + res.log[-3000:])
        table = parse_table(out.read_text())
    if table.type[-1] != "END":
        raise SadError("SAD stopped before the end of the element table\n" + res.log[-3000:])
    problems = [line.strip() for line in res.log.splitlines()
                if "Unstable" in line or "not found" in line]
    if problems:
        raise SadError("SAD found no stable closed orbit: " + "; ".join(problems))
    gap = np.abs(table.orbit[-1, :4] - table.orbit[0, :4]).max()
    if gap > 1e-9 + 1e-6 * np.abs(table.orbit[:, :4]).max():
        raise SadError(f"closed orbit is not periodic (end - start = {gap:.3g})")
    return table
