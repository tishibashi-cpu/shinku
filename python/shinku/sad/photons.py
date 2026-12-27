"""Run SAD's own Monte Carlo photon generation (PhotonList) for comparison."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .runner import SadError, run_sad, select_line

_SCRIPT = """
{setup}
nl=LINE["LENGTH"];
co=Twiss[#,1]&/@{{"DX","DPX","DY","DPY","DZ","DDP"}};
beam={{1,{{Table[co[[1]],{{{n}}}],Table[co[[2]],{{{n}}}],Table[co[[3]],{{{n}}}],
  Table[co[[4]],{{{n}}}],Table[co[[5]],{{{n}}}],Table[co[[6]],{{{n}}}],Table[1.,{{{n}}}]}}}};
FFS["RAD FLUC PHOTONS"];
res=TrackParticles[beam,nl];
pl=PhotonList;
f=OpenWrite["{out}"];
Scan[WriteString[f,StringJoin@@((ToString[#,CForm]//" ")&/@#),"\\n"]&, pl];
Close[f];
end;
STOP;
"""

COLUMNS = ["energy", "gx", "gy", "gz", "nx", "ny", "nz", "xi1", "xi2", "xi3",
           "particle", "element"]


def photon_list(lattice: str, use: str | None = None, particles: int = 100,
                sad=None, timeout: float = 1800) -> dict[str, np.ndarray]:
    """Track particles one turn on the radiating closed orbit with photon
    recording; return SAD's PhotonList as arrays (``COLUMNS``; element is
    the 1-based position index, energy in eV, positions in global
    coordinates, n the unit direction)."""
    setup = select_line(lattice, use)
    setup += "CELL; RAD; RADCOD; CALC6D; CALC;\n"
    with tempfile.TemporaryDirectory(prefix="shinku_photons_") as tmp:
        out = Path(tmp) / "photons.dat"
        res = run_sad(_SCRIPT.format(setup=setup, n=particles, out=out), sad=sad,
                      timeout=timeout)
        if not out.exists():
            raise SadError("SAD did not write the photon list\n" + res.log[-3000:])
        rows = [[float(v.replace("*^", "e")) for v in line.split()]
                for line in out.read_text().splitlines() if line.strip()]
    data = np.array(rows).reshape(-1, len(COLUMNS))
    out = {k: data[:, j] for j, k in enumerate(COLUMNS)}
    out["element"] = out["element"].astype(int) - 1   # 0-based, as ElementTable rows
    return out
