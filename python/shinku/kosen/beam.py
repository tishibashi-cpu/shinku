"""Beam size and divergence at the sources, from SAD's equilibrium beam.

SAD's ``Emittance[]`` gives the equilibrium emittances of the three normal
modes; ``NormalCoordinates[p]`` gives the 6x6 matrix N that takes the
coordinates (x, px, y, py, z, delta) at a position p (also inside an
element: p = i + fraction of its length) to the normal coordinates. The
beam matrix is

    Sigma = N^-1 diag(e1, e1, e2, e2, e3, e3) N^-T,

which includes the x-y coupling and the dispersion (through the third
mode), as in SAD's ``BeamMatrix`` with ``CALC6D`` (which puts 0 and DP^2 on
the diagonal of the third mode instead).

``beam_sigma`` returns, for each source, the matrix of the offsets
(x, x', y, y', delta) from the closed orbit, with the slopes x', y' kinematic (in a
solenoid region SAD's px, py are canonical; see ``sources._slopes``).
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..sad.emittance import clean_emittances
from ..sad.export import ElementTable
from ..sad.runner import SadError, run_sad, select_line
from .sources import Sources, solenoid_field

_SCRIPT = """
{setup}
r=Emittance[];
em=Emittances/.r; sd=MomentumSpread/.r;
CALC;
f=OpenWrite["{out}"];
WriteString[f,"EMIT ",ToString[em[[1]],CForm]," ",ToString[em[[2]],CForm]," ",
  ToString[em[[3]],CForm]," ",ToString[sd,CForm],"\\n"];
{positions}
Scan[Function[{{p}},
  nc=NormalCoordinates[p][[1]];
  WriteString[f,StringJoin@@((" "//ToString[#,CForm])&/@Flatten[nc]),"\\n"]],pos];
Close[f];
end;
STOP;
"""


@dataclass
class Beam:
    """Beam matrices at the sources."""

    sigma5: np.ndarray       # (n, 5, 5): offsets (x, x', y, y', delta)
    emittances: np.ndarray   # mode emittances used (e1, e2, e3) [m]
    sad_emittances: np.ndarray   # SAD's equilibrium emittances
    sigma_delta: float       # SAD's equilibrium energy spread

    @property
    def sigma(self) -> np.ndarray:
        """(n, 4, 4): offsets (x, x', y, y') [m, rad]."""
        return self.sigma5[:, :4, :4]

    def cholesky(self) -> np.ndarray:
        """Matrices A with A A^T = sigma (also for singular sigma)."""
        w, v = np.linalg.eigh(self.sigma)
        return v * np.sqrt(np.clip(w, 0.0, None))[:, None, :]


def _positions(src: Sources, table: ElementTable):
    """SAD position (1-based, with fraction) of each source, and the distance
    outside the element (outer halves of fringe ramps)."""
    i = src.element
    L = table.param["L"][i]
    t = src.s - table.s[i]
    frac = np.clip(t / np.where(L > 0, L, 1.0), 0.0, 1.0 - 1e-9)
    outside = t - frac * L
    return i + 1 + frac, outside


def _sad_numbers(values):
    return ",".join(f"{v:.15g}" for v in values)


def beam_sigma(lattice: str, src: Sources, table: ElementTable, use: str | None = None,
               emittances=None, sad=None, timeout: float = 1800, radiation: bool = True) -> Beam:
    """Beam matrices of the equilibrium beam at the sources.

    lattice, use: as for ``shinku.sad.export.export_lattice``. radiation: as
    there, the closed orbit with radiation (the energy sawtooth also changes
    the beta functions) or without; use the same value for both. The
    emittances are those with radiation in either case. emittances: (e1, e2, e3) to use instead of
    SAD's equilibrium ones (None entries keep SAD's value), e.g. to set the
    vertical emittance of a coupled ring.
    """
    setup = select_line(lattice, use)
    setup += f"CELL; RAD; {'RADCOD' if radiation else 'NORADCOD'}; CALC6D; CALC;\n"
    pos, outside = _positions(src, table)
    # unique positions (several sources share one with solenoid_ramps="separate")
    upos, inverse = np.unique(np.round(pos, 12), return_inverse=True)
    chunks = [upos[k:k + 2000] for k in range(0, len(upos), 2000)]
    plist = "pos=Join[" + ",".join("{" + _sad_numbers(c) + "}" for c in chunks) + "];" \
        if chunks else "pos={};"
    with tempfile.TemporaryDirectory(prefix="shinku_beam_") as tmp:
        out = Path(tmp) / "beam.dat"
        script = _SCRIPT.format(setup=setup, out=out, positions=plist)
        res = run_sad(script, sad=sad, timeout=timeout)
        if not out.exists():
            raise SadError("SAD did not write the normal coordinates\n" + res.log[-3000:])
        lines = out.read_text().splitlines()
    head = [float(v.replace("*^", "e")) for v in lines[0].split()[1:]]
    sad_em, sd = np.array(head[:3]), head[3]
    given = (None, None, None) if emittances is None else emittances
    em = clean_emittances(sad_em)
    if any(e is None and not (np.isfinite(v) and v >= 0) for e, v in zip(given, em)):
        raise SadError(f"no equilibrium beam: SAD's emittances are {sad_em}; is the ring "
                       "damped in all three modes (see the log of Emittance[])?")
    rows = np.array([[float(v.replace("*^", "e")) for v in ln.split()] for ln in lines[1:]])
    if rows.shape != (len(upos), 36):
        raise SadError(f"expected {len(upos)} matrices from SAD, got {rows.shape}")
    if emittances is not None:
        for k, e in enumerate(emittances):
            if e is not None:
                em[k] = e
    ninv = np.linalg.inv(rows.reshape(-1, 6, 6))
    diag = np.repeat(em, 2)
    sig6 = np.einsum("nij,j,nkj->nik", ninv, diag, ninv)[inverse]

    # drift over the part of a ramp outside the element (field-free there)
    delta = src.delta
    m = np.zeros((len(src.s), 6, 6))
    m[:] = np.eye(6)
    m[:, 0, 1] = m[:, 2, 3] = outside / (1 + delta)
    sig6 = m @ sig6 @ np.transpose(m, (0, 2, 1))
    # (x, px, y, py) canonical -> (x, x', y, y') kinematic
    bz = solenoid_field(table)[src.element]
    tm = np.zeros((len(src.s), 5, 6))
    tm[:, 4, 5] = 1.0
    tm[:, 0, 0] = tm[:, 2, 2] = 1.0
    tm[:, 1, 1] = tm[:, 3, 3] = 1.0 / (1 + delta)
    tm[:, 1, 2] = 0.5 * bz / (1 + delta)
    tm[:, 3, 0] = -0.5 * bz / (1 + delta)
    tm[:, 1, 5] = -src.xp / (1 + delta)   # x' = p_x / (1 + delta)
    tm[:, 3, 5] = -src.yp / (1 + delta)
    sigma = tm @ sig6 @ np.transpose(tm, (0, 2, 1))
    sigma = 0.5 * (sigma + np.transpose(sigma, (0, 2, 1)))
    return Beam(sigma5=sigma, emittances=em, sad_emittances=sad_em, sigma_delta=sd)
