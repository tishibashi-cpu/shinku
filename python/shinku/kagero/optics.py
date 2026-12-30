"""Closed orbit and normal modes along a ring, from SAD.

``ring_optics`` runs SAD once and returns, at many places s (also inside elements), the
closed orbit and the 6x6 matrix N that takes offsets (x, px, y, py, z, delta) from the
closed orbit to the normal coordinates a = N u (SAD's ``NormalCoordinates``). The three
amplitudes A_m = sqrt(a_2m^2 + a_2m+1^2) stay constant from turn to turn; A_m^2 is twice the
action, 2 J_m. With x-y coupling the modes are not horizontal and vertical, and nothing below
assumes that they are. Without coupling, A_2^2 = y^2 / beta_y on the crest of the oscillation.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..sad.emittance import clean_emittances
from ..sad.export import ElementTable, export_lattice, with_errors
from ..sad.runner import SadError, run_sad, select_line

_SCRIPT = """
{setup}
r=Emittance[];
f=OpenWrite["{out}"];
WriteString[f,"RING"];
Scan[Function[{{k}},WriteString[f," ",ToString[k/.r,CForm]]],
  {{BucketHeight,MomentumCompaction,EnergyLossU0,RfVoltageVc,HarmonicNumber,MomentumSpread}}];
Scan[Function[{{k}},WriteString[f," ",ToString[k,CForm]]],Emittances/.r];
WriteString[f,"\\n"];
CALC;
{transfer}
{positions}
Scan[Function[{{p}},
  nc=NormalCoordinates[p][[1]];
  WriteString[f,StringJoin@@((" "//ToString[Twiss[#,p],CForm])&/@{{"DX","DPX","DY","DPY"}}),
   StringJoin@@((" "//ToString[#,CForm])&/@Flatten[nc]),"\\n"]],pos];
Close[f];
end;
STOP;
"""
_RING = ("bucket_height", "momentum_compaction", "energy_loss", "rf_voltage", "harmonic",
         "energy_spread", "e1", "e2", "e3")


@dataclass
class Optics:
    """Closed orbit and normal modes at the places s (increasing, 0 to the circumference)."""

    s: np.ndarray
    orbit: np.ndarray                   # (n, 4): x, px, y, py
    normal: np.ndarray                  # (n, 6, 6): N
    circumference: float
    gamma: float
    ring: dict = field(default_factory=dict)    # numbers from Emittance[]
    transfer: dict = field(default_factory=dict)    # (s1, s2) -> (6, 6)
    table: ElementTable = None

    def __post_init__(self):
        self.inverse = np.linalg.inv(self.normal)

    @property
    def beta(self) -> np.ndarray:
        """(n, 2): largest x^2 of mode 1 and largest y^2 of mode 2 at 2 J = 1 [m];
        beta_x and beta_y without coupling."""
        v = self.inverse
        return np.stack([v[:, 0, 0]**2 + v[:, 0, 1]**2, v[:, 2, 2]**2 + v[:, 2, 3]**2], axis=1)

    @property
    def dispersion(self) -> np.ndarray:
        """(n, 2): x and y per relative momentum offset, of the synchrotron motion [m]."""
        v = self.inverse[:, :, 4:]
        return np.einsum("nik,nk->ni", v[:, [0, 2]], v[:, 5]) / (v[:, 5]**2).sum(-1)[:, None]

    def sizes(self, emittances) -> np.ndarray:
        """(n, 2): rms width and height of a beam with the emittances of the three modes [m], with
        dispersion and coupling [m]."""
        em = clean_emittances(emittances)
        if not np.isfinite(em).all() or np.any(em < 0):
            raise ValueError("emittances must be finite and non-negative")
        return np.sqrt(self.inverse[:, [0, 2]]**2 @ np.repeat(em, 2))

    def at(self, s) -> "Optics":
        """The same at other places: the nearest place that was calculated."""
        s = np.asarray(s, dtype=float)
        k = np.clip(np.searchsorted(self.s, s), 1, len(self.s) - 1)
        k = np.where(s - self.s[k - 1] < self.s[k] - s, k - 1, k)
        return Optics(s, self.orbit[k], self.normal[k], self.circumference, self.gamma,
                      self.ring, self.transfer, self.table)

    def average(self, y) -> float:
        """Mean over the circumference of values at the places."""
        return float(self.weights() @ y / self.circumference)

    def weights(self) -> np.ndarray:
        """Length that each place stands for [m] (trapezoidal rule; the ring is closed)."""
        d = np.diff(np.r_[self.s, self.s[0] + self.circumference])
        return 0.5 * (d + np.roll(d, 1))


def places(table: ElementTable, step=0.25, extra=()):
    """(s, SAD position) in the thick elements, at most ``step`` [m] apart, at least four in
    each magnet, with the places ``extra`` [m] too."""
    s0, s1 = table.s[:-1], table.s[1:]
    thick = np.where(s1 - s0 > 1e-9)[0]
    s = []
    for i in thick:
        n = max(int(np.ceil((s1[i] - s0[i]) / step)), 1 if table.type[i] == "DRIFT" else 4)
        s.append(s0[i] + (s1[i] - s0[i]) * np.arange(n) / n)
    end = table.s[-1]
    s = np.unique(np.round(np.concatenate([*s, np.mod(np.asarray(extra, dtype=float), end)]), 7))
    s = s[np.r_[True, np.diff(s) > 2e-7] & (s < end - 1e-7)]
    i = thick[np.clip(np.searchsorted(s1[thick], s, side="right"), 0, len(thick) - 1)]
    return s, i + 1 + np.clip((s - s0[i]) / (s1[i] - s0[i]), 0, 1 - 1e-9)


def _position(table, s):
    q, p = places(table, np.inf, [s])
    return p[np.argmin(np.abs(q - s % table.s[-1]))]


def _float(v):
    return float(v.replace("*^", "e"))


def ring_optics(lattice: str, use: str | None = None, radiation: bool = True, step=0.25,
                extra=(), transfer=(), table=None, sad=None, timeout: float = 1800,
                errors: str = "") -> Optics:
    """Closed orbit and normal modes of a ring. lattice, use, radiation: as for
    ``shinku.sad.export.export_lattice``. step: largest distance of the places [m]; extra: more
    places. transfer: pairs (s1, s2) for which the matrix from s1 to s2 is wanted. errors: FFS
    commands after the line is selected, e.g. magnet errors."""
    if table is None:
        table = export_lattice(lattice, use, radiation, sad, setup=errors)
    s, pos = places(table, step, extra)
    setup = select_line(lattice, use) + with_errors(errors)
    setup += f"CELL; RAD; {'RADCOD' if radiation else 'NORADCOD'}; CALC6D; CALC;\n"
    chunks = [pos[k:k + 2000] for k in range(0, len(pos), 2000)]
    text = "pos=Join[" + ",".join("{" + ",".join(f"{v:.15g}" for v in c) + "}"
                                  for c in chunks) + "];"
    pairs = [(float(a), float(b)) for a, b in transfer]
    moves = "\n".join(f'WriteString[f,"M",StringJoin@@((" "//ToString[#,CForm])&/@'
                      f"Flatten[TransferMatrix[{_position(table, a):.15g},"
                      f'{_position(table, b):.15g}]]),"\\n"];' for a, b in pairs)
    with tempfile.TemporaryDirectory(prefix="shinku_optics_") as tmp:
        out = Path(tmp) / "optics.dat"
        res = run_sad(_SCRIPT.format(setup=setup, out=out, positions=text, transfer=moves),
                      sad=sad, timeout=timeout)
        if not out.exists():
            raise SadError("SAD did not write the optics\n" + res.log[-3000:])
        lines = [ln.split() for ln in out.read_text().splitlines()]
    if len(lines) != 1 + len(pairs) + len(s):
        raise SadError("SAD stopped before the end of the optics\n" + res.log[-3000:])
    ring = {}
    for k, v in zip(_RING, lines[0][1:]):
        try:
            ring[k] = _float(v)
        except ValueError:          # not defined, e.g. without RF
            pass
    if not ring.get("bucket_height"):
        ring.pop("bucket_height", None)
    maps = {p: np.array([_float(v) for v in q[1:]]).reshape(6, 6)
            for p, q in zip(pairs, lines[1:])}
    try:
        v = np.array([[_float(x) for x in q] for q in lines[1 + len(pairs):]])
    except ValueError as e:
        raise SadError(f"SAD gave no normal modes ({e}); is the ring stable, with RF?") from None
    normal = v[:, 4:].reshape(-1, 6, 6)
    if not np.all(np.isfinite(v)) or np.any(np.abs(np.linalg.det(normal) - 1) > 1e-3):
        raise SadError("SAD gave no symplectic normal modes; is the ring stable, with RF?")
    return Optics(s, v[:, :4], normal, float(table.s[-1]), table.gamma, ring, maps, table)
