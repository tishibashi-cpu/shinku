"""The individual checks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Callable

from ..sad import SadError, run_sad
from .lattices import FODO_BEND_LENGTH, FODO_RING, PHOTON_LINE


class Status(str, Enum):
    """Verdict of a check."""

    OK = "ok"            # behaves correctly
    BUG = "bug"          # shows a bug that SAD's maintainer has confirmed
    DIFFERS = "differs"  # differs from theory; not confirmed as a bug by SAD's authors
    UNKNOWN = "unknown"  # neither: the check could not decide


@dataclass
class CheckResult:
    """Result of one check."""

    name: str
    status: Status
    value: float          # the measured quantity
    expected_ok: float    # its value according to theory
    expected_bug: float   # its value in SAD builds that differ
    summary: str          # what differs
    detail: str = ""      # how the value was obtained, or why it is unknown
    patch: str | None = None  # name of a patch in sadcheck/patches, if any
    experimental: bool = False  # the patch is a proposal, not confirmed by SAD's authors

    def to_dict(self) -> dict:
        """For JSON."""
        d = asdict(self)
        d["status"] = self.status.value
        return d


def classify(value: float, ok: float, bug: float, tol: float) -> Status:
    """OK or BUG if value is within tol (relative to |bug - ok|) of either."""
    span = abs(bug - ok)
    if abs(value - ok) <= tol * span:
        return Status.OK
    if abs(value - bug) <= tol * span:
        return Status.BUG
    return Status.UNKNOWN


# ---------------------------------------------------------------------------
# 1. tphrec: PhotonList directions get the beam angle twice

TPHREC_PY0 = 1e-3


def check_tphrec(sad=None) -> CheckResult:
    """Vertical angle of photons from a beam with y' = 1e-3 in a horizontal bend.

    The photon directions should follow the beam (ratio 1). The bug in
    tphrec (src/photons.f) rotated the frame by the beam angles and then
    applied them again, giving ratio 2 (and twice the opening angle).
    """
    script = PHOTON_LINE + f"""
np0=2000;
med[v_]:=Sort[v][[Floor[Length[v]/2]]];
run[tag_,py0_]:=Module[{{beam,res,pl,n}},
  beam={{1,{{Table[0.,{{np0}}],Table[0.,{{np0}}],Table[0.,{{np0}}],Table[py0,{{np0}}],
         Table[0.,{{np0}}],Table[0.,{{np0}}],Table[1.,{{np0}}]}}}};
  FFS["RAD FLUC PHOTONS"];
  res=TrackParticles[beam,4];
  pl=PhotonList;
  n=Map[Function[{{p}},p[[7]]/Sqrt[p[[5]]^2+p[[6]]^2+p[[7]]^2]],pl];
  Print["RES ",tag," ",Length[pl]," ",med[n]];
  FFS["NORAD NOFLUC NOPHOTONS"]];
run["N0",0.];
run["NY",{TPHREC_PY0}];
end;
STOP;
"""
    res = run_sad(script, sad=sad, timeout=300, saved=False)
    nphot = res.float("NY", 0)
    ratio = abs(res.float("NY", 1) - res.float("N0", 1)) / TPHREC_PY0
    status = classify(ratio, 1.0, 2.0, 0.1) if nphot > 100 else Status.UNKNOWN
    return CheckResult(
        name="tphrec_direction",
        status=status, value=ratio, expected_ok=1.0, expected_bug=2.0,
        summary="PhotonList directions carry twice the beam angle and twice the "
                "radiation opening angle (tphrec in src/photons.f).",
        detail=f"median vertical photon angle / beam angle y' = {TPHREC_PY0:g}, "
               f"{nphot:.0f} photons",
        patch="tphrec_direction.patch")


# ---------------------------------------------------------------------------
# 2. tbende: radiation in the exit fringe ramp in Emittance[]

FRINGE_LENGTH = 0.3


def _u0(fb1=0.0, fb2=0.0, sad=None) -> float:
    script = FODO_RING.format(fb1=fb1, fb2=fb2) + """
CALC; emi=Emittance[];
Print["RES U0 ",EnergyLossU0/.emi];
end;
STOP;
"""
    return run_sad(script, sad=sad, timeout=300, saved=False).float("U0")


def check_tbende_exit_ramp(sad=None) -> CheckResult:
    """U0 with a fringe ramp at the exit only, against the entrance only.

    A linear ramp of length F at one edge lowers U0 by g^2 F / 6 per bend,
    the same at either edge (ratio 1). Without the radiation of the high-field
    half of the exit ramp (tbende in src/tbende.f) U0 falls about 2.9 times as
    much as with the entrance ramp in this lattice.
    """
    u_hard = _u0(sad=sad)
    u_in = _u0(fb1=FRINGE_LENGTH, sad=sad)
    u_out = _u0(fb2=FRINGE_LENGTH, sad=sad)
    d_in, d_out = u_hard - u_in, u_hard - u_out
    expected = FRINGE_LENGTH / (6 * FODO_BEND_LENGTH)  # relative drop per ramp
    ratio = d_out / d_in if d_in > 0 else math.nan
    entrance_ok = abs(d_in / u_hard - expected) < 0.05 * expected
    # The ratio depends on the lattice; 2.87 here. Anything clearly above 1.
    if not entrance_ok or not math.isfinite(ratio):
        status = Status.UNKNOWN
    elif abs(ratio - 1) < 0.05:
        status = Status.OK
    elif ratio > 1.5:
        status = Status.DIFFERS
    else:
        status = Status.UNKNOWN
    return CheckResult(
        name="tbende_exit_ramp",
        status=status, value=ratio, expected_ok=1.0, expected_bug=2.87,
        summary="Emittance[]: the exit fringe ramp of a bend with ANGLE /= 0 and "
                "K1 = 0 radiates less than theory gives (tbende in src/tbende.f), "
                "so U0 and the quantum excitation are smaller. Not confirmed as a "
                "bug by the authors of SAD.",
        detail=f"U0 drop exit/entrance ramp (FB = {FRINGE_LENGTH} m); entrance "
               f"drop {d_in / u_hard:.4%} vs analytic {expected:.4%}",
        patch="tbende_exit_ramp.patch", experimental=True)


CHECKS: dict[str, Callable[..., CheckResult]] = {
    "tphrec_direction": check_tphrec,
    "tbende_exit_ramp": check_tbende_exit_ramp,
}


def run_checks(sad=None, names=None) -> list[CheckResult]:
    """Run the checks (names: only these) on a SAD executable."""
    results = []
    for name, func in CHECKS.items():
        if names and name not in names:
            continue
        try:
            results.append(func(sad=sad))
        except SadError as exc:
            results.append(CheckResult(name, Status.UNKNOWN, math.nan, math.nan,
                                       math.nan, "", detail=f"SAD failed: {exc}"[:500]))
    return results
