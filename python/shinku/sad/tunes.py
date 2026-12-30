"""Set the tunes of a lattice with chosen quadrupoles, e.g. to the tunes measured in the machine
(docs/errors.md, "Setting the tunes")."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .export import with_errors
from .runner import SadError, run_sad, select_line

_CALC = "RAD; RADCOD; CALC6D; CALC; NOCALC6D; NORAD; CALC;\n"


@dataclass
class Tunes:
    """setup: FFS commands that set K1; k1: name -> new K1; change: name -> change of K1;
    tunes: (nux, nuy) reached; left: largest remaining difference, relative to the tolerances."""

    setup: str
    k1: dict
    change: dict
    tunes: tuple
    left: float


def match_tunes(lattice: str, line, elements, nux: float, nuy: float, keep=None, setup="",
                tolerance: float = 1e-6, steps: int = 6, sad=None, timeout: float = 600) -> Tunes:
    """Change K1 of ``elements`` (names; all magnets of a name together) as little as possible
    until the tunes, integer part included, are nux and nuy.

    keep: an element behind the last of the quadrupoles where beta and alpha of both planes are
    kept, so that the optics outside the section stays as it was if all the quadrupoles lie in one
    section. This takes 6 quadrupoles or more. The lattice selects the line itself when ``line`` is
    None. Newton steps, with the optics on the closed orbit that radiation and RF give, as in
    ``linear_optics``. The commands go to ``setup`` of the other tools.
    """
    names = list(elements)
    need = 6 if keep else 2
    if len(set(names)) != len(names) or len(names) < need:
        raise ValueError(f"needs {need} or more different quadrupoles")
    head = select_line(lattice, line) + with_errors(setup)
    ask = ['Twiss["NX","$$$"]/2/Pi', 'Twiss["NY","$$$"]/2/Pi']
    if keep:
        ask += [f'Twiss["{p}","{keep}"]' for p in ("BX", "AX", "BY", "AY")]

    def optics(values):
        body = "".join(
            "".join(f'LINE["K1","{n}"]={v:.17g};\n' for n, v in zip(names, k)) + _CALC
            + "".join(f'Print["RES r{i}x{j} ",{e}];\n' for j, e in enumerate(ask))
            for i, k in enumerate(values))
        r = run_sad(f'{head}\nCELL; $FORM="S17.15";\n{body}abort;\n',
                    sad, timeout)
        # Failed closed orbits can produce finite zero tunes and a zero exit status.
        # SAD writes "Horizontal", "Vertical" or "Horizontal/Vertical Unstable."
        problem = next((line.strip() for line in r.log.splitlines()
                        if "Unstable" in line or "losed orbit not found" in line), None)
        if problem or r.returncode:
            raise SadError(f"invalid tune response: {problem or r.log[-500:]}")
        try:
            v = np.array([[float(r.values[f"r{i}x{j}"][0]) for j in range(len(ask))]
                          for i in range(len(values))])
        except (KeyError, ValueError) as exc:
            raise SadError("SAD gave no optics\n" + r.log[-2000:]) from exc
        if not np.all(np.isfinite(v)):
            raise SadError("no stable optics")
        return v

    r = run_sad(head + '\n$FORM="S17.15"; CELL; CALC;\n' + "".join(
        f'Print["RES k{i} ",LINE["K1","{n}"]];\n' for i, n in enumerate(names)) + "abort;\n",
        sad, timeout)
    try:
        k0 = np.array([float(r.values[f"k{i}"][0]) for i in range(len(names))])
    except (KeyError, ValueError) as exc:
        raise ValueError("an element is not in the line or has no K1") from exc
    first = optics([k0])[0]
    goal, scale = first.copy(), np.full(len(ask), 1.0)
    goal[:2] = nux, nuy
    if keep:
        scale[[2, 4]] = first[[2, 4]]
        scale[2:] *= 100.0                      # beta and alpha to 100 times the tolerance
    k, h = k0.copy(), 1e-6
    for step in range(steps + 1):
        a = optics([k, *(k + h * np.eye(len(k)))])
        left = (a[0] - goal) / scale
        if np.abs(left).max() < tolerance:
            break
        if step == steps:
            raise SadError(f"tunes not reached: {a[0][:2]} instead of {nux}, {nuy}")
        k = k - np.linalg.lstsq(((a[1:] - a[0]) / scale / h).T, left, rcond=1e-10)[0]
    # Re-evaluate the accepted strengths without the finite-difference trials.
    verified = optics([k])[0]
    left = (verified - goal) / scale
    if not np.isfinite(left).all() or np.abs(left).max() >= tolerance:
        raise SadError(f"independent tune verification failed: {verified} instead of {goal}")
    text = "".join(f'LINE["K1","{n}"]={v:.17g};\n' for n, v in zip(names, k)) + "CALC;\n"
    return Tunes(text, dict(zip(names, k)), dict(zip(names, k - k0)), tuple(verified[:2]),
                 float(np.abs(left).max() / tolerance))
