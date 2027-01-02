"""Power that the bunches lose to the walls of a ring, section by section (docs/hamon.md)."""

import csv
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .._check import array as _array
from ..constants import C_LIGHT
from .impedance import frequency_range, wall_impedance
from .loss import line_power, loss_factor
from .sections import Ring


@dataclass(frozen=True)
class Heating:
    """Result of ``wall_heating``. Arrays have one value per section of the ring, nan where the
    section is not evaluated."""

    ring: Ring
    bunch: object
    current: float              # [A]
    charges: np.ndarray         # [C] of each bucket, 0 if empty
    loss_factors: np.ndarray    # [V/C]
    power: np.ndarray           # [W], each bunch alone
    outside: np.ndarray         # share of it from frequencies outside ``frequency_range``
    tolerance: float            # of that range
    lines: float                # [W] all evaluated sections, with the fields of the other bunches

    @property
    def frequency(self) -> float:
        """Frequency of revolution [Hz], at the speed of light."""
        return C_LIGHT / self.ring.circumference

    @property
    def per_metre(self) -> np.ndarray:
        """Power [W/m] of each section, over the whole circumference of its wall."""
        with np.errstate(invalid="ignore"):
            return self.power / np.array([s.length or np.nan for s in self.ring.sections])

    @property
    def total(self) -> float:
        """Power [W] of the evaluated sections, each bunch alone."""
        return float(np.nansum(self.power))

    @property
    def neighbours(self) -> float:
        """Relative change of the total by the fields of the other bunches and earlier turns."""
        return self.lines / self.total - 1 if self.total else 0.0

    def report(self) -> str:
        """Text: what was assumed, the power by section, and what is missing."""
        c, full = self.ring.coverage(), self.charges[self.charges > 0]
        what = "ring" if c.complete else "sum of the evaluated parts"
        lines = [f"{what}: {self.total:.4g} W, loss factor {1e-12 * np.nansum(self.loss_factors):.4g} "
                 f"V/pC, {self.total / self.current:.4g} eV per electron and turn",
                 f"{self.current:g} A in {len(full)} of {len(self.charges)} buckets, "
                 f"{1e9 * full.min():.3g} to {1e9 * full.max():.3g} nC, rms length "
                 f"{1e3 * self.bunch.length:.3g} mm",
                 f"each bunch alone; with the fields of the others {100 * self.neighbours:+.2g} %",
                 f"length: formula {c.formula:g} m, approximation {c.approximation:g} m, not "
                 f"evaluated {c.not_evaluated:g} m, not listed {c.not_listed:g} m; steps not evaluated: "
                 f"{len(c.steps)}"]
        width = max(len(s.name) for s in self.ring.sections)
        lines.append(f"  {'section':{width}} {'start [m]':>9} {'power [W]':>10} {'[W/m]':>8} "
                     f"{'outside range':>14}")
        for s, p, q, x in zip(self.ring.sections, self.power, self.per_metre, self.outside):
            lines.append(f"  {s.name:{width}} {s.start:9g} "
                         + (f"{p:10.4g} {q:8.3g} {100 * x:12.2g} %" if s.evaluated else
                            f"{'not evaluated':>19}")
                         + ("  (approximation)" if s.status == "approximation" else ""))
        return "\n".join(lines)

    def write(self, path):
        """Table (CSV) of the sections: empty cells where not evaluated."""
        with open(path, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(["name", "start", "end", "status", "material", "source", "note",
                        "loss factor [V/C]", "power [W]", "power [W/m]",
                        f"share outside the {100 * self.tolerance:g} % range"])
            for s, *values in zip(self.ring.sections, self.loss_factors, self.power, self.per_metre,
                                  self.outside):
                w.writerow([s.name, s.start, s.end, s.status, s.material, s.source, s.note]
                           + [float(v) if s.evaluated else "" for v in values])


def _charges(current, fill, frequency):
    """Charge [C] of each bucket."""
    if np.ndim(fill) == 0:
        if int(fill) != fill or fill < 1:
            raise ValueError("fill: a number of bunches, or the relative charge of each bucket")
        fill = np.ones(int(fill))
    q = _array(fill)
    if q.ndim != 1 or not q.any():
        raise ValueError("fill: no bunches")
    return q / q.sum() * current / frequency


def wall_heating(ring, bunch, current, fill, tolerance=0.01) -> Heating:
    """Power that the beam loses to the resistance of the walls of a ``Ring``, by section.

    bunch: ``GaussianBunch`` or ``ProfileBunch``, the same shape for all. current: of the beam [A].
    fill: relative charge of each bucket around the ring, 0 for an empty one; a number means so
    many equal bunches at equal distances. tolerance: of ``frequency_range``, for the share of the
    power from frequencies where the formula does not hold.

    The power of the sections is that of each bunch alone, loss factor x sum of charge^2 x frequency of
    revolution. As a check, ``Heating.lines`` is the sum over the harmonics of the revolution with the
    fill, for the evaluated sections together: it has the fields that the other bunches and the
    earlier turns have left. Where the two differ much, bunches alone are not enough."""
    current = float(_array(current, positive=True))
    frequency = C_LIGHT / ring.circumference
    q = _charges(current, fill, frequency)

    kinds = defaultdict(list)
    for i, s in enumerate(ring.sections):
        if s.evaluated:
            kinds[s.radius, s.conductivity, s.permeability, s.thickness].append(i)
    k, outside = (np.full(len(ring.sections), np.nan) for _ in range(2))
    sizes = np.array([s.length for s in ring.sections])
    for (b, sigma, mu, d), which in kinds.items():
        def wall(f, b=b, sigma=sigma, mu=mu):
            return wall_impedance(f, b, sigma, mu)

        one = loss_factor(wall, bunch)
        low, high = frequency_range(b, sigma, d, mu, tolerance)
        inside = loss_factor(wall, bunch, low=low, high=high) if low < high else 0.0
        k[which], outside[which] = one * sizes[which], max(0.0, 1 - inside / one)

    def walls(f):
        return sum(sizes[which].sum() * wall_impedance(f, b, sigma, mu)
                   for (b, sigma, mu, d), which in kinds.items())

    lines = line_power(walls, bunch, q, frequency) if kinds else 0.0
    return Heating(ring, bunch, current, q, k, k * np.sum(q**2) * frequency, outside, tolerance,
                   lines)
