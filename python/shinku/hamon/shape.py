"""Current in the wall of a beam pipe of any cross section (docs/hamon.md)."""

import math
from dataclasses import dataclass

import numpy as np

_SMALLEST = 1e-8        # piece next to an edge, in units of twice the largest distance from the beam


@dataclass(frozen=True)
class WallCurrent:
    """Result of ``wall_current``: one value for each of the short pieces of the outline."""

    points: np.ndarray      # (n, 2) middle of each piece [m], in the coordinates of the outline
    lengths: np.ndarray     # of each piece [m]
    density: np.ndarray     # current along the beam per length of the outline, for a beam of 1 [1/m]

    @property
    def radius(self) -> float:
        """Radius [m] of the round pipe that takes the same power per metre from a beam on its
        axis. With it ``wall_impedance`` holds for this cross section."""
        return 1 / (2 * math.pi * float(self.lengths @ self.density**2))

    @property
    def heat(self) -> np.ndarray:
        """Share of the power per length of the outline [1/m]: times W/m, the W/m^2 at ``points``."""
        return self.density**2 / float(self.lengths @ self.density**2)


def goes_around(outline, point):
    """Whether the closed outline (n, 2) goes around the point (x, y)."""
    d = outline - point
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = np.diff(np.r_[a, a[0]])
    return abs(np.sum((turn + math.pi) % (2 * math.pi) - math.pi)) > math.pi


def _edges(p):
    """Corners of the polygon that point into the pipe by more than 10 degrees."""
    d = np.roll(p, -1, axis=0) - p
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = (a - np.roll(a, 1) + math.pi) % (2 * math.pi) - math.pi
    return p[turn * np.sign(turn.sum()) < -math.radians(10)]


def _cut(u, v, step, edges):
    """Starts of the pieces of the side from u to v, smaller and smaller towards an edge."""
    size = math.hypot(*(v - u))
    at = [0.0]
    while at[-1] < size:
        here = u + (v - u) * at[-1] / size
        near = np.hypot(*(edges - here).T).min() if len(edges) else math.inf
        # going away from an edge, pieces grow with the distance; towards one they shrink
        at.append(at[-1] + min(step, max(0.3 * near, _SMALLEST)))
    at = np.array(at[:-1]) * size / at[-1]
    return u + (v - u) * (at / size)[:, None]


def _solve(p, step):
    """Pieces of at most step along the closed polygon p, beam at the origin: their middles, lengths
    and densities."""
    edges = _edges(p)
    a = np.vstack([_cut(u, v, step, edges) for u, v in zip(p, np.roll(p, -1, axis=0))])
    d = np.roll(a, -1, axis=0) - a
    size = np.hypot(*d.T)
    t, m = d / size[:, None], a + d / 2
    # potential -ln(r) of each piece at each middle, in closed form
    r = m[:, None] - a[None]
    along = (r * t).sum(-1)
    off = np.abs(r[..., 0] * t[:, 1] - r[..., 1] * t[:, 0])

    def part(u):
        with np.errstate(divide="ignore", invalid="ignore"):
            log = np.where(u == 0, 0.0, 0.5 * u * np.log(u * u + off * off))
        return log - u + off * np.arctan2(u, off)

    g = part(along - size) - part(along)
    return m, size, np.linalg.solve(g, -np.log(np.hypot(*m.T)))


def wall_current(outline, beam=(0.0, 0.0), tolerance=1e-3) -> WallCurrent:
    """Current that a thin beam at the speed of light draws along the wall of a uniform pipe.

    outline: (n, 2) corners of the closed inner cross section [m], without crossing itself; curves as
    many short pieces. beam: position of the beam [m]. The pieces are halved until the radius
    stays within tolerance (relative).

    The fields are those of a perfect conductor, which are static across the pipe; the small resistance
    of the wall then takes power where this current flows. At a sharp edge that points into the
    pipe the density grows without limit, and the real one is less, over about a skin depth."""
    p, beam = np.asarray(outline, dtype=float), np.asarray(beam, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or beam.shape != (2,) or not (
            np.isfinite(p).all() and np.isfinite(beam).all()):
        raise ValueError("outline: one row x, y per corner; beam: x, y")
    p = p[np.hypot(*(p - np.roll(p, 1, axis=0)).T) > 0]
    if len(p) < 3 or not goes_around(p, beam):
        raise ValueError("the outline does not go around the beam")
    scale = 2 * np.hypot(*(p - beam).T).max()           # the equation has no solution near a size of 1
    q = (p - beam) / scale
    step, last = np.hypot(*(q - np.roll(q, 1, axis=0)).T).sum() / 100, None
    for _ in range(6):
        m, size, density = _solve(q, step)
        found = WallCurrent(m * scale + beam, size * scale, density / scale)
        if last is not None and abs(found.radius / last - 1) <= tolerance:
            return found
        last, step = found.radius, step / 2
    raise ArithmeticError("the current in the wall does not converge: sharp edges close to the beam?")
