"""Steady flow of rarefied gas between the patches of a chamber.

With the matrix G of ``shinku.kiryu.patches`` the rate x_j at which molecules
arrive per area of patch j follows from the balance

    A_j x_j = sum_i G_ij (q_i / A_i + (1 - c_i) x_i),

q_i: gas from the patch [1/s], c_i: part of the arriving molecules that is pumped.
The system is symmetric in y = (1 - c) x and is solved to rounding accuracy; no
molecule is followed. The mass of the gas enters only in the conversion between
rates, pumping speeds and pressures.

Pressures are those of a gas at the temperature of the wall with the density found:
p = 4 k T x / v on the wall. At a point inside, the density is the mean over all
directions of 4 J / v, J being what leaves the wall seen in that direction per area.

Walls of different temperature (``Kiryu.set_temperature``): the balance above counts
molecules and holds unchanged. Molecules leave a wall with its temperature (full
accommodation), so only v and T in the conversions are those of the wall: 4 k T x / v
at a patch is the pressure of a gas at the temperature of that patch, and inside the
sum over the directions takes v, and T for the pressure, of the wall seen there. Two
closed volumes joined by a tube then have pressures in the ratio of the square roots
of their temperatures (thermal transpiration).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg, splu

from ..constants import K_BOLTZMANN
from .gas import mean_speed
from .patches import Exchange


@dataclass
class Pump:
    """A pumping surface: strips of the wall (``Patches.select``) and the part of
    the arriving molecules that stays, per gas (a number or a dict)."""

    name: str
    strips: np.ndarray
    capture: object

    def value(self, gas):
        """The part of the molecules of this gas that stays when they hit the pump."""
        return float(self.capture.get(gas, 0.0) if isinstance(self.capture, dict)
                     else self.capture)


@dataclass
class Solution:
    """Steady state for one gas. Rates in molecules/s."""

    exchange: Exchange
    gas: object
    temperature: float
    rate: np.ndarray            # arriving per area [1/(s m^2)]
    leaving: np.ndarray         # leaving per area, gas from the wall included
    source: np.ndarray          # [1/s] per patch
    pumped: dict = field(default_factory=dict)      # name -> [1/s]
    wall: np.ndarray = None     # temperature of every patch [K], None: ``temperature``

    def _wall(self):
        return self.temperature if self.wall is None else self.wall

    @property
    def pressure(self):
        """Pressure on every patch [Pa], of a gas at the temperature of the patch."""
        t = self._wall()
        return 4 * K_BOLTZMANN * t / mean_speed(self.gas, t) * self.rate

    def gauge_pressure(self, temperature=293.15):
        """Pressure in a gauge at this temperature [K] that is joined to the chamber by a
        small opening, for every patch [Pa]. Over a wall at the temperature T it is
        sqrt(temperature / T) times ``pressure``."""
        return 4 * K_BOLTZMANN * temperature / mean_speed(self.gas, temperature) * self.rate

    def pressure_at(self, view):
        """Pressure at the points of a ``view`` [Pa]: a third of the density of momentum flow
        in all three directions."""
        t = self._wall()
        return view @ (4 * K_BOLTZMANN * t / mean_speed(self.gas, t) * self.leaving)

    def density_at(self, view):
        """Molecules per volume at the points of a ``view`` [1/m^3]."""
        return view @ (4 / mean_speed(self.gas, self._wall()) * self.leaving)

    def throughput(self, name=None):
        """Gas load [Pa m^3/s] at ``temperature``: of one pump, or all the sources."""
        n = self.source.sum() if name is None else self.pumped[name]
        return n * K_BOLTZMANN * self.temperature


class Kiryu:
    """A chamber: the exchange matrix and its pumps."""

    def __init__(self, exchange: Exchange, temperature: float = 293.15):
        self.exchange, self.temperature = exchange, float(temperature)
        self.patches = exchange.patches
        self.pumps: list[Pump] = []
        self.wall = None            # temperature of every patch [K] if they differ

    def set_temperature(self, strips, temperature):
        """Temperature [K] of part of the wall, whole patches (``Patches.select`` by tag). The
        rest keeps the temperature of the model, to which speeds of pumps (gas of that
        temperature arriving) and gas loads in Pa m^3/s refer everywhere."""
        if not (np.isfinite(temperature) and temperature > 0):
            raise ValueError("temperatures are in K, above 0")
        cells = self.whole(strips)
        if self.wall is None:
            self.wall = np.full(len(self.patches), self.temperature)
        self.wall[cells] = temperature

    def whole(self, strips):
        """Mask of the patches that these strips make up; an error if they cover some only in
        part."""
        p, strips = self.patches, np.asarray(strips)
        chosen = np.zeros(len(p.strip_patch), dtype=bool)
        chosen[strips] = True
        part = np.bincount(p.strip_patch, weights=chosen, minlength=len(p))
        whole = np.bincount(p.strip_patch, minlength=len(p))
        if not chosen.any():
            raise ValueError("no surface selected")
        if np.any((part > 0) & (part < whole)):
            raise ValueError("a patch can have only one kind of wall and one temperature: select by "
                             "tag")
        return part > 0

    def add_pump(self, name, strips, speed=None, sticking=None):
        """A pump on part of the wall. strips: from ``Patches.select``. speed:
        [m^3/s], relative to the pressure of the gas arriving at that surface;
        sticking: part of the arriving molecules that stays. Either a number or
        {gas: value} (other gases are not pumped)."""
        if (speed is None) == (sticking is None):
            raise ValueError("give either speed or sticking")
        if any(p.name == name for p in self.pumps):
            raise ValueError(f"there is already a pump {name!r}")
        strips = np.asarray(strips)
        area = self.strip_area[strips].sum()
        if not area > 0:
            raise ValueError(f"pump {name!r}: no surface selected")
        if speed is None:
            c = sticking
        elif isinstance(speed, dict):
            c = {g: 4 * v / (area * mean_speed(g, self.temperature)) for g, v in speed.items()}
        else:
            raise ValueError("a speed depends on the gas: give {gas: speed}")
        for g, v in (c.items() if isinstance(c, dict) else [("every gas", c)]):
            if not 0 <= v <= 1:
                raise ValueError(f"pump {name!r}, {g}: {v:.3g} of the arriving molecules would "
                                 f"have to stay; the surface of {area:.3g} m^2 is too small")
        self.pumps.append(Pump(name, strips, c))
        return c

    @property
    def strip_area(self):
        """Areas of the strips, consistent with the areas of the patches in G
        (what a side chamber cuts out is taken off evenly in a patch)."""
        p, e = self.patches, self.exchange
        return p.strip_area * (e.area / p.area)[p.strip_patch]

    def capture(self, gas):
        """Pumped part per patch, and the same per pump."""
        p, e = self.patches, self.exchange
        each = {}
        for q in self.pumps:
            a = np.bincount(p.strip_patch[q.strips], weights=self.strip_area[q.strips],
                            minlength=len(p))
            each[q.name] = q.value(gas) * a / np.where(e.area > 0, e.area, 1.0)
        total = sum(each.values()) if each else np.zeros(len(p))
        if np.any(total > 1 + 1e-9):
            raise ValueError("pumps overlap: more than all arriving molecules would be pumped")
        return np.minimum(total, 1.0), each

    def solve(self, source, gas="CO", rtol=1e-10) -> Solution:
        """source: molecules/s from each patch."""
        e = self.exchange
        q = np.asarray(source, dtype=float)
        if q.shape != e.area.shape:
            raise ValueError("source: one rate per patch")
        c, each = self.capture(gas)
        if np.any(q[e.area <= 0] != 0):
            raise ValueError("gas from a patch that is not in the chamber")
        if not np.any(c * e.area > 0):
            raise ValueError(f"nothing pumps {gas}: there is no steady state")
        A = np.where(e.area > 0, e.area, 1.0)
        b = e.G @ (q / A)
        back = np.nonzero((c < 1 - 1e-12) & (e.area > 0))[0]
        y = np.zeros(len(A))
        y[back] = self._system(back, c, A, b[back], rtol)
        x = (b + e.G @ y) / A
        out = Solution(e, gas, self.temperature, x, q / A + y, q,
                       wall=None if self.wall is None else self.wall.copy())
        out.pumped = {k: float((v * e.area * x).sum()) for k, v in each.items()}
        return out

    def response(self, view, gas="CO", rtol=1e-8):
        """Pressure at each point of a ``view`` for one molecule/s from each patch
        [Pa s], shape (points, patches): ``response(v, g) @ source`` is what
        ``solve(source, g).pressure_at(v)`` gives. One solution per point serves
        every source, so it suits fits to gauges and ranges of yields."""
        e = self.exchange
        c, _ = self.capture(gas)
        if not np.any(c * e.area > 0):
            raise ValueError(f"nothing pumps {gas}: there is no steady state")
        A = np.where(e.area > 0, e.area, 1.0)
        back = np.nonzero((c < 1 - 1e-12) & (e.area > 0))[0]
        t = self.temperature if self.wall is None else self.wall
        scale = 4 * K_BOLTZMANN * t / mean_speed(gas, t)
        out = np.asarray(view.toarray() if sparse.issparse(view) else view, dtype=float) * scale
        for v in np.atleast_2d(out):
            y = np.zeros(len(A))
            if np.any(v[back]):
                y[back] = self._system(back, c, A, v[back], rtol)
            v += e.G @ y
        return out / A * (e.area > 0)

    def _system(self, i, c, A, b, rtol):
        return self._solver(i, A[i] / (1 - c[i]), rtol)(b)

    def _solver(self, i, d, rtol):
        """Solves (diag(d) - G) y = b on the patches i, for any number of b."""
        G = self.exchange.G[i][:, i]
        if len(i) <= 2500:
            M = -G.toarray()
            M[np.diag_indices(len(i))] += d
            f = cho_factor(M, overwrite_a=True)
            return lambda b: cho_solve(f, b)
        M = (sparse.diags(d) - G).tocsr()
        # two levels: every patch, and the cells along the chamber
        cell = np.unique(self.patches.piece[i], return_inverse=True)[1]
        R = sparse.csr_matrix((np.ones(len(i)), (cell, np.arange(len(i)))))
        coarse = splu((R @ M @ R.T).tocsc())
        inv = 1 / M.diagonal()

        def smooth(r):
            z = 0.7 * inv * r
            z += R.T @ coarse.solve(R @ (r - M @ z))
            return z + 0.7 * inv * (r - M @ z)

        def solve(b):
            y, info = cg(M, b, rtol=rtol, atol=0.0, maxiter=2000,
                         M=LinearOperator(M.shape, matvec=smooth))
            if info:
                raise RuntimeError("the linear solver did not converge")
            return y
        return solve


def view(patches, points, n_rays: int = 4096, seed: int = 1):
    """What is seen from points inside the chamber: a matrix (points, patches)
    for ``Solution.pressure_at``. points: (n, 3) in the frame of the scene."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    n = len(points)
    rng = np.random.default_rng(seed)
    k = np.arange(n_rays) + 0.5
    z = 1 - 2 * k / n_rays                      # Fibonacci sphere, turned for each point
    phi = np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z * z)
    d0 = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    out = []
    for a in range(0, n, 500):
        p = points[a:a + 500]
        turn = np.linalg.qr(rng.standard_normal((len(p), 3, 3)))[0]
        d = np.einsum("nij,kj->nki", turn, d0).reshape(-1, 3)
        h = patches.scene.trace(np.repeat(p, n_rays, axis=0), d)
        j = patches.find(h.object, h.prim, h.u, h.v)
        row = np.repeat(np.arange(len(p)), n_rays)
        ok = j >= 0
        out.append(sparse.csr_matrix((np.full(ok.sum(), 1.0 / n_rays), (row[ok], j[ok])),
                                     shape=(len(p), len(patches))))
    out = sparse.vstack(out).tocsr()
    low = np.asarray(out.sum(axis=1)).ravel().min()
    if low < 0.999:
        warnings.warn(f"from some points only {100 * low:.1f}% of the directions end on a wall: "
                      "the pressure there is too low (points outside the chamber, or openings)",
                      stacklevel=2)
    return out
