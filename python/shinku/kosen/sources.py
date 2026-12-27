"""Synchrotron-radiation sources along the closed orbit of a SAD lattice.

The closed orbit from SAD (``shinku.sad.export``) anchors the orbit at the
entrance of every element. Inside an element the orbit is integrated (RK4)
in the element's fields, and the local bending curvature of the orbit gives
the radiated power, photon flux and critical energy per unit length. The
result is a deterministic description of the sources, to be used for direct
light and as the start of Monte Carlo photons.

Conventions
-----------
* Coordinates x, y [m] and slopes x' = dx/ds, y' = dy/ds relative to the
  hard-edge reference orbit (SAD's px, py divided by 1 + delta).
* Normalised fields b = B / (B rho_0) [1/m]: for a multipole of strength
  K_n over length L, b_y + i b_x = K_n / (L n!) (x + i y)^n.
* Equations of motion in the frame of an element (rotated by ROTATE, with
  the reference curvature h along +x of that frame), paraxial::

      x'' = (1 + h x) (h - (1 + h x) b_y / (1 + delta))
      y'' = (1 + h x)^2 b_x / (1 + delta)

* Bend fringe ramps (FRINGE /= 0): the dipole field rises linearly over
  F1 + FB1 at the entrance and F1 + FB2 at the exit, centred on the
  hard edge, as in SAD's Emittance[] (U0 lower by g^2 F / 6 per edge).
  The half of a ramp outside the magnet is emitted in front of / behind
  it. The orbit is integrated with the hard-edge field; the change of the
  orbit slope inside a ramp (up to h F / 8) is added to the photon
  direction (the change of position, about h F^2 / 48, is neglected).

Not yet handled: element misalignments other than DX/DY offsets,
quadrupole fringe fields, multipoles above octupole. A warning is given for
unknown element types (treated as drifts).

Slices of elements with a field are kept even where the orbit does not
radiate (an orbit on the axis of a quadrupole): particles of the beam off
the axis do (``beamlet_curvature``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np

from ..constants import ALPHA, C_LIGHT, HBARC, MC2, R_E
from ..sad.export import ElementTable

THIN_TYPES = {"MARK", "MONI", "APERT", "CAVI", "END", "BEAMBEAM", "COORD", "MAP", "SOL"}
FIELD_TYPES = {"DRIFT", "BEND", "QUAD", "SEXT", "OCT", "MULT"}


@dataclass
class Sources:
    """Source points (slice centres) along the closed orbit, per particle."""

    s: np.ndarray        # [m]
    ds: np.ndarray       # slice length along the reference orbit [m]
    dl: np.ndarray       # path length of the orbit over the slice [m]
    delta: np.ndarray    # energy offset of the orbit (dp/p0)
    x: np.ndarray        # orbit [m]
    xp: np.ndarray       # photon direction (orbit slope incl. ramp correction)
    y: np.ndarray
    yp: np.ndarray
    gx: np.ndarray       # bending curvature vector of the orbit [1/m]
    gy: np.ndarray       #   (direction of the centripetal acceleration)
    element: np.ndarray  # index of the element (row of the ElementTable)
    gamma: float
    gs: np.ndarray = None  # longitudinal component of the curvature [1/m]
    g2: np.ndarray = None  # mean of |curvature|^2 over the slice [1/m^2]
    part: np.ndarray = None  # field included: 0 all, 1 without, 2 only the solenoid ramps

    def __post_init__(self):
        if self.gs is None:
            self.gs = np.zeros_like(self.gx)
        if self.g2 is None:
            self.g2 = self.g**2
        if self.part is None:
            self.part = np.zeros(len(self.s), dtype=int)

    @property
    def g(self) -> np.ndarray:
        """Curvature of the path [1/m]."""
        return np.sqrt(self.gx**2 + self.gy**2 + self.gs**2)

    @property
    def gamma_local(self) -> np.ndarray:
        """Lorentz factor with the energy deviation of the closed orbit."""
        return self.gamma * (1.0 + self.delta)

    @property
    def critical_energy(self) -> np.ndarray:
        """Critical photon energy [eV]."""
        return critical_energy(self.gamma_local, self.g)

    @property
    def power(self) -> np.ndarray:
        """Radiated energy per particle per unit reference length [eV/m]."""
        # g2: Simpson's rule over the slice, exact for |g|^2 quadratic in s
        # (fringe ramps, multipole fields on a straight orbit, helices)
        return power_per_length(self.gamma_local, self.g2) * self.dl / self.ds

    @property
    def flux(self) -> np.ndarray:
        """Photons per particle per unit reference length [1/m]."""
        return flux_per_length(self.gamma_local, self.g) * self.dl / self.ds

    @property
    def mean_photon_energy(self) -> np.ndarray:
        """[eV]"""
        return 8.0 / (15.0 * math.sqrt(3.0)) * self.critical_energy

    def energy_loss(self) -> float:
        """U0 [eV]: energy radiated per particle along the line."""
        return float(np.sum(self.power * self.ds))

    def per_element(self, quantity: np.ndarray) -> dict[int, float]:
        """{row of the table: sum over its slices} of a quantity given per length."""
        out: dict[int, float] = {}
        for i, v in zip(self.element, quantity * self.ds):
            out[int(i)] = out.get(int(i), 0.0) + float(v)
        return out


def power_per_length(gamma, g2):
    """Radiated energy per particle per unit path length [eV/m] for a mean
    squared curvature g2 [1/m^2]."""
    return (2.0 / 3.0) * R_E * MC2 * gamma**4 * g2


def flux_per_length(gamma, g):
    """Photons per particle per unit path length [1/m] for curvature g."""
    return 5.0 / (2.0 * math.sqrt(3.0)) * ALPHA * gamma * g


def critical_energy(gamma, g):
    """Critical photon energy [eV] for curvature g [1/m]."""
    return 1.5 * HBARC * gamma**3 * g


SKEW_SIGN = 1.0  # b_y + i b_x = (K_n + i SK_n) z^n / (L n!), checked against SAD orbits


def _multipole_field(x, y, k):
    """b_y, b_x for complex normalised strengths per length k = [k0..k3]
    (real part normal, imaginary part skew)."""
    z = x + 1j * y          # numbers or arrays
    b = k[0] + k[1] * z
    if k[2]:                # most elements have no higher orders
        b = b + k[2] / 2 * z * z
    if k[3]:
        b = b + k[3] / 6 * z**3
    return b.real, b.imag


def _rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])  # lab-local (x, y) -> element frame


class _Element:
    """Fields and edge data of one element, in its own frame."""

    def __init__(self, table: ElementTable, i: int, bz: float = 0.0, sol_ramps=()):
        p = {k: float(v[i]) for k, v in table.param.items()}
        self.bz = bz                # hard-edge solenoid field (orbit)
        self.sol_ramps = sol_ramps  # (t_centre, length, bz_before, bz_after)
        self.type = table.type[i]
        self.length = p["L"]
        self.rot = _rotation(p["ROTATE"])
        self.offset = np.array([p["DX"], p["DY"]])
        L = self.length if self.length > 0 else 1.0
        self.h = p["ANGLE"] / L if self.type == "BEND" else 0.0
        k0 = (p["ANGLE"] + p["K0"]) if self.type == "BEND" else (
            p["K0"] if self.type == "MULT" else 0.0)
        normal = [k0, p["K1"], p["K2"], p["K3"]]
        skew = [p["SK0"], p["SK1"], p["SK2"], p["SK3"]] if self.type == "MULT" else [0.0] * 4
        self.k = [complex(a, SKEW_SIGN * b) / L for a, b in zip(normal, skew)]
        if self.type in ("DRIFT",):
            self.k = [0j] * 4
        self.e1 = p["E1"] * p["ANGLE"] + p["AE1"] if self.type == "BEND" else 0.0
        self.e2 = p["E2"] * p["ANGLE"] + p["AE2"] if self.type == "BEND" else 0.0
        fringe = self.type == "BEND" and p["FRINGE"] != 0 and self.k[0] != 0
        self.ramp_in = p["F1"] + p["FB1"] if fringe else 0.0
        self.ramp_out = p["F1"] + p["FB2"] if fringe else 0.0

    def _offset(self, x):
        return self.offset if np.ndim(x) == 0 else self.offset[:, None]

    def to_frame(self, x, xp, y, yp):
        # SAD shifts by DX, DY first, then rotates by ROTATE about the shifted axis
        u, v = self.rot @ (np.array([x, y]) - self._offset(x))
        up, vp = self.rot @ np.array([xp, yp])
        return u, up, v, vp

    def from_frame(self, u, up, v, vp):
        x, y = self.rot.T @ np.array([u, v]) + self._offset(u)
        xp, yp = self.rot.T @ np.array([up, vp])
        return x, xp, y, yp

    def _field(self, u, v, dipole_scale, t=None, part="all"):
        """Field (b_u, b_v, b_s) at (u, v), t from the entrance.

        part: "all", "body" (hard-edge solenoid, no ramps) or "ramp" (only
        the radial field of the solenoid ramps).
        """
        if part == "ramp":
            bx = by = bs = 0.0
        else:
            k = list(self.k)
            k[0] *= dipole_scale
            by, bx = _multipole_field(u, v, k)
            bs = self.bz
        if t is None or part == "body":
            return bx, by, bs
        # solenoid field ramped linearly across SOL elements with F1, and its
        # radial field b_r = -(r / 2) dbz/ds about the solenoid axis
        for tc, f, b1, b2 in self.sol_ramps:
            if abs(t - tc) < f / 2:
                if part == "all":
                    bs = b1 + (b2 - b1) * (t - tc + f / 2) / f
                x, _, y, _ = self.from_frame(u, 0.0, v, 0.0)
                rx, ry = self.rot @ np.array([x, y])
                gr = -0.5 * (b2 - b1) / f
                bx, by = bx + gr * rx, by + gr * ry
        return bx, by, bs

    def _momenta(self, state, delta):
        """Kinematic momentum (P_u, P_v, P_s) / p0 in the frame, from the slopes."""
        u, up, v, vp = state
        hx = 1.0 + self.h * u
        ps = (1 + delta) * hx / (hx * hx + up * up + vp * vp) ** 0.5
        return up * ps / hx, vp * ps / hx, ps, hx

    def deriv(self, state, delta, dipole_scale=1.0):
        """d/ds of (u, u', v, v'): Lorentz force, exact in the slopes."""
        u, up, v, vp = state
        pu, pv, ps, hx = self._momenta(state, delta)
        bu, bv, bs = self._field(u, v, dipole_scale)
        f = hx / ps   # dl/ds divided by |P|
        dpu = self.h * ps + f * (pv * bs - ps * bv)
        dpv = f * (ps * bu - pu * bs)
        dps = -self.h * pu + f * (pu * bv - pv * bu)
        upp = self.h * up * pu / ps + hx * (dpu * ps - pu * dps) / (ps * ps)
        vpp = self.h * up * pv / ps + hx * (dpv * ps - pv * dps) / (ps * ps)
        return np.array([up, upp, vp, vpp])

    def curvature(self, state, delta, dipole_scale=1.0, t=None, part="all"):
        """Curvature vector t x b / (1 + delta) of the orbit (u, v, s components).

        With t (distance from the entrance), the solenoid ramps are included
        (see _field for part).
        """
        u, _, v, _ = state
        pu, pv, ps, _ = self._momenta(state, delta)
        bu, bv, bs = self._field(u, v, dipole_scale, t, part)
        p2 = (1 + delta) ** 2
        return ((pv * bs - ps * bv) / p2, (ps * bu - pu * bs) / p2,
                (pu * bv - pv * bu) / p2)

    def edge_kick(self, state, angle):
        if angle == 0.0 or self.h == 0.0:
            return state
        u, up, v, vp = state
        t = math.tan(angle) * self.k[0].real
        return np.array([u, up + t * u, v, vp - t * v])


def _rk4(el, state, delta, ds):
    k1 = el.deriv(state, delta)
    k2 = el.deriv(state + 0.5 * ds * k1, delta)
    k3 = el.deriv(state + 0.5 * ds * k2, delta)
    k4 = el.deriv(state + ds * k3, delta)
    return state + ds / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def _ramp_scale(t, length, ramp_in, ramp_out):
    """Dipole scale at distance t from the entrance (t may be outside [0, L])."""
    f = 1.0
    if ramp_in > 0:
        f = min(f, max((t + ramp_in / 2) / ramp_in, 0.0))
    elif t < 0:
        f = 0.0
    if ramp_out > 0:
        f = min(f, max((length + ramp_out / 2 - t) / ramp_out, 0.0))
    elif t > length:
        f = 0.0
    return f


def solenoid_field(table: ElementTable) -> np.ndarray:
    """Normalized solenoid field bz = q Bz / p0 [1/m] in each element.

    As in SAD, a SOL element with BOUND set opens a solenoid region and the
    next one with BOUND closes it. The BZ (+DBZ) of a SOL element holds for
    the elements after it, up to the next SOL element. The field is along
    the reference axis of the region; a tilt of the solenoid against the
    beam is part of the lattice (skew dipoles in the slices).
    """
    bz = np.zeros(len(table))
    brho = table.momentum / C_LIGHT
    inside, cur = False, 0.0
    for i, typ in enumerate(table.type):
        if typ == "SOL":
            if inside and table.param["BOUND"][i] != 0.0:
                inside, cur = False, 0.0
            else:
                inside = True
                cur = table.charge * (table.param["BZ"][i] + table.param["DBZ"][i]) / brho
        bz[i] = cur
    if inside:
        raise ValueError("solenoid region without an end (SOL with BOUND)")
    return bz


def _slopes(orbit, bz):
    """Slopes x', y' from SAD's canonical momenta.

    In a solenoid region SAD's px, py are canonical: px = p_x - bz y / 2,
    py = p_y + bz x / 2 (in units of p0), with p_x, p_y the kinematic ones.
    """
    x, px, y, py, _, delta = orbit
    pxk, pyk = px + 0.5 * bz * y, py - 0.5 * bz * x
    pz = math.sqrt((1 + delta) ** 2 - pxk * pxk - pyk * pyk)
    return pxk / pz, pyk / pz


def with_bend_ramps(table: ElementTable) -> ElementTable:
    """Copy of the table in which every bend with F1 > 0 has its fringe ramps.

    SAD ignores F1 when FRINGE = 0 and tracks a hard edge; the sources follow
    SAD. A lattice may give the measured F1 of a magnet and leave FRINGE off
    because it does not matter for the optics. In a short magnet it does
    matter for the light: the ramps of length F1 lower the power by the
    fraction F1 / (3 L)."""
    param = {k: np.array(v, copy=True) for k, v in table.param.items()}
    bend = np.array([t == "BEND" for t in table.type])[:len(param["F1"])]
    param["FRINGE"][bend & (param["F1"] > 0)] = 1.0
    return replace(table, param=param)


def build_sources(table: ElementTable, ds_max: float = 0.05,
                  ramp_steps: int = 100, sol_ramp_steps: int = 10,
                  solenoid_ramps: str = "vector") -> tuple[Sources, np.ndarray]:
    """Slice every element and compute the sources.

    The solenoid field steps at SOL elements with F1 > 0 are linear ramps of
    length F1, with their radial field. solenoid_ramps="vector" adds that
    field to the other fields of the element (physical); "separate" emits it
    as separate sources, as SAD does (its photons then add to the count).

    Returns the sources and, for each element, the difference between the
    orbit integrated to its exit and SAD's orbit at the next entrance
    (x, x', y, y'), a check of the integration.
    """
    cols = {k: [] for k in ("s", "ds", "dl", "delta", "x", "xp", "y", "yp", "gx", "gy",
                            "gs", "g2", "element", "part")}
    if solenoid_ramps not in ("vector", "separate"):
        raise ValueError("solenoid_ramps must be 'vector' or 'separate'")
    residual = np.zeros((len(table), 4))
    make = _ElementFactory(table)

    def emit(i, s, ds, dl, delta, x, xp, y, yp, gx, gy, gs, g2, part):
        for k, v in zip(cols, (s, ds, dl, delta, x, xp, y, yp, gx, gy, gs, g2, i, part)):
            cols[k].append(v)

    for i in range(len(table) - 1):
        typ = table.type[i]
        if typ in THIN_TYPES or table.param["L"][i] == 0.0:
            continue
        if typ not in FIELD_TYPES:
            warnings.warn(f"element type {typ} ({table.name[i]}) treated as a drift")
        el = make(i)
        ramps = el.sol_ramps
        bz_all = make.bz
        x, _, y, _, _, delta = table.orbit[i]
        xp, yp = _slopes(table.orbit[i], bz_all[i])
        state = np.array(el.to_frame(x, xp, y, yp))
        s0, L = table.s[i], el.length
        radiates = el.bz != 0.0 or bool(ramps) or any(k != 0.0 for k in el.k)

        # grid of slice boundaries in t = s - s0; finer in the ramps
        knots = {0.0, L}
        for c, r in ((0.0, el.ramp_in), (L, el.ramp_out)):
            if r > 0:
                knots.update(np.linspace(c - r / 2, c + r / 2, ramp_steps + 1))
        for tc, f, _, _ in ramps:
            knots.update(t for t in np.linspace(tc - f / 2, tc + f / 2, sol_ramp_steps + 1)
                         if 0.0 <= t <= L)
        body = sorted(knots)
        grid = [body[0]]
        for a, b in zip(body[:-1], body[1:]):
            # without a field one step is exact, and there is nothing to emit
            n = max(1, math.ceil((b - a) / ds_max)) if radiates else 1
            grid.extend(np.linspace(a, b, n + 1)[1:])
        grid = np.array(grid)

        # integrate the orbit (hard-edge fields) on the grid points inside
        inside = {}
        t_prev, st = 0.0, el.edge_kick(state, el.e1)
        for t in grid:
            if 0.0 <= t <= L:
                if t > t_prev:
                    st = _rk4(el, st, delta, t - t_prev)
                    t_prev = t
                inside[t] = st.copy()
        exit_state = el.edge_kick(inside[L], el.e2)
        xo = el.from_frame(*exit_state)
        # SAD's orbit at the exit: the next row at s0 + L (a marker placed
        # inside the element with OFFSET has its own row before that)
        j = next((m for m in range(i + 1, min(i + 20, len(table)))
                  if abs(table.s[m] - (s0 + L)) < 1e-7), i + 1)
        xp1, yp1 = _slopes(table.orbit[j], bz_all[i])
        residual[i] = np.array(xo) - np.array([table.orbit[j, 0], xp1,
                                               table.orbit[j, 2], yp1])
        if not radiates:
            continue

        def orbit_at(t):
            if t < 0:   # straight line in front of the magnet
                u, up, v, vp = state
                return np.array([u + up * t, up, v + vp * t, vp])
            if t > L:
                u, up, v, vp = exit_state
                return np.array([u + up * (t - L), up, v + vp * (t - L), vp])
            return inside[t]

        # slope correction from the ramps: integral of (ramp - hard edge) field
        dslope = np.zeros(2)
        for a, b in zip(grid[:-1], grid[1:]):
            tm = 0.5 * (a + b)
            if 0.0 <= a and b <= L:   # integrate to the midpoint (exact on a helix)
                st_m = _rk4(el, inside[a], delta, 0.5 * (b - a))
            else:
                st_m = 0.5 * (orbit_at(a) + orbit_at(b))
            scale = _ramp_scale(tm, L, el.ramp_in, el.ramp_out)
            hard = 1.0 if 0.0 <= tm <= L else 0.0
            gu, gv, gs = el.curvature(st_m, delta, scale, tm)
            diff = np.zeros(2)
            if scale != hard:
                gu_h, gv_h, _ = el.curvature(st_m, delta, hard, tm)
                diff = np.array([gu - gu_h, gv - gv_h])
            slope_mid = dslope + 0.5 * (b - a) * diff
            dslope = dslope + (b - a) * diff
            u, up, v, vp = st_m
            # orbit slope change = curvature integral (curvature = acceleration)
            x, xp, y, yp = el.from_frame(u, up + slope_mid[0], v, vp + slope_mid[1])
            hx = 1.0 + (el.h * u if 0.0 <= tm <= L else 0.0)
            dl = (b - a) * math.sqrt(hx * hx + xp * xp + yp * yp)
            sa = _ramp_scale(a, L, el.ramp_in, el.ramp_out)
            sb = _ramp_scale(b, L, el.ramp_in, el.ramp_out)
            parts = ("body", "ramp") if solenoid_ramps == "separate" and ramps else ("all",)
            for part in parts:
                gu, gv, gs = el.curvature(st_m, delta, scale, tm, part)
                if part == "ramp" and gu == 0.0 and gv == 0.0 and gs == 0.0:
                    continue
                gx, gy = el.rot.T @ np.array([gu, gv])
                ga = el.curvature(orbit_at(a), delta, sa, a + 1e-12 * (b - a), part)
                gb = el.curvature(orbit_at(b), delta, sb, b - 1e-12 * (b - a), part)
                g2 = (np.dot(ga, ga) + 4 * (gu * gu + gv * gv + gs * gs) + np.dot(gb, gb)) / 6
                emit(i, s0 + tm, b - a, dl, delta, x, xp, y, yp, gx, gy, gs, g2,
                     PARTS.index(part))

    arr = {k: np.array(v) for k, v in cols.items()}
    order = np.argsort(arr["s"], kind="stable")
    src = Sources(**{k: v[order] for k, v in arr.items()}, gamma=table.gamma)
    src.element = src.element.astype(int)
    src.part = src.part.astype(int)
    return src, residual


PARTS = ("all", "body", "ramp")


class _ElementFactory:
    """Builds (and caches) the _Element of a row with its solenoid data."""

    def __init__(self, table: ElementTable):
        self.table = table
        self.bz = solenoid_field(table)
        self.sol_rows = [m for m, typ in enumerate(table.type)
                         if typ == "SOL" and table.param["F1"][m] > 0
                         and self.bz[m - 1] != self.bz[m]]
        self.cache = {}

    def __call__(self, i: int) -> "_Element":
        if i not in self.cache:
            t = self.table
            s0, L = t.s[i], t.param["L"][i]
            ramps = tuple((t.s[m] - s0, t.param["F1"][m], self.bz[m - 1], self.bz[m])
                          for m in self.sol_rows
                          if t.s[m] - t.param["F1"][m] / 2 < s0 + L
                          and t.s[m] + t.param["F1"][m] / 2 > s0)
            self.cache[i] = _Element(t, i, self.bz[i], ramps)
        return self.cache[i]


def beamlet_curvature(src: Sources, table: ElementTable, k: np.ndarray,
                      offsets: np.ndarray, factory: _ElementFactory | None = None
                      ) -> np.ndarray:
    """Curvature vectors (gx, gy, gs) [1/m] of particles off the closed orbit.

    k: source index of each particle; offsets: (m, 4) offsets (x, x', y, y')
    from the orbit of that source, in the same frame as Sources.x, xp. The
    field is evaluated at the particle's position with the same parts
    (ramps, solenoid parts) as the source.
    """
    make = factory or _ElementFactory(table)
    out = np.zeros((len(k), 3))
    k = np.asarray(k)
    order = np.argsort(k, kind="stable")
    for m in np.split(order, np.nonzero(np.diff(k[order]))[0] + 1) if len(k) else []:
        kk, off = k[m[0]], offsets[m].T          # all particles of one source
        i = int(src.element[kk])
        el = make(i)
        t = src.s[kk] - table.s[i]
        scale = _ramp_scale(t, el.length, el.ramp_in, el.ramp_out)
        state = np.array(el.to_frame(src.x[kk] + off[0], src.xp[kk] + off[1],
                                     src.y[kk] + off[2], src.yp[kk] + off[3]))
        gu, gv, gs = el.curvature(state, src.delta[kk], scale, t, PARTS[src.part[kk]])
        gx, gy = el.rot.T @ np.array(np.broadcast_arrays(gu, gv, off[0])[:2])
        out[m, 0], out[m, 1], out[m, 2] = gx, gy, gs
    return out


def sad_frame(chi1: float, chi2: float, chi3: float) -> np.ndarray:
    """Axes of SAD's local frame in global coordinates (columns x, y, s).

    Same as tfchitogeo in SAD's src/tgrot.f.
    """
    c1, c2, c3 = math.cos(chi1), math.cos(chi2), math.cos(chi3)
    s1, s2, s3 = math.sin(chi1), math.sin(chi2), math.sin(chi3)
    return np.array([
        [s1 * c3 - c1 * s2 * s3, s1 * s3 + c1 * s2 * c3, c1 * c2],
        [-c1 * c3 - s1 * s2 * s3, -c1 * s3 + s1 * s2 * c3, s1 * c2],
        [c2 * s3, -c2 * c3, s2]])


def global_coordinates(src: Sources, table: ElementTable) -> tuple[np.ndarray, np.ndarray]:
    """Global positions [m] and unit directions of the sources.

    Uses SAD's geometry at the entrance of each element and the hard-edge
    reference orbit inside it (straight, or an arc in the plane of the
    rotated bend). Points in front of / behind an element (outer halves of
    fringe ramps) are on the straight extensions.
    """
    pos, dirn, _ = global_sources(src, table)
    return pos, dirn


def global_sources(src: Sources, table: ElementTable, frames: bool = False, index=None):
    """Global positions [m], unit directions and curvature vectors [1/m].

    The curvature vector is made perpendicular to the direction; its length
    is the curvature g of the source. With frames=True, also the global
    axes of the local x, y and s (of the reference orbit at the source).
    index: only these sources (default: all).
    """
    k = np.arange(len(src.s)) if index is None else np.asarray(index)
    el, inv = np.unique(np.asarray(src.element)[k], return_inverse=True)

    def of(values):
        """Values of the elements, one row per source."""
        return np.array(values, dtype=float)[inv]

    r0 = of([table.geometry[i][:3] for i in el]).reshape(-1, 3)
    frame = of([sad_frame(*table.geometry[i][3:6]).T for i in el]).reshape(-1, 3, 3)
    ex, ey, es = frame[:, 0], frame[:, 1], frame[:, 2]
    L, angle, rot = (of(np.asarray(table.param[q])[el]) for q in ("L", "ANGLE", "ROTATE"))
    bend = of([table.type[i] == "BEND" for i in el]) > 0
    h = np.where(bend & (L > 0), angle / np.where(L > 0, L, 1.0), 0.0)
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    eu, ev = c * ex - s * ey, s * ex + c * ey        # bend plane axes
    t = src.s[k] - of(np.asarray(table.s)[el])
    ta = np.minimum(np.maximum(t, 0.0), L)           # on the arc
    curved = h != 0.0
    h1 = np.where(curved, h, 1.0)
    ca, sa = np.cos(h * ta)[:, None], np.sin(h * ta)[:, None]
    along = np.where(curved, sa[:, 0] / h1, ta)[:, None]
    across = np.where(curved, (ca[:, 0] - 1.0) / h1, 0.0)[:, None]
    eu_t, es_t = ca * eu + sa * es, ca * es - sa * eu
    pos = r0 + along * es + across * eu + (t - ta)[:, None] * es_t   # straight extension
    x, y, xp, yp = (q[k][:, None] for q in (src.x, src.y, src.xp, src.yp))
    pos = pos + (c * x - s * y) * eu_t + (s * x + c * y) * ev
    dirn = es_t + (c * xp - s * yp) * eu_t + (s * xp + c * yp) * ev
    dirn /= np.linalg.norm(dirn, axis=1)[:, None]
    ex_t, ey_t = c * eu_t + s * ev, -s * eu_t + c * ev   # local x, y along the arc
    curv = src.gx[k][:, None] * ex_t + src.gy[k][:, None] * ey_t + src.gs[k][:, None] * es_t
    curv = curv - np.einsum("ij,ij->i", curv, dirn)[:, None] * dirn
    norm = np.linalg.norm(curv, axis=1)
    curv *= np.where(norm > 0, src.g[k] / np.where(norm > 0, norm, 1.0), 1.0)[:, None]
    axes = np.stack([ex_t, ey_t, es_t], axis=1)
    if frames:
        return pos, dirn, curv, axes
    return pos, dirn, curv
