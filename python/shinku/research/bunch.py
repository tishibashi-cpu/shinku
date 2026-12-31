"""What the current does to a bunch: growth by intrabeam scattering, and a bunch longer than and
different from a Gaussian by a wake (docs/research.md)."""

from typing import NamedTuple

import numpy as np

from .._check import array as _array
from ..constants import C_LIGHT, E_CHARGE, MC2, R_E
from ..sad.export import with_errors
from ..sad.runner import SadError, run_sad, select_line

_U, _W = np.polynomial.legendre.leggauss(80)


class Bunch(NamedTuple):
    """Result of ``equilibrium_beam``."""

    e1: float                 # emittances of modes 1 and 2 [m]
    e2: float
    sigma_z: float            # [m]
    sigma_delta: float
    growth: np.ndarray        # d(emittance)/dt / emittance of the three modes at the end [1/s]


def _moments(optics, e1, e2, sigma_z, sigma_delta):
    """(n, 6, 6) moments of the beam, and the matrix from modes to coordinates scaled to them."""
    v = optics.inverse.copy()
    rows = np.sqrt((v[:, 4:6, 4:6] ** 2).sum(2)).mean(0)
    f = sigma_z / sigma_delta * rows[1] / rows[0]           # another bunch length at this spread
    v[:, 4] *= f
    e3 = (sigma_delta / rows[1]) ** 2
    m = np.einsum("nij,j,nkj->nik", v, np.repeat([e1, e2, e3], 2), v)
    return m, e3


def ibs_growth(optics, particles, e1, e2, sigma_z, sigma_delta, log=None, longest=None):
    """Growth of the three emittances by intrabeam scattering, d(e)/dt / e [1/s]; twice the growth
    of the sizes, which is what Bjorken and Mtingwa give.

    The integral of Bjorken and Mtingwa for a Gaussian bunch, with the moments of the beam from the
    normal modes, so that dispersion and coupling are included. log: Coulomb logarithm, one or one
    per place; default ln(2 b_max / b_min) with b_max the smallest of the rms width, the height and
    the distance between particles in the frame of the bunch, and b_min the distance of closest
    approach at the rms momentum. longest [s]: collisions so close that a particle has less than one
    of them in this time are left out of the default, for they make a halo and not the core."""
    for x in (e1, e2, sigma_z, sigma_delta):
        _array(x, positive=True)
    n = float(_array(particles))
    g = optics.gamma
    m, e3 = _moments(optics, e1, e2, sigma_z, sigma_delta)
    a, b = [0, 2, 4], [1, 3, 5]
    space, mixed = m[:, a][:, :, a], m[:, b][:, :, a]
    # momenta of the particles at one place, in the frame of the bunch: px, py, delta / gamma
    p = m[:, b][:, :, b] - mixed @ np.linalg.solve(space, mixed.transpose(0, 2, 1))
    unit = np.array([1, 1, 1 / g])
    q, axes = np.linalg.eigh(p * unit[:, None] * unit)
    volume = np.sqrt(np.linalg.det(space) * np.prod(q, axis=1)) * g       # e1 e2 sigma_z sigma_delta
    if log is None:
        def volume_of(m):
            return (4 * np.pi) ** 1.5 * np.sqrt(np.linalg.det(m))

        size = np.sqrt(m[:, [0, 2], [0, 2]]).min(1)
        close = R_E / (g**2 * q.sum(1))
        if longest is not None and n > 0:                   # n v t pi b^2 = 1, mean density
            density = n / volume_of(space)
            close = np.maximum(close, 1 / np.sqrt(
                np.pi * density * C_LIGHT * np.sqrt(q.sum(1)) / g * longest))
        spacing = (g * volume_of(space) / n) ** (1 / 3) if n > 0 else np.inf
        log = np.log(2 * np.minimum(size, spacing) / close)
        if np.any(log < 1):
            raise ValueError("Coulomb logarithm below 1: give log")
    const = 4 * np.pi * R_E**2 * C_LIGHT * n * _array(log, optics.s.shape, True) / (
        64 * np.pi**2 * g**4 * volume)
    inv = 1 / q
    # over log(lambda), from far below the smallest to far above the largest eigenvalue
    lo, hi = np.log(inv.min(1)) - 14, np.log(inv.max(1)) + 14
    # three parts, because the integrand has a corner at each eigenvalue
    x = 0.5 * (hi + lo)[:, None] + 0.5 * (hi - lo)[:, None] * _U
    lam = np.exp(x)
    r = 1 / (inv[:, :, None] + lam[:, None, :])
    w = lam**1.5 * np.sqrt(np.prod(r, axis=1)) * _W * 0.5 * (hi - lo)[:, None]
    k = np.einsum("nl,nil->ni", w, r.sum(1)[:, None] - 3 * r) * const[:, None]
    # diffusion of (px, py, delta) and what it adds to the invariants of the modes
    d = 4 * np.einsum("nij,nj,nkj->nik", axes, k, axes) / unit[:, None] / unit
    normal = optics.normal[:, :, b]
    u = np.einsum("nij,njk,nik->ni", normal, d, normal)
    return 0.5 * optics.weights() @ (u[:, ::2] + u[:, 1::2]) / optics.circumference / [e1, e2, e3]


def damping_times(lattice, use=None, radiation=True, sad=None, errors="", timeout=1800):
    """Damping times of the amplitudes of the three modes [s], from SAD. Arguments as for
    ``shinku.kagero.optics.ring_optics``."""
    out = "damping.dat"
    text = select_line(lattice, use) + with_errors(errors) + (
        f"CELL; RAD; {'RADCOD' if radiation else 'NORADCOD'}; CALC6D; CALC;\n"
        f'f=OpenWrite["{out}"];Scan[WriteString[f,ToString[#,CForm],"\\n"]&,'
        'Join[DampingRate/.Emittance[],{LINE["S","$$$"]}]];Close[f];end;\nSTOP;\n')
    res = run_sad(text, sad=sad, timeout=timeout, files=[out])
    try:
        v = [float(x.replace("*^", "e")) for x in res.files[out].split()]
        rate, turn = -np.array(v[:3]), v[-1] / C_LIGHT
    except (KeyError, ValueError, IndexError):
        raise SadError("SAD gave no damping rates\n" + res.log[-3000:]) from None
    if len(v) != 4 or np.any(rate <= 0):
        raise SadError(f"not every mode is damped: {v[:3]} per turn")
    return turn / rate


def equilibrium_beam(optics, particles, damping, e1=None, e2=None, sigma_z=None, sigma_delta=None,
                     *, coupled=0.0, log=None, rtol=1e-6, steps=500) -> Bunch:
    """Size of the bunch at which radiation damping and intrabeam scattering balance.

    e1 ... sigma_delta: without current; default: those of the lattice, for sigma_z that of the RF
    of the lattice. damping: times of the three amplitudes [s] (``damping_times``). coupled: the
    part of e2 that comes from coupling and grows with e1; the rest, e.g. from vertical dispersion,
    has its own balance. The bunch length stays proportional to the energy spread. log: as in
    ``ibs_growth``; the default here leaves out collisions that are rarer than one in the longest
    damping time, as SAD does."""
    given = dict(e1=e1, e2=e2, sigma_delta=sigma_delta)
    ring = dict(e1="e1", e2="e2", sigma_delta="energy_spread")
    given = {k: optics.ring.get(ring[k]) if v is None else v for k, v in given.items()}
    if None in given.values():
        raise ValueError("SAD gave no emittances; give e1, e2 and sigma_delta")
    if sigma_z is None:
        rows = np.sqrt((optics.inverse[:, 4:6, 4:6] ** 2).sum(2)).mean(0)
        sigma_z = given["sigma_delta"] * rows[0] / rows[1]
    tau = _array(damping, (3,), True)
    if not 0 <= coupled <= 1:
        raise ValueError("coupled must be from 0 to 1")
    # squares: emittance goes with the square of the spread
    start = _array([given["e1"], given["e2"], given["sigma_delta"] ** 2], positive=True)
    ratio = float(_array(sigma_z, positive=True)) / given["sigma_delta"]
    v = start.copy()
    for _ in range(steps):
        sd = np.sqrt(v[2])
        g = ibs_growth(optics, particles, v[0], v[1], ratio * sd, sd, log, tau.max())
        f = 0.5 * g * tau                                   # part of the damping that IBS undoes
        new = start + v * f
        new[1] = (1 - coupled) * new[1] + coupled * start[1] * new[0] / start[0]
        if np.max(np.abs(new / v - 1)) < rtol:
            return Bunch(float(v[0]), float(v[1]), float(ratio * sd), float(sd), g)
        v = v * (new / v) ** 0.5
        if not np.isfinite(v).all():
            break
    raise RuntimeError("no balance of damping and intrabeam scattering found")


class Profile(NamedTuple):
    """Result of ``bunch_shape``. z [m] is positive at the head."""

    z: np.ndarray
    density: np.ndarray       # [1/m], integral 1
    mean: float               # [m]
    rms: float                # [m]
    collisions: float         # factor on Touschek rates that were calculated with a Gaussian of sigma_z


def wake_strength(optics, particles, sigma_delta) -> float:
    """``strength`` for ``bunch_shape`` [C/V/m]: charge / (C eta sigma_delta² E), for electrons or
    positrons far above transition, with eta = momentum compaction."""
    eta = optics.ring["momentum_compaction"]
    return float(_array(particles)) * E_CHARGE / (
        optics.circumference * eta * float(_array(sigma_delta, positive=True)) ** 2
        * optics.gamma * MC2)


def bunch_shape(z, sigma_z, wake, strength, tol=1e-10) -> Profile:
    """Density along the bunch with a wake: the equation of Haissinski, in a bucket that is linear.

    z: even steps, wide enough for the bunch. sigma_z: length without the wake. wake: longitudinal
    wake of one turn [V/C] behind a point charge at the distances 0, dz, 2 dz, ..., positive where a
    particle loses energy; a particle sees half of the value at 0 from its own place. strength:
    ``wake_strength``.

    A solution exists also above the threshold of the microwave instability, where the real bunch is
    longer and has a larger energy spread: nothing here tells where this starts."""
    z = np.asarray(z, float)
    k = np.asarray(wake, float)
    sigma = float(_array(sigma_z, positive=True))
    dz = z[1] - z[0] if z.ndim == 1 and len(z) > 9 else 0.0
    if not dz > 0 or not np.allclose(np.diff(z), dz, rtol=1e-6, atol=0):
        raise ValueError("z must rise in even steps")
    if k.shape != z.shape or not np.isfinite(k).all() or not np.isfinite(strength):
        raise ValueError("wake: one finite value per step of z")
    n = len(z)
    half = np.r_[0.5 * k[0], k[1:]]
    behind = np.arange(n) - np.arange(n)[:, None]            # how far the source is ahead
    loss = np.where(behind >= 0, half[np.abs(behind)], 0.0) * dz
    # integral over z by trapezoids
    slope = np.zeros((n, n))
    slope[1:] = np.cumsum(0.5 * dz * (loss[1:] + loss[:-1]), axis=0)
    base = -0.5 * (z / sigma) ** 2

    def density(u):
        y = np.exp(u - u.max())
        return y / (y.sum() * dz)

    u, done, step = base.copy(), 0.0, 1.0
    while done < 1:
        part = min(1.0, done + step)
        a, v = strength * part * slope, u.copy()
        for _ in range(20):
            y = density(v)
            f = v - base - a @ y
            if not np.isfinite(f).all():
                break
            change = np.linalg.solve(np.eye(n) - a * y + np.outer(a @ y, y) * dz, f)
            v = v - change
            if np.abs(change[y > 1e-9 * y.max()]).max() < tol:
                u, done, step = v, part, 2 * step
                break
        if done != part:
            step /= 2
            if step < 1e-3:
                raise RuntimeError("no stationary bunch found")
    y = density(u)
    if max(y[0], y[-1]) > 1e-4 * y.max():
        raise ValueError("the bunch reaches the end of z: take a wider range")
    mean = float((z * y).sum() * dz)
    rms = float(np.sqrt(((z - mean) ** 2 * y).sum() * dz))
    return Profile(z, y, mean, rms, float(2 * np.sqrt(np.pi) * sigma * (y**2).sum() * dz))
