"""Conductances in molecular flow, and the effective speed of a pump behind them.

Formulas for openings and round tubes, and ``conductance`` for any ``Chamber`` between
two of its surfaces: molecules enter one with the cosine distribution and are followed
until they leave through either (test-particle Monte Carlo). C = A (v / 4) W, with the
area A of the inlet and the part W that gets through.

Conductances here are those between two large volumes, the effect of the inlet
included. Speeds refer to the gas that arrives at the opening. For a pump at the end of
a pipe, over the whole outlet of area A:

    1 / S_eff = 1 / S + 1 / C - 1 / (A v / 4),

as the outlet is already in S. With a large volume before the pump the last part
falls away: ``effective_speed``. Both are estimates; ``speed_at`` follows the molecules
through the real shape and needs neither.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from .. import _device
from .chamber import Chamber, Shape
from .gas import mean_speed
from .port import Port, PortSpeed


def aperture(area, gas="N2", temperature=293.15) -> float:
    """Conductance of an opening in a thin wall [m^3/s]; area [m^2]."""
    return float(area) * mean_speed(gas, temperature) / 4


def tube_transmission(length, diameter) -> float:
    """Part of the molecules entering a round tube that gets through: A. S. Berman's
    formula, J. Appl. Phys. 36, 3356 (1965)."""
    x = 2 * float(length) / float(diameter)         # length / radius
    if x < 1e-2:
        return 1 - x / 2 + x * x / 4                # the formula loses its digits here
    if x > 2e3:
        return float(8 / (3 * x) - (2 * np.log(x) + 91 / 18) / x**2 + 32 * np.log(x) / (3 * x**3))
    r = np.sqrt(x * x + 4)
    top = ((8 - x * x) * r + x**3 - 16) ** 2
    bottom = 72 * x * r - 288 * np.log(x + r) + 288 * np.log(2)
    return float(1 + x * x / 4 - x / 4 * r - top / bottom)


def tube(length, diameter, gas="N2", temperature=293.15) -> float:
    """Conductance of a round tube of any length [m^3/s]."""
    return aperture(np.pi * diameter**2 / 4, gas, temperature) * tube_transmission(length, diameter)


def series(*conductances) -> float:
    """One behind the other, separated by large volumes."""
    return 1 / sum(1 / c for c in conductances)


def effective_speed(speed, *conductances) -> float:
    """Speed left of a pump behind conductances in series, with large volumes between
    them [m^3/s]."""
    return series(speed, *conductances)


@dataclass
class Conductance:
    """Result of ``conductance``."""

    value: dict             # [m^3/s] by gas
    error: dict             # standard error
    transmission: float     # part of the molecules that gets through
    area: float             # of the inlet [m^2]
    lost: float             # part that left through gaps


def conductance(chamber, inlet, outlet, gases=("H2", "N2", "CO", "CO2"), n=200_000,
                temperature=293.15, seed=1) -> Conductance:
    """Between two surfaces of a ``Chamber`` (or a ``Scene`` whose normals point to the
    gas), by their tags. What another part hides of them does not count."""
    r = speed_at(chamber, inlet, pumps={outlet: 1.0}, gases=gases, n=n, temperature=temperature,
                 seed=seed)
    return Conductance(r.speed, r.error, next(iter(r.pumped.values())), r.openings, r.lost)


@dataclass
class Beam:
    """Result of ``beam``: the molecules that left through the outlet. The numbers do not depend
    on the gas or its temperature."""

    position: np.ndarray    # (n, 3) on the outlet [m]
    direction: np.ndarray   # (n, 3), unit vectors
    cosine: np.ndarray      # of the angle to the normal of the outlet
    entered: int            # molecules that entered; each counts 1 / entered

    @property
    def transmission(self):
        """Part of the molecules that gets through."""
        return len(self.cosine) / self.entered

    def share(self, angle):
        """Part of the molecules leaving that goes within an angle [deg] of the normal, and its
        standard error. Behind a thin opening it is sin(angle)^2."""
        p = float(np.mean(self.cosine >= np.cos(np.radians(angle)))) if len(self.cosine) else np.nan
        return p, float(np.sqrt(p * (1 - p) / max(len(self.cosine), 1)))

    def intensity(self, edges=None):
        """(angle [deg], intensity, standard error) between the ``edges`` [deg]. The intensity is
        the number of molecules per solid angle, relative to that on the axis of a thin opening
        of the size of the inlet: behind such an opening it is cos(angle). The angle is that at
        which cos(angle)^2 is halfway between the edges."""
        e = np.linspace(0, 90, 19) if edges is None else np.asarray(edges, dtype=float)
        c2 = np.cos(np.radians(e)) ** 2
        middle = np.sqrt((c2[1:] + c2[:-1]) / 2)
        k = np.histogram(np.degrees(np.arccos(np.clip(self.cosine, -1, 1))), e)[0]
        # behind a thin opening the part between the edges is the difference of cos^2
        f = middle / (c2[:-1] - c2[1:]) / self.entered
        return np.degrees(np.arccos(middle)), k * f, np.sqrt(k * (1 - k / self.entered)) * f


def beam(chamber, inlet, outlet, n=200_000, seed=1) -> Beam:
    """Directions in which molecules leave a tube, or any ``Chamber``: they enter the surface
    ``inlet`` with the cosine distribution and are followed until they reach ``outlet`` or come back
    (surfaces as in ``conductance``). A long tube sends its gas forward."""
    scene = chamber.scene() if isinstance(chamber, Chamber) else chamber
    x, d, c, _ = Port(scene, {outlet: 1.0}, opening=inlet)._follow("N2", n, 293.15, seed, outlet)[1]
    return Beam(x, d, c, int(n))


def tube_intensity(angle, length, diameter):
    """The intensity of ``Beam.intensity`` behind a round tube, for angles [deg] to its axis:
    P. Clausing's formula, Z. Phys. 66, 471 (1930). The gas arriving at the wall is taken to fall
    linearly along the tube. On the axis it is 1 for every length."""
    t = np.radians(np.asarray(angle, dtype=float))
    b = float(diameter) / float(length)
    r = np.sqrt(1 + b * b)
    a = 0.5 - (1 - 2 * b**3 + (2 * b * b - 1) * r) / (3 * b * b * (r - b * b * np.arcsinh(1 / b)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = np.tan(t) / b
        p = np.clip(q, 1e-12, 1)
        near = (1 - a) * (np.arccos(p) - p * np.sqrt(1 - p * p)) \
            + 2 / (3 * p) * (1 - 2 * a) * (1 - (1 - p * p) ** 1.5)
        far = 2 / (3 * np.maximum(q, 1)) * (1 - 2 * a)
    return np.cos(t) * (a + 2 / np.pi * np.where(q < 1, near, far))


def speed_at(chamber, inlet, pumps=None, speeds=None, gases=("H2", "N2", "CO", "CO2"),
             n=200_000, temperature=293.15, seed=1) -> PortSpeed:
    """Effective speed at a surface ``inlet`` of the pumps behind it, from the
    geometry. pumps: {tag: sticking}, speeds: {tag: {gas: nominal speed [m^3/s]}}."""
    scene = chamber.scene() if isinstance(chamber, Chamber) else chamber
    return Port(scene, pumps, speeds, opening=inlet).speed(gases, n, temperature, seed)


def duct(shape, gas="N2", temperature=293.15, n=4096, *, backend=None, stats=None) -> float:
    """Conductance times length of a long duct [m^4/s]: divide it by the length in m.
    shape: a ``Shape``, a diameter, or an outline (n, 2) of any form.

    In a long duct of constant section the density on the wall falls linearly, whatever
    the section (what arrives from both sides averages to it). The flow through a
    section is then (v / 8) times the integral, over its points and over the directions
    in its plane, of the distance to the wall. n: points, about 0.2%.

    backend="metal" opts into experimental GPU edge selection on Apple Silicon.
    auto and adaptive restrict Metal to eligible convex polygons. Pass a
    mutable stats dictionary for selection diagnostics. None uses SHINKU_DEVICE.
    "verify" also checks every distance against the CPU and raises on a
    discrepancy. Scalar diameters always use the analytic expression.
    """
    backend = _device.resolve(backend)
    if backend == "cuda":
        raise ValueError("Kiryu duct does not support CUDA")
    if stats is not None:
        stats.update(selected="cpu", reason="analytic or CPU")
    if isinstance(shape, Shape):
        a = np.unique(np.round(np.concatenate([np.linspace(0, 2 * np.pi, 180, endpoint=False),
                                               shape.corners() % (2 * np.pi)]), 9))
        p = shape.radius(a)[:, None] * np.column_stack([np.cos(a), np.sin(a)])
    elif np.ndim(shape) == 0:
        return float(np.pi * float(shape) ** 3 / 12 * mean_speed(gas, temperature))
    else:
        p = np.asarray(shape, dtype=float)
    d = np.roll(p, -1, axis=0) - p
    area = 0.5 * abs(np.sum(p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]))
    lo, size = p.min(axis=0), np.ptp(p, axis=0)
    u = qmc.Sobol(3, seed=1).random(int(2 ** np.ceil(np.log2(n * size.prod() / area))))
    x = lo + u[:, :2] * size
    up = (p[:, 1] > x[:, 1:]) != (np.roll(p[:, 1], -1) > x[:, 1:])      # inside: odd crossings
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = p[:, 0] + (x[:, 1:] - p[:, 1]) / d[:, 1] * d[:, 0]
    inside = np.sum(up & (x[:, :1] < cross), axis=1) % 2 == 1
    x, turn = x[inside], u[inside, 2]
    m = 64

    def integrate(mode):
        value = 0.
        for distances in _distances(p, d, x, turn, m, mode):
            if mode == "metal" and not np.isfinite(distances).all():
                raise ArithmeticError("nonfinite Metal distance")
            value += distances.mean()
        return value

    automatic = backend in ("auto", "adaptive")
    if backend == "adaptive":
        _device.budget()
    if automatic:
        try:
            backend, reason = _select(p, d, x, turn, backend)
        except _device.FAILURES as error:
            backend, reason = "cpu", str(error)
    else:
        reason = "explicit"
    if automatic and backend == "metal":
        try:
            total = integrate("metal")
        except _device.FAILURES as error:
            backend, reason = "cpu", str(error)
            total = integrate("cpu")
    else:
        total = integrate(backend)
    if stats is not None:
        stats.update(selected=backend, reason=reason, edges=len(p), rays=m*len(x))
    return float(mean_speed(gas, temperature) / 8 * area * total * 2 * np.pi / m)


def _convex(p, d):
    # A simple, strictly convex outline has one positive exit for an
    # interior ray. Reject stars, collinear points and thin features.
    from scipy.spatial import ConvexHull, QhullError

    scale = np.ptp(p, axis=0).max()
    if not scale or np.min(np.linalg.norm(d, axis=1)) < 1e-5 * scale:
        return False
    try:
        hull = ConvexHull(p)
    except QhullError:
        return False
    step = np.diff(np.r_[hull.vertices, hull.vertices[0]]) % len(p)
    return (len(step) == len(p) and hull.volume > 1e-4 * scale**2
            and (np.all(step == 1) or np.all(step == len(p)-1)))


def _select(p, d, x, turn, mode):
    if not (128 <= len(x) <= 4_000_000 and 16 <= len(p) <= 8192):
        return "cpu", "size"
    if len(x)*64*len(p) < 2_000_000 or not _convex(p, d):
        return "cpu", "small or nonconvex"
    from .. import _metal  # noqa: F401
    if mode == "auto":
        return "metal", "convex workload"
    _, _, limit = _device.budget()
    count = min(len(x), 4096)
    directions = min(64, max(2, limit // count))

    def probe(backend):
        return tuple(_distances(p, d, x[:count], turn[:count], directions, backend))

    key = ("duct", hashlib.sha256(p.tobytes()).hexdigest(), len(x))
    cpu, gpu = _device.calibrate(key, lambda: probe("cpu"), lambda: probe("metal"))
    return ("metal" if _device.profitable(cpu, gpu) else "cpu"), "calibrated"


def _distances(p, d, x, turn, m, backend):
    from .. import _kosen

    if backend == "cpu":
        for k in range(m):
            phi = 2 * np.pi * (k + turn) / m
            yield _kosen._duct_paths(p, d, x, np.cos(phi), np.sin(phi))
        return
    try:
        from .. import _metal
    except ImportError as exc:
        raise RuntimeError("Build Shinku on macOS with SHINKU_BUILD_METAL=1") from exc
    if len(x) == 0 or len(x) > 4_000_000:
        raise ValueError("Metal requires 1 to 4,000,000 interior samples")
    step = max(1, 1_000_000 // len(x))
    for start in range(0, m, step):
        rows = range(start, min(m, start + step))
        phi = 2 * np.pi * (np.asarray(rows)[:, None] + turn) / m
        c, s = np.cos(phi), np.sin(phi)
        paths, _, _, _ = _metal.paths(p, d, x, c, s)
        for i, distances in enumerate(paths):
            if backend == "verify":
                ref = _kosen._duct_paths(p, d, x, c[i], s[i])
                if not np.array_equal(ref, distances) or not np.isfinite(distances).all():
                    raise ArithmeticError(f"Metal mismatch at direction {start + i}")
            yield distances
