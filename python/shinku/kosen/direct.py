"""Direct synchrotron light on the wall.

The default (``method="auto"``) is a deterministic quadrature; single random
photons (``method="montecarlo"``) are described at the end.

Each source slice (``shinku.kosen.sources``) emits in the plane of its
orbit (direction t, curvature vector g) with the opening-angle distribution
of ``shinku.kosen.spectrum`` out of that plane. The integral over the slice
and over the opening angle is done with fixed nodes instead of random
photons:

* along the slice: n_sub emission points at the midpoints of n_sub equal
  parts, each with the local orbit direction t + sigma g; n_sub is chosen
  from a first trace so that the hits of neighbouring points are closer
  than ``h_res`` on the wall;
* out of the plane: the strata of ``spectrum.strata``; each node carries
  the exact power and photon-number weight of its stratum.

The result has no statistical noise; its error is the discretization,
controlled by ``h_res`` and the number of strata.

Beam size and divergence (``beam``, from ``shinku.kosen.beam``), two ways:

* Deterministic (most slices). A ray that reaches the wall at distance L
  from its emission point is moved, by a particle with offsets
  z = (x, x', y, y'), by D = V z = (x + L x', y + L y') across its
  direction; nothing else of z matters at that point. D is Gaussian with
  covariance V S V^T (S the beam matrix at the source), so the ray is
  replaced by beam_rays rays at fixed points of D (or, with beam_nodes, by
  beam_nodes^2 rays at its Gauss-Hermite nodes), each
  emitted with the offsets E[z | D] = S V^T (V S V^T)^-1 D, i.e. the most
  likely particle that is displaced by D. The points come from one lattice
  over the emission points, the opening angles and the rays, so that
  neighbouring rays fill the beam together. These rays are traced, so a
  shift across an edge (a step, a mask) moves the light onto the other
  surface. The power of each ray is the mean over the particles displaced by
  D, E[g^2 | D], with the curvature g linear in z (unscented transform of the
  field at the particle positions): in a quadrupole the particles far from
  the axis emit more and also arrive far from the centre.
* Particles (slices where the beam size changes the power by more than
  beam_ratio, e.g. quadrupoles with the orbit near their axis): each
  emission point is a particle of the beam, offset from the closed orbit by
  z drawn from the Gaussian beam with a scrambled Halton sequence
  (quasi-random, reproducible), with the field at the particle's position,
  so its curvature, power, photon number and critical energy are its own.
  At least ``n_beam`` particles are used per slice; the error falls about
  as 1 / (number of emission points).

``method="montecarlo"``: every ray is one macro-photon with a random emission
point, particle of the beam (all slices), angle and energy; none of the
approximations above (strata, nodes, beam averages) enter. Half of the photons
are drawn in proportion to the power and half to the photon number; each
weight is the emitted rate over the combined density of both halves, so that
both results are unbiased and no weight is large. The sources, the wall
and the ray tracing are the same as in "auto", so that a comparison of the
two tests the integration only.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..constants import E_CHARGE
from ..sad.export import ElementTable
from . import spectrum
from .scene import Scene
from .sources import (
    Sources,
    _ElementFactory,
    beamlet_curvature,
    critical_energy,
    flux_per_length,
    global_sources,
    power_per_length,
)


@dataclass
class Hits:
    """Ray hits on the wall. Powers in W and photon rates in 1/s at the beam
    current given to ``direct_light``."""

    triangle: np.ndarray   # hit primitive: triangle of a mesh part, or plate face/hole wall
    point: np.ndarray      # (n, 3) hit position, global frame [m]
    direction: np.ndarray  # (n, 3) unit direction of the ray
    power: np.ndarray      # [W]
    photons: np.ndarray    # [1/s]
    source: np.ndarray     # index of the source slice
    x: np.ndarray          # gamma * psi of the ray (out-of-plane angle)
    critical_energy: np.ndarray  # [eV]
    cos_incidence: np.ndarray    # |cos| of the angle to the surface normal
    object: np.ndarray = None    # object of the scene (0 for a plain Wall)
    tag: np.ndarray = None       # surface tag of the scene
    u: np.ndarray = None         # mesh: barycentric coordinates; plate: plate coordinates
    v: np.ndarray = None
    lost_power: float = 0.0      # power of rays that hit nothing [W]
    lost_photons: float = 0.0
    energy: np.ndarray = None    # photon energy [eV] (Monte Carlo only)
    n_photons: int = 0           # macro-photons emitted (0: deterministic)
    current: float = 1.0         # beam current of these powers and rates [A]

    def above(self, e_min: float):
        """Power [W] and photon rate [1/s] of every hit in photons above the
        energy e_min [eV], from the exact spectrum of each ray."""
        if self.energy is not None:
            m = self.energy >= e_min
            return self.power * m, self.photons * m
        if e_min <= 0:
            return self.power, self.photons
        out = np.empty((2, len(self)))
        for a in range(0, len(self), 1_000_000):      # there can be tens of millions of rays
            i = slice(a, a + 1_000_000)
            x, scale = self.x[i], self._scale(i)
            with np.errstate(divide="ignore"):
                xi = np.where(scale > 0, e_min / scale, np.inf)
            for v, kind, w in zip(out, ("power", "number"), (self.power, self.photons)):
                f = spectrum.pi_fraction(x, kind)
                v[i] = w[i] * ((1 - f) * spectrum.fraction_above(xi, kind, "sigma")
                               + f * spectrum.fraction_above(xi, kind, "pi"))
        return out[0], out[1]

    @property
    def scale(self) -> np.ndarray:
        """Photon energy at xi = 1 (``spectrum``) of every ray [eV]. From its
        own power and photon number: the ray stands for a stratum of X, so
        that its mean energy is not exactly that at X."""
        return self._scale(slice(None))

    def _scale(self, i):
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.where(self.photons[i] > 0,
                         self.power[i] / (self.photons[i] * E_CHARGE), 0.0)
        return e / spectrum.mean_xi(self.x[i])

    def total(self, mask):
        """Power [W] on a part of the wall (mask over the hits) and its
        statistical error (0 for the deterministic method; an upper limit
        for a quasi-random sequence)."""
        w = self.power * mask
        s = float(w.sum())
        if self.n_photons == 0:
            return s, 0.0
        return s, float(np.sqrt(max(np.sum(w**2) - s**2 / self.n_photons, 0.0)))

    def __len__(self) -> int:
        return len(self.triangle)

    def per_triangle(self, n_triangles: int, object: int = 0):
        """Power [W] and photon rate [1/s] per triangle of one mesh object."""
        sel = self.object == object
        p = np.bincount(self.triangle[sel], weights=self.power[sel], minlength=n_triangles)
        n = np.bincount(self.triangle[sel], weights=self.photons[sel], minlength=n_triangles)
        return p, n

    def per_tag(self, scene: Scene) -> dict:
        """Power [W] and photon rate [1/s] per surface tag name."""
        return {name: (float(self.power[self.tag == i].sum()),
                       float(self.photons[self.tag == i].sum()))
                for name, i in scene.tags.items()}


def _halton(index: np.ndarray, base: int) -> np.ndarray:
    """Radical inverse of the integers in ``index`` in ``base``."""
    idx = index.astype(np.int64).copy()
    out = np.zeros(len(idx))
    f = 1.0 / base
    while np.any(idx > 0):
        out += f * (idx % base)
        idx //= base
        f /= base
    return out


def gaussian_points(start: int, n: int, seed: int = 1) -> np.ndarray:
    """Points n of a 4-d standard Gaussian quasi-random sequence, from index
    ``start``: Halton (bases 2, 3, 5, 7) with a random shift fixed by
    ``seed``, mapped by Box-Muller."""
    idx = np.arange(start + 1, start + n + 1)
    shift = np.random.default_rng(seed).random(4)
    u = np.stack([(_halton(idx, b) + sh) % 1.0 for b, sh in zip((2, 3, 5, 7), shift)], axis=1)
    return _box_muller(u)


def _box_muller(u):
    """Four standard normal numbers from each row of uniform numbers."""
    u = u.copy()
    u[:, 0::2] = np.clip(u[:, 0::2], 1e-300, None)
    r1, r2 = np.sqrt(-2 * np.log(u[:, 0])), np.sqrt(-2 * np.log(u[:, 2]))
    return np.stack([r1 * np.cos(2 * np.pi * u[:, 1]), r1 * np.sin(2 * np.pi * u[:, 1]),
                     r2 * np.cos(2 * np.pi * u[:, 3]), r2 * np.sin(2 * np.pi * u[:, 3])], axis=1)


_FIELDS = ("triangle", "point", "direction", "power", "photons", "source", "x", "ec", "object",
           "tag", "cos", "u", "v")
HIT_BYTES = 120             # memory for each of them


def _collect(out, h, orgs, dirs, wpow, wnum, srcid, xs, ecs, use) -> float:
    """Append the hits of the rays in `use`; returns their lost power."""
    hit = use & (h.object >= 0)
    lost = float(wpow[use & ~hit].sum())
    if hit.all():
        hit = slice(None)      # no copies
    out["triangle"].append(h.prim[hit].astype(np.int32))
    out["point"].append(orgs[hit] + h.t[hit, None] * dirs[hit])
    out["direction"].append(dirs[hit])
    out["power"].append(wpow[hit])
    out["photons"].append(wnum[hit])
    out["source"].append(srcid[hit].astype(np.int32))
    out["x"].append(xs[hit])
    out["ec"].append(ecs[hit])
    out["object"].append(h.object[hit])
    out["tag"].append(h.tag[hit])
    out["cos"].append(np.abs(np.einsum("ij,ij->i", out["direction"][-1], h.normal[hit])))
    out["u"].append(h.u[hit])
    out["v"].append(h.v[hit])
    return lost


def _beam_nodes(line, angle, m):
    """Standard normal pairs (n, m, 2) for the displacements of the rays with
    the angle node ``angle`` of the emission points ``line``: a rank-1 lattice
    (Kronecker sequence) in (line, angle, node), mapped by Box-Muller, so that
    neighbouring rays carry different displacements which together fill the
    beam evenly."""
    a = np.sqrt([[2.0, 3.0], [5.0, 7.0], [11.0, 13.0]]) % 1.0
    u = ((line[:, None, None] + 0.5) * a[0] % 1.0 + (angle[:, None, None] + 0.5) * a[1]
         + (np.arange(m)[None, :, None] + 0.5) * a[2]) % 1.0
    r = np.sqrt(-2 * np.log(np.clip(u[..., 0], 1e-15, None)))
    phi = 2 * np.pi * u[..., 1]
    return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=-1)


def _beam_rays(orgs, dirs, L, sig4, axes, sgn, zz, curv=None):
    """Rays of the beam quadrature: for each ray (distance L to the wall,
    beam matrix sig4 of its source, source axes), the rays of the particles
    E[z | D] at the nodes zz ((m, 2), or (n, m, 2) for different nodes in
    each ray; standard normal) of the displacement D = (x + L x', y + L y')
    at the wall.

    curv = (chol, g0, dg) of the sources (see _beam_average): also returns
    E[|g|^2 | D] / E|g|^2, the light of the particles that arrive at D relative
    to the average particle (1 on average; quadrupoles: particles far from the
    axis emit more, and they are the ones that arrive far from the centre)."""
    n = len(orgs)
    V = np.zeros((n, 2, 4))
    V[:, 0, 0] = V[:, 1, 2] = 1.0
    V[:, 0, 1] = V[:, 1, 3] = sgn * L
    SVt = sig4 @ V.transpose(0, 2, 1)                     # (n, 4, 2)
    M = V @ SVt                                           # covariance of D
    w, u = np.linalg.eigh(M)
    w = np.clip(w, 0.0, None)
    C = u * np.sqrt(w)[:, None, :]                        # C C^T = M
    inv = np.einsum("nij,nj,nkj->nik", u, np.where(w > 0, 1 / np.where(w > 0, w, 1), 0.0), u)
    D = np.broadcast_to(zz, (n,) + zz.shape[-2:]) @ C.transpose(0, 2, 1)   # (n, m, 2)
    z = D @ (SVt @ inv).transpose(0, 2, 1)                # (n, m, 4)
    ex, ey = axes[:, 0], axes[:, 1]
    o2 = orgs[:, None, :] + z[..., 0:1] * ex[:, None] + z[..., 2:3] * ey[:, None]
    d2 = dirs[:, None, :] + sgn * (z[..., 1:2] * ex[:, None] + z[..., 3:4] * ey[:, None])
    d2 /= np.linalg.norm(d2, axis=2)[..., None]
    if curv is None:
        return o2.reshape(-1, 3), d2.reshape(-1, 3)
    chol, g0, dg = curv
    # offsets z = chol u, curvature g0 + dg u; u given D is normal with the mean
    # D @ inv V chol and the covariance 1 - A^T inv A, A = V chol
    A = V @ chol                                          # (n, 2, 4)
    B = dg @ A.transpose(0, 2, 1)                         # (n, 3, 2)
    g = g0[:, None, :] + D @ (inv @ B.transpose(0, 2, 1))           # (n, m, 3)
    var = np.sum(dg**2, axis=(1, 2))
    rest = np.clip(var - np.einsum("nij,njk,nik->n", B, inv, B), 0.0, None)
    ratio = (np.sum(g**2, axis=2) + rest[:, None]) / (np.sum(g0**2, axis=1) + var)[:, None]
    return o2.reshape(-1, 3), d2.reshape(-1, 3), ratio.reshape(-1)


def _beam_average(src, table, idx, chol, factory):
    """Averages over the beam of |g|, g^2 and |g - g(orbit)|^2 in the slices
    idx. Unscented transform: 8 points +-2 columns of the Cholesky factor give
    E|g|^2 exactly when g is linear in the offsets. Also returns the change dg
    of g per column of the Cholesky factor, (n, 3, 4)."""
    pts = np.concatenate([2 * chol.transpose(0, 2, 1), -2 * chol.transpose(0, 2, 1)], axis=1)
    gl = beamlet_curvature(src, table, np.repeat(idx, 8), pts.reshape(-1, 4),
                           factory).reshape(len(idx), 8, 3)
    gco = np.stack([src.gx[idx], src.gy[idx], src.gs[idx]], axis=1)
    return (np.mean(np.linalg.norm(gl, axis=2), axis=1), np.mean(np.sum(gl**2, axis=2), axis=1),
            np.mean(np.sum((gl - gco[:, None, :]) ** 2, axis=2), axis=1),
            (gl[:, :4] - gl[:, 4:]).transpose(0, 2, 1) / 4)


def _uniform(rng, sequence, start, n, dim, shift):
    """(n, dim) numbers in (0, 1), from number ``start`` of the sequence."""
    if sequence == "random":
        u = rng.random((n, dim))
    else:
        i = np.arange(start + 1, start + n + 1)
        u = np.stack([(_halton(i, b) + s) % 1.0
                      for b, s in zip((2, 3, 5, 7, 11, 13, 17, 19)[:dim], shift)], axis=1)
    return np.clip(u, 1e-15, 1 - 1e-15)


def _monte_carlo(scene, emit, idx, gam, dl, g2ratio, mean_g, mean_g2, chol, current, n_photons,
                 seed, sequence, x_max, chunk) -> "Hits":
    """Single macro-photons (module docstring). mean_g, mean_g2: |g| and g^2
    of the slices, averaged over the beam (used only to choose the slices)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in _FIELDS + ("energy",)}
    lost_p = lost_n = 0.0
    p_k = power_per_length(gam, mean_g2 * g2ratio) * dl * current
    n_k = flux_per_length(gam, mean_g) * dl * current / E_CHARGE
    if n_photons <= 0:
        raise ValueError("n_photons must be positive")
    if len(idx) == 0 or p_k.sum() <= 0:
        return _hits(out, 0.0, 0.0, n_photons)
    counts = {"power": n_photons - n_photons // 2, "number": n_photons // 2}
    prob = {"power": p_k / p_k.sum(), "number": n_k / n_k.sum()}
    dim = 4 if chol is None else 8
    for kind, total in counts.items():
        cum = np.r_[0.0, np.cumsum(prob[kind])]
        cum /= cum[-1]
        shift = rng.random(8)
        for start in range(0, total, chunk):
            n = min(chunk, total - start)
            u = _uniform(rng, sequence, start, n, dim, shift)
            # slice, and position inside it from the rest of the same number
            k = np.clip(np.searchsorted(cum, u[:, 0], side="right") - 1, 0, len(idx) - 1)
            pos = (u[:, 0] - cum[k]) / np.maximum(cum[k + 1] - cum[k], 1e-300)
            sigma = (np.clip(pos, 0.0, 1.0) - 0.5) * dl[k]
            off = None
            if chol is not None:
                off = np.einsum("mij,mj->mi", chol[k], _box_muller(u[:, 4:]))
            g, org, dh, binormal = emit(k, sigma, np.full(n, off is not None), off)
            lit = g > 0
            k, g, org, dh, binormal, u = (v[lit] for v in (k, g, org, dh, binormal, u))
            x = spectrum.sample_x(u[:, 1], kind)
            is_pi = u[:, 3] < spectrum.pi_fraction(x, kind)
            xi = spectrum.sample_xi(u[:, 2], kind, is_pi)
            ec = critical_energy(gam[k], g)
            power = power_per_length(gam[k], g**2 * g2ratio[k]) * dl[k] * current
            rate = flux_per_length(gam[k], g) * dl[k] * current / E_CHARGE
            # g2ratio in the energy: the mean energy is then power / rate
            e = xi * spectrum.energy_scale(ec * g2ratio[k], x)
            w = rate / (counts["power"] * prob["power"][k] * e * E_CHARGE * rate / power
                        + counts["number"] * prob["number"][k])
            # the soft photons far outside the cone: direction limited to x_max
            psi = np.clip(x, -x_max, x_max) / gam[k]
            dirs = np.cos(psi)[:, None] * dh + np.sin(psi)[:, None] * binormal
            h = scene.trace(org, dirs)
            hit = h.object >= 0
            lost_p += _collect(out, h, org, dirs, w * e * E_CHARGE, w, idx[k], x, ec,
                               np.ones(len(k), dtype=bool))
            lost_n += float(w[~hit].sum())
            out["energy"].append(e[hit])
    return _hits(out, lost_p, lost_n, n_photons)


def _hits(out, lost_p, lost_n, n_photons=0) -> "Hits":
    cat = {}
    for k in list(out):       # one field at a time, freeing its pieces
        v = out.pop(k)
        cat[k] = np.concatenate(v) if v else np.zeros((0, 3) if k in ("point", "direction") else 0)
        del v
    for k in ("triangle", "source", "object", "tag"):
        cat[k] = cat[k].astype(np.int32, copy=False)
    return Hits(triangle=cat["triangle"], point=cat["point"],
                direction=cat["direction"], power=cat["power"], photons=cat["photons"],
                source=cat["source"], x=cat["x"], critical_energy=cat["ec"],
                cos_incidence=cat["cos"], lost_power=lost_p, lost_photons=lost_n,
                object=cat["object"], tag=cat["tag"],
                u=cat["u"], v=cat["v"], energy=cat.get("energy"), n_photons=n_photons)


def direct_light(src: Sources, table: ElementTable, wall, current: float = 1.0,
                 select=None, h_res: float = 2e-3, max_sub: int = 512,
                 n_power: int = 24, n_number: int = 48, x_max: float = 1e3,
                 chunk: int = 2_000_000, beam=None, n_beam: int = 8, seed: int = 1,
                 reverse: bool = False, beam_nodes: int | None = None, beam_ratio: float = 0.1,
                 method: str = "auto", n_photons: int = 1_000_000,
                 sequence: str = "random", beam_rays: int = 8, _parts=None) -> Hits:
    """Trace the direct light of the sources onto the wall.

    current: beam current [A]. select: boolean mask or indices of the
    sources to use (default: all with nonzero curvature; with a beam, all).
    beam: ``shinku.kosen.beam.Beam`` for these sources (None: the closed
    orbit only). Slices whose light the beam size changes by more than
    beam_ratio (power ratio, e.g. quadrupoles with the orbit near their
    axis) emit from particles of the beam: at least n_beam per slice, from
    a quasi-random sequence shifted by seed. All other slices emit from the
    closed orbit, and every ray is spread over the beam by beam_rays rays
    displaced at the wall, at lattice points that differ from ray to ray (see
    the module docstring), each with the power of the particles that arrive
    there; more of them give smoother results on small areas. beam_nodes: instead, the same
    beam_nodes^2 Gauss-Hermite nodes for every ray, which needs many more
    rays (7: 49 per ray). About 120 bytes are stored per hit; if that is
    too much, use ``shinku.kosen.parts.direct_light_in_parts``. reverse: the particles run
    against the direction of SAD's orbit (a ring written in the opposite
    direction to its beam; synrad3d's photon_direction = -1).
    wall: a ``Scene`` or a ``Wall``.
    method: "auto" (above) or "montecarlo": n_photons random macro-photons,
    each with its own energy (``Hits.energy``), from the pseudo-random
    (sequence="random") or a quasi-random ("halton") sequence of ``seed``.
    The arguments of the quadrature (h_res, n_power, n_number, n_beam,
    beam_nodes, beam_ratio, beam_rays) have no effect there.
    """
    if method not in ("auto", "montecarlo"):
        raise ValueError(f"unknown method {method!r}")
    if sequence not in ("random", "halton"):
        raise ValueError(f"unknown sequence {sequence!r}")
    if beam_rays < 1:
        raise ValueError("beam_rays must be at least 1")
    g = src.g
    keep = g > 0 if beam is None else np.ones(len(g), dtype=bool)
    if select is not None:
        m = np.zeros(len(g), dtype=bool)
        m[select] = True
        keep &= m
    idx = np.nonzero(keep)[0]
    gam = src.gamma_local[idx]
    p, d, c, ax = global_sources(src, table, frames=True, index=idx)
    dl = src.dl[idx]
    gabs = g[idx]
    # Simpson mean of g^2 over the slice relative to g^2 at its centre
    g2ratio = np.where(gabs > 0, src.g2[idx] / np.where(gabs > 0, gabs, 1.0) ** 2, 1.0)
    particle = np.zeros(len(idx), dtype=bool)   # slices emitting from beam particles
    f_pow = np.ones(len(idx))                     # beam-averaged power / closed orbit
    f_num = np.ones(len(idx))
    if beam is not None:
        chol = beam.cholesky()[idx]
        sig4 = beam.sigma[idx]
        factory = _ElementFactory(table)
        e_g, e_g2, e_dg2, dg = _beam_average(src, table, idx, chol, factory)
        particle = e_dg2 > beam_ratio * gabs**2
        ok = ~particle & (gabs > 0)
        f_pow[ok] = e_g2[ok] / gabs[ok] ** 2
        f_num[ok] = e_g[ok] / gabs[ok]
        g_vec = np.stack([src.gx[idx], src.gy[idx], src.gs[idx]], axis=1)
        full = beam_nodes is not None
        # without beam_nodes, the nodes serve only the distance of rays that miss
        gh_z, gh_w = np.polynomial.hermite_e.hermegauss(beam_nodes if full else 5)
        gh_w = gh_w / gh_w.sum()
        zz = np.stack(np.meshgrid(gh_z, gh_z, indexing="ij"), axis=-1).reshape(-1, 2)
        ww = np.outer(gh_w, gh_w).reshape(-1)
    scene = wall if isinstance(wall, Scene) else Scene.from_wall(wall)
    sgn = -1.0 if reverse else 1.0

    def emit(rep, sigma, pm, off):
        """Emission at the distance sigma from the centre of the slices rep,
        by particles with the offsets off where pm: |g|, position, unit
        direction and unit vector out of the plane of the orbit."""
        p_e, d_e, c_e = p[rep].copy(), d[rep].copy(), c[rep].copy()
        g_e = gabs[rep].copy()
        if np.any(pm):
            # particles of the beam: their own position, direction and curvature
            r = rep[pm]
            ex, ey, es = ax[r, 0], ax[r, 1], ax[r, 2]
            p_e[pm] += off[:, 0:1] * ex + off[:, 2:3] * ey
            dd = d_e[pm] + off[:, 1:2] * ex + off[:, 3:4] * ey
            dd /= np.linalg.norm(dd, axis=1)[:, None]
            d_e[pm] = dd
            gl = beamlet_curvature(src, table, idx[r], off, factory)
            cc = gl[:, 0:1] * ex + gl[:, 1:2] * ey + gl[:, 2:3] * es
            cc -= np.einsum("ij,ij->i", cc, dd)[:, None] * dd
            gg = np.linalg.norm(gl, axis=1)
            norm = np.linalg.norm(cc, axis=1)
            c_e[pm] = cc * np.where(norm > 0, gg / np.where(norm > 0, norm, 1.0), 0.0)[:, None]
            g_e[pm] = gg
        org = p_e + sigma[:, None] * d_e + 0.5 * sigma[:, None] ** 2 * c_e
        dh = d_e + sigma[:, None] * c_e
        dh /= sgn * np.linalg.norm(dh, axis=1)[:, None]
        norm = np.linalg.norm(c_e, axis=1)
        ghat = c_e / np.where(g_e > 0, norm, 1.0)[:, None]
        return g_e, org, dh, np.cross(dh, ghat)

    if method == "montecarlo":
        mean_g = gabs if beam is None else e_g
        mean_g2 = gabs**2 if beam is None else e_g2
        out = _monte_carlo(scene, emit, idx, gam, dl, g2ratio, mean_g, mean_g2,
                           None if beam is None else chol, current, n_photons, seed, sequence,
                           x_max, chunk)
        out.current = current
        return out
    n_emitted = n_lines = 0

    # first pass: distance to the wall along the orbit direction
    h0 = scene.trace(p, sgn * d)
    dist = np.where(h0.object >= 0, h0.t, 0.0)
    # length of wall lit by a slice: about dl on a pipe that follows the orbit,
    # more where the light comes from further away or grazes the wall
    swept = dist * gabs * dl
    cos0 = np.where(h0.object >= 0, np.abs(np.einsum("ij,ij->i", d, h0.normal)), 1.0)
    span = np.maximum(dl + swept, swept / np.maximum(cos0, 1e-3))
    n_sub = np.clip(np.ceil(span / h_res), 1, max_sub).astype(np.int64)
    coarse = span / h_res > 1.5 * max_sub
    if np.any(coarse):
        warnings.warn(f"{coarse.sum()} slices have more light spread than max_sub = {max_sub} "
                      f"points resolve (up to {1e3 * (span / max_sub).max():.3g} mm between "
                      f"hits, h_res = {1e3 * h_res:.3g} mm): use shorter slices "
                      "(build_sources(ds_max=...)) or a larger max_sub", stacklevel=2)
    n_sub = np.where(particle, np.maximum(n_sub, n_beam), n_sub)

    nodes, wp, wn = spectrum.strata(n_power=n_power, n_number=n_number, x_max=x_max)
    nx = len(nodes)

    out = {k: [] for k in _FIELDS}
    lost_p = lost_n = 0.0
    # process sources in groups of about `chunk` rays
    n_spread = 1 if beam is None else len(ww) if full else beam_rays
    cum = np.cumsum(n_sub * nx * np.where(particle | (beam is None), 1, n_spread))
    if len(idx) and _parts is None and cum[-1] * HIT_BYTES > 8e9:
        warnings.warn(f"{cum[-1] / 1e6:.0f} million rays need about {cum[-1] * HIT_BYTES / 1e9:.0f} GB "
                      "of memory: use direct_light_in_parts (shinku.kosen.parts), "
                      "method=\"montecarlo\", a larger h_res, or a part of the ring at a time",
                      stacklevel=2)
    groups = np.split(np.arange(len(idx)), np.searchsorted(cum, np.arange(chunk, cum[-1], chunk))) \
        if len(idx) else []
    groups = [k for k in groups if len(k)]
    for i_part, k in enumerate(groups):
        if _parts is not None:
            state = _parts.begin(i_part, len(groups))
            if state is not None:
                n_emitted, n_lines = state
                continue
        # emission points along each slice
        ns = n_sub[k]
        rep = np.repeat(k, ns)
        ns_rep = np.repeat(ns, ns)
        j = np.arange(len(rep)) - np.repeat(np.cumsum(ns) - ns, ns)
        sigma = ((j + 0.5) / ns_rep - 0.5) * dl[rep]
        pm = particle[rep]
        off = None
        if np.any(pm):
            r = rep[pm]
            off = np.einsum("mij,mj->mi", chol[r], gaussian_points(n_emitted, len(r), seed))
            n_emitted += len(r)
        g_rep, org, dh, binormal = emit(rep, sigma, pm, off)
        gam_rep = gam[rep]
        energy = power_per_length(gam_rep, g_rep**2 * g2ratio[rep]) * dl[rep] * current
        number = flux_per_length(gam_rep, g_rep) * dl[rep] * current / E_CHARGE
        energy = np.where(pm, energy, energy * f_pow[rep])
        number = np.where(pm, number, number * f_num[rep])
        ec = critical_energy(gam_rep, g_rep)
        lit = g_rep > 0
        # drop particles that do not radiate
        rep, ns_rep, org, dh, binormal = rep[lit], ns_rep[lit], org[lit], dh[lit], binormal[lit]
        energy, number, ec = energy[lit], number[lit], ec[lit]
        # out-of-plane angles
        psi = nodes[None, :] / gam[rep][:, None]                 # (m, nx)
        cps, sps = np.cos(psi), np.sin(psi)
        dirs = (cps[:, :, None] * dh[:, None, :] + sps[:, :, None] * binormal[:, None, :])
        orgs = np.broadcast_to(org[:, None, :], dirs.shape)
        wpow = (energy / ns_rep)[:, None] * wp[None, :]
        wnum = (number / ns_rep)[:, None] * wn[None, :]
        srcid = np.broadcast_to(idx[rep][:, None], psi.shape)
        xs = np.broadcast_to(nodes[None, :], psi.shape)
        ecs = np.broadcast_to(ec[:, None], psi.shape)
        dirs = dirs.reshape(-1, 3)
        orgs = orgs.reshape(-1, 3)
        wpow, wnum = wpow.reshape(-1), wnum.reshape(-1)
        srcid, xs, ecs = srcid.reshape(-1), xs.reshape(-1), ecs.reshape(-1)
        h = scene.trace(orgs, dirs)
        spread = np.zeros(len(dirs), dtype=bool)
        if beam is not None:
            spread = ~np.repeat(particle[rep], nx)
        keep = ~spread
        lost_p += _collect(out, h, orgs, dirs, wpow, wnum, srcid, xs, ecs, keep)
        lost_n += float(wnum[keep & (h.object < 0)].sum())
        if np.any(spread):
            # deterministic beam quadrature around each ray (module docstring)
            i = np.nonzero(spread)[0]
            k_src = np.repeat(rep, nx)[i]
            hit_c = h.object[i] >= 0
            # a central ray that misses: its distance is first taken from the
            # other rays of the same emission point (or the orbit direction),
            # then from the hits of its own quadrature rays
            t2 = np.where(h.object >= 0, h.t, np.nan).reshape(-1, nx)
            row = np.nanmedian(np.where(np.isnan(t2).all(axis=1)[:, None], 0.0, t2), axis=1)
            L = np.where(hit_c, h.t[i], 0.0)
            guess = np.repeat(row, nx)[i]
            guess = np.where(guess > 0, guess, dist[k_src])
            L = np.where(hit_c, L, np.where(guess > 0, guess, 1.0))
            miss = np.nonzero(~hit_c)[0]
            if len(miss):
                o2, d2 = _beam_rays(orgs[i[miss]], dirs[i[miss]], L[miss], sig4[k_src[miss]],
                                    ax[k_src[miss]], sgn, zz)
                h2 = scene.trace(o2, d2)
                t2 = np.where(h2.object >= 0, h2.t, 0.0).reshape(len(miss), -1)
                w2 = ww * (t2 > 0)
                sw = w2.sum(axis=1)
                L[miss] = np.where(sw > 0, (w2 * t2).sum(axis=1) / np.where(sw > 0, sw, 1.0),
                                   L[miss])
            for part in np.array_split(np.arange(len(i)), max(1, len(i) * n_spread // chunk)):
                ii, kk = i[part], k_src[part]
                z2 = zz if full else _beam_nodes(n_lines + ii // nx, ii % nx, n_spread)
                w2 = np.tile(ww, len(ii)) if full else 1.0 / n_spread
                o2, d2, f2 = _beam_rays(orgs[ii], dirs[ii], L[part], sig4[kk], ax[kk], sgn, z2,
                                        (chol[kk], g_vec[kk], dg[kk]))
                h2 = scene.trace(o2, d2)
                rp = np.repeat(ii, n_spread)
                # power, photons and critical energy go with g^2, |g| and |g|
                kr = np.repeat(kk, n_spread)
                f1 = np.sqrt(f2 * e_g2[kr])
                wn2 = wnum[rp] * w2 * f1 / e_g[kr]
                lost_p += _collect(out, h2, o2, d2, wpow[rp] * w2 * f2, wn2, srcid[rp], xs[rp],
                                   ecs[rp] * f1 / gabs[kr], np.ones(len(rp), dtype=bool))
                lost_n += float(wn2[h2.object < 0].sum())
        n_lines += len(rep)
        if _parts is not None:
            part = _hits(out, lost_p, lost_n)
            part.current = current
            _parts.end(i_part, part, n_emitted, n_lines)
            out, lost_p, lost_n, part = {k: [] for k in _FIELDS}, 0.0, 0.0, None
    out = _hits(out, lost_p, lost_n)
    out.current = current
    return out
