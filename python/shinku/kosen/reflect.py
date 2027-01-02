"""Reflected synchrotron light: Monte Carlo after the first hit.

``reflect_light`` takes the direct light of ``shinku.kosen.direct`` and
follows what the wall reflects.

* First hit: the absorbed power and photon number of every direct ray are
  computed with the reflectivity averaged over the ray's spectrum (exact
  distribution of the photon energy at its angle X). No random numbers: the
  direct part keeps its zero noise.
* Reflected light: macro-photons are drawn from the reflected part of the
  direct rays (ray, polarization term, energy), half of them in proportion
  to the power and half to the photon number, with the weight of the
  combined density, so that both the heat load and the photon flux are
  sampled well. At each hit a macro-photon leaves the fraction 1 - R of its
  weight on the wall and continues with R; small weights are ended by
  Russian roulette, which keeps the averages.
* Reflections do not change the energy of a photon. With ``e_min``, photons
  below this energy are not drawn at all, and what is above it stays the same.
* The direction after a reflection is specular with the probability
  exp(-g), otherwise diffuse (``shinku.kosen.roughness``, or
  ``shinku.kosen.facets`` for ``Surface(..., model="facet")``).

Reflections are elastic; fluorescence, scattering in the wall material and
the polarization dependence of the reflectivity are not included.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import spectrum
from .direct import E_CHARGE, Hits
from .facets import FacetReflectivity, facet_scatter
from .optics import Reflectivity
from .roughness import roughness_g, sample_diffuse
from .scene import Scene


@dataclass
class Surface:
    """Optical properties of a surface: smooth-surface reflectivity (None:
    absorbs everything), rms roughness and correlation length [m] (sigma = 0:
    mirror).

    model: "kirchhoff" (``shinku.kosen.roughness``: Dugan and Sagan, the
    reflectivity at the nominal angle) or "facet" (``shinku.kosen.facets``:
    the reflectivity at the local angle, shadowing, multiple reflections on
    the surface)."""

    reflectivity: Reflectivity | None = None
    sigma: float = 0.0
    corr: float = 1e-6
    model: str = "kirchhoff"

    def __post_init__(self):
        if self.model not in ("kirchhoff", "facet"):
            raise ValueError(f"unknown roughness model {self.model!r}")

    @cached_property
    def effective(self):
        """Reflectivity of the surface with its roughness, called with the
        energy and the nominal grazing angle."""
        if self.model == "facet" and self.sigma > 0 and self.reflectivity is not None:
            return FacetReflectivity(self.reflectivity, self.sigma, self.corr)
        return self.reflectivity


@dataclass
class ReflectedLight:
    """Result of ``reflect_light``. Powers in W, photon rates in 1/s."""

    first: Hits               # direct rays with the absorbed power and photons
    power: np.ndarray         # absorbed power of each later hit
    photons: np.ndarray       # absorbed photon rate
    energy: np.ndarray        # photon energy [eV]
    point: np.ndarray         # (n, 3)
    object: np.ndarray
    triangle: np.ndarray
    tag: np.ndarray
    u: np.ndarray
    v: np.ndarray
    order: np.ndarray         # number of reflections before this hit (>= 1)
    history: np.ndarray       # macro-photon (hits of one photon share it)
    source: np.ndarray        # source slice of the photon
    n_photons: int = 0
    reflected_power: float = 0.0     # leaving the first hits (above e_min)
    reflected_photons: float = 0.0
    lost_power: float = 0.0          # reflected light that hit nothing
    lost_photons: float = 0.0
    unfinished_power: float = 0.0    # still flying after max_reflections
    ray: np.ndarray = None           # direct hit from which each macro-photon started
    incident: Hits = None            # the direct light as it arrives (what was given)
    start_photons: np.ndarray = None     # photon rate of each macro-photon at the start
    start_energy: np.ndarray = None      # and its energy [eV]
    arriving: np.ndarray = None      # photon rate that arrives at each later hit
    spectra: list = None             # reflectivities of the surfaces, per direct hit:
    owner: np.ndarray = None         # index into them (-1: absorbs everything)
    e_min: float = 0.0               # only reflected photons above this energy were followed [eV]
    cut_power: float = 0.0           # reflected light below it, not followed
    cut_photons: float = 0.0

    def first_above(self, e_min: float):
        """Power [W] and photon rate [1/s] that the wall absorbs at the first
        hits in photons above the energy e_min [eV]. No random numbers: the
        spectrum of every direct ray times 1 - R, integrated from e_min."""
        q = self.incident
        if q.energy is not None:
            m = q.energy >= e_min
            return self.first.power * m, self.first.photons * m
        if e_min <= 0:
            return self.first.power, self.first.photons
        power, number = q.above(e_min)
        for k, sp in enumerate(self.spectra):
            rays = np.nonzero(self.owner == k)[0]
            table = sp.absorptivity_above(e_min)
            for i in np.array_split(rays, len(rays) // 1_000_000 + 1):
                scale, xq = q._scale(i), q.x[i]
                angle = np.arcsin(np.clip(q.cos_incidence[i], 0.0, 1.0))
                for kind, w in (("power", power), ("number", number)):
                    f = spectrum.pi_fraction(xq, kind)
                    s, p = (g * spectrum.fraction_above(e_min / np.maximum(scale, 1e-300), kind, pol)
                            for g, pol in ((1 - f, "sigma"), (f, "pi")))
                    kept = (s * sp.interpolate(table[kind, "sigma"], scale, angle)
                            + p * sp.interpolate(table[kind, "pi"], scale, angle))
                    w[i] *= np.where(s + p > 0, kept / np.where(s + p > 0, s + p, 1.0), 0.0)
        return power, number

    def _first_hits(self) -> Hits:
        """The first hits, with the photons counted from the same energy as the later ones."""
        if self.e_min <= 0:
            return self.first
        return Hits(**{**self.first.__dict__, "photons": self.first_above(self.e_min)[1]})

    def per_triangle(self, n_triangles: int, object: int = 0):
        """Absorbed power [W] and photon rate [1/s] per triangle of one
        object, first hits included. With a limit ``e_min`` the photons are
        those above it."""
        p, n = self._first_hits().per_triangle(n_triangles, object)
        m = self.object == object
        p = p + np.bincount(self.triangle[m], weights=self.power[m], minlength=n_triangles)
        n = n + np.bincount(self.triangle[m], weights=self.photons[m], minlength=n_triangles)
        return p, n

    def per_tag(self, scene: Scene) -> dict:
        """Absorbed power [W] and photon rate [1/s] per surface tag name,
        first hits included. With a limit ``e_min`` the photons are those
        above it."""
        out = self._first_hits().per_tag(scene)
        for name, i in scene.tags.items():
            m = self.tag == i
            out[name] = (out[name][0] + float(self.power[m].sum()),
                         out[name][1] + float(self.photons[m].sum()))
        return out

    def total(self, first_mask, later_mask):
        """Absorbed power on a part of the wall, chosen by masks over the
        first and the later hits, and its statistical error (with that of the
        direct light when this is a Monte Carlo result too)."""
        w = self.power * later_mask
        per = np.bincount(self.history, weights=w, minlength=self.n_photons)
        if self.first.n_photons:
            # all the light that descends from one direct photon counts as one
            c = self.first.power * first_mask + np.bincount(self.ray, weights=per,
                                                            minlength=len(self.first))
            err = np.sqrt(max(np.sum(c**2) - c.sum() ** 2 / self.first.n_photons, 0.0))
            return float(c.sum()), float(err)
        err = np.sqrt(max(np.sum(per**2) - per.sum() ** 2 / max(self.n_photons, 1), 0.0))
        return float(self.first.power[first_mask].sum() + per.sum()), float(err)


class _Spectrum:
    """Spectrum-averaged reflectivities and energy sampling for one surface."""

    def __init__(self, refl: Reflectivity):
        self.refl = refl
        self.above = {}
        self.edges, self.w = spectrum.xi_grid()
        self.mid = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.le = np.linspace(np.log(1e-3), np.log(1e8), 250)
        self.la = np.linspace(np.log(1e-6), np.log(np.pi / 2), 200)
        # One private table per ordinary reflectivity. Threshold tables and
        # stochastic results belong to each run. Never share writable arrays.
        key = None
        if type(refl) is Reflectivity:
            arrays = (refl.log_e, refl.angle, refl.log_a, refl.values, self.edges, *self.w.values())
            key = (refl.e_max, refl._ue, refl._ua, tuple(
                (a.shape, a.dtype.str, hashlib.sha256(np.ascontiguousarray(a)).digest())
                for a in arrays))
            saved = getattr(refl, "_spectrum_cache", None)
            if saved is not None and saved[0] == key:
                self.mean = {k: v.copy() for k, v in saved[1].items()}
                return
        e = np.exp(self.le)[:, None, None] * self.mid[None, None, :]
        self.mean = {k: np.empty((len(self.le), len(self.la))) for k in self.w}
        grid = e[:, 0, :]
        evaluate = (refl._at_energy(grid, native=True) if key is not None
                    else lambda a: refl(grid, a))
        for j, a in enumerate(np.exp(self.la)):
            r = evaluate(a)
            for k, w in self.w.items():
                self.mean[k][:, j] = r @ w

        if key is not None:
            refl._spectrum_cache = key, {k: v.copy() for k, v in self.mean.items()}

    def average(self, kind, pol, scale, angle):
        """Reflectivity averaged over the power or number spectrum."""
        return self.interpolate(self.mean[kind, pol], scale, angle)

    def absorptivity_above(self, e_min):
        """Tables like ``mean`` of 1 - R averaged over the photons above e_min.
        An average and not a sum, because it stays smooth where few photons
        are left above e_min. Kept for the next call."""
        if e_min in self.above:
            return self.above[e_min]
        out = {k: np.empty((len(self.le), len(self.la))) for k in self.w}
        c = np.cbrt(self.edges)
        scale = np.exp(self.le)
        # part of every cell above e_min, as in spectrum.fraction_above
        at = np.cbrt(e_min / scale)[:, None]
        part = np.clip((c[1:] - at) / np.diff(c), 0.0, 1.0)
        e = scale[:, None] * self.mid
        w = {k: part * v for k, v in self.w.items()}
        total = {k: v.sum(axis=1) for k, v in w.items()}
        for j, a in enumerate(np.exp(self.la)):
            away = 1.0 - self.refl(e, a)
            edge = 1.0 - float(self.refl(np.array([e_min]), np.array([a]))[0])
            for k in w:
                t = total[k]
                out[k][:, j] = np.where(t > 0, np.sum(w[k] * away, axis=1)
                                        / np.where(t > 0, t, 1.0), edge)
        self.above[e_min] = out
        return out

    def interpolate(self, t, scale, angle):
        """Values of a table over (scale, angle)."""
        u = np.clip((np.log(np.maximum(scale, 1e-300)) - self.le[0]) / (self.le[1] - self.le[0]),
                    0, len(self.le) - 1.000001)
        v = np.clip((np.log(np.maximum(angle, 1e-300)) - self.la[0]) / (self.la[1] - self.la[0]),
                    0, len(self.la) - 1.000001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        return ((1 - fu) * ((1 - fv) * t[i, j] + fv * t[i, j + 1])
                + fu * ((1 - fv) * t[i + 1, j] + fv * t[i + 1, j + 1]))

    def sample(self, kind, is_pi, scale, angle, rng, e_min=0.0):
        """Photon energies above e_min from the spectrum weighted with the reflectivity."""
        n = len(scale)
        out = np.zeros(n)
        cum = {p: np.r_[0.0, np.cumsum(self.w[kind, p])] for p in ("sigma", "pi")}
        if e_min > 0:
            lowest = e_min / scale
            # part of the spectrum above each edge, summed from the end: exact far out too
            tail = {p: np.r_[np.cumsum(self.w[kind, p][::-1])[::-1], 0.0] for p in cum}

        def draw_above(u, pi, at):
            xi = np.empty(len(u))
            for flag, p in ((False, "sigma"), (True, "pi")):
                m = pi == flag
                t = (1 - u[m]) * np.interp(at[m], self.edges, tail[p])
                k = len(self.mid) - np.searchsorted(tail[p][::-1], t, side="left")
                k = np.clip(k, 0, len(self.mid) - 1)
                f = (t - tail[p][k + 1]) / np.maximum(tail[p][k] - tail[p][k + 1], 1e-300)
                xi[m] = self.edges[k + 1] - np.clip(f, 0, 1) * (self.edges[k + 1] - self.edges[k])
            return np.maximum(xi, at)

        def draw(u, pi):
            xi = np.empty(len(u))
            for flag, p in ((False, "sigma"), (True, "pi")):
                m = pi == flag
                c = cum[p]
                k = np.clip(np.searchsorted(c, u[m], side="right") - 1, 0, len(self.mid) - 1)
                f = (u[m] - c[k]) / np.maximum(c[k + 1] - c[k], 1e-300)
                xi[m] = self.edges[k] + np.clip(f, 0, 1) * (self.edges[k + 1] - self.edges[k])
            return xi

        todo = np.arange(n)
        for _ in range(40):
            if len(todo) == 0:
                break
            u = rng.random(len(todo))
            e = (draw_above(u, is_pi[todo], lowest[todo]) if e_min > 0
                 else draw(u, is_pi[todo])) * scale[todo]
            ok = rng.random(len(todo)) < self.refl(e, angle[todo])
            out[todo[ok]] = e[ok]
            todo = todo[~ok]
        # low reflectivity: on the cells
        for part in np.array_split(todo, len(todo) // 20000 + 1) if len(todo) else ():
            r = self.refl(scale[part, None] * self.mid[None, :], angle[part, None])
            r = r * np.where(is_pi[part, None], self.w[kind, "pi"], self.w[kind, "sigma"])
            low = self.edges[None, :-1]
            if e_min > 0:
                low = np.clip(lowest[part, None], low, self.edges[None, 1:])
                r = r * (self.edges[1:] - low) / np.diff(self.edges)
            c = np.cumsum(r, axis=1)
            k = np.sum(c < (rng.random(len(part)) * c[:, -1])[:, None], axis=1)
            k = np.minimum(k, len(self.mid) - 1)
            low = np.broadcast_to(low, r.shape)[np.arange(len(part)), k]
            xi = low + rng.random(len(part)) * (self.edges[k + 1] - low)
            out[part] = xi * scale[part]
        if e_min > 0:
            np.maximum(out, e_min, out=out)      # rounding
        return out


def _by_surface(surfaces, scene, tag):
    """(surface, mask) for the surfaces of the tags present."""
    if isinstance(surfaces, Surface):
        return [(surfaces, np.ones(len(tag), dtype=bool))]
    out = []
    for i in np.unique(tag):
        name = scene.tag_name(int(i))
        if name not in surfaces and "default" not in surfaces:
            raise KeyError(f"no surface given for the tag {name!r}")
        out.append((surfaces.get(name, surfaces.get("default")), tag == i))
    return out


def scatter(direction, normal, energy, surface: Surface, rng, g_facet: float = 100.0):
    """New directions of reflected photons (unit vectors; the normals point
    to the side the photons come from), and factors on their weights. The
    factors have the mean 1 and are 1 except with the "facet" model."""
    y = np.clip(-np.einsum("ij,ij->i", direction, normal), 1e-12, 1.0)
    new = direction + 2 * y[:, None] * normal
    factor = np.ones(len(y))
    if surface.sigma > 0:
        facet = surface.model == "facet"
        if facet:
            m = np.arange(len(y))
        else:
            g = roughness_g(energy, y, surface.sigma)
            m = np.nonzero(rng.random(len(y)) >= np.exp(-g))[0]
        if len(m):
            t = direction[m] + y[m, None] * normal[m]
            nt = np.linalg.norm(t, axis=1)
            head_on = nt < 1e-9                  # no preferred direction
            if np.any(head_on):
                ref = np.where(np.abs(normal[m, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
                t = np.where(head_on[:, None], np.cross(normal[m], ref), t)
                nt = np.linalg.norm(t, axis=1)
            t = t / nt[:, None]
            b = np.cross(normal[m], t)
            if facet:
                v, factor = facet_scatter(energy, y, surface.effective, rng)
            else:
                v = sample_diffuse(energy[m], y[m], surface.sigma, surface.corr, rng, g_facet)
            new[m] = v[:, :1] * t + v[:, 1:2] * b + v[:, 2:3] * normal[m]
    return new / np.linalg.norm(new, axis=1)[:, None], factor


def reflect_light(hits: Hits, wall, surfaces, n_photons: int = 1_000_000, seed: int = 1,
                  max_reflections: int = 1000, roulette: float = 0.05,
                  batch: int = 500_000, *, importance=None, e_min: float = 0.0) -> ReflectedLight:
    """Follow the light that the wall reflects.

    hits: result of ``direct_light`` on the same wall (Scene or Wall).
    surfaces: one ``Surface``, or a dictionary tag name -> Surface (the key
    "default" for all other tags). n_photons: macro-photons for the
    reflected light. roulette: weight, relative to the weight at the start,
    below which a photon is ended with probability 1/2 or continues with
    twice the weight. importance: a positive number for every direct hit;
    macro-photons start there that many times as often, with a weight as
    many times smaller. The mean of every result stays the same, the noise
    moves from one place to another (``importance_from``). e_min: follow
    only the reflected photons above this energy [eV]. What is above it does
    not change; what the wall reflects below it is left out of the later
    hits and given as ``cut_power`` and ``cut_photons``.
    """
    if not (np.isfinite(e_min) and e_min >= 0):
        raise ValueError("e_min: an energy in eV, 0 or above")
    scene = wall if isinstance(wall, Scene) else Scene.from_wall(wall)
    rng = np.random.default_rng(seed)
    n = len(hits)
    angle = np.arcsin(np.clip(hits.cos_incidence, 0.0, 1.0))
    scale = hits.scale
    # reflected power and number of each ray, per polarization term
    refl = {k: np.zeros((n, 2)) for k in ("power", "number")}
    # and the part of it that is followed
    above = {k: np.zeros((n, 2)) for k in refl} if e_min > 0 else refl
    spectra = []
    owner = np.full(n, -1)
    for surf, m in _by_surface(surfaces, scene, hits.tag):
        if surf is None or surf.reflectivity is None:
            continue
        owner[m] = len(spectra)
        if hits.energy is not None:      # single photons with their own energy
            r = surf.effective(hits.energy[m], angle[m])
            refl["power"][m, 0], refl["number"][m, 0] = hits.power[m] * r, hits.photons[m] * r
            if e_min > 0:
                for k in refl:
                    above[k][m, 0] = refl[k][m, 0] * (hits.energy[m] >= e_min)
            spectra.append((None, surf))
            continue
        sp = _Spectrum(surf.effective)
        spectra.append((sp, surf))
        rays = np.nonzero(m)[0]
        for i in np.array_split(rays, len(rays) // 1_000_000 + 1):      # less memory at a time
            for kind, w in (("power", hits.power), ("number", hits.photons)):
                fpi = spectrum.pi_fraction(hits.x[i], kind)
                refl[kind][i, 0] = w[i] * (1 - fpi) * sp.average(kind, "sigma", scale[i], angle[i])
                refl[kind][i, 1] = w[i] * fpi * sp.average(kind, "pi", scale[i], angle[i])
                if e_min > 0:
                    table = sp.absorptivity_above(e_min)
                    xi = e_min / np.maximum(scale[i], 1e-300)
                    for col, (pol, f) in enumerate((("sigma", 1 - fpi), ("pi", fpi))):
                        r = 1.0 - sp.interpolate(table[kind, pol], scale[i], angle[i])
                        above[kind][i, col] = np.minimum(
                            w[i] * f * spectrum.fraction_above(xi, kind, pol) * np.maximum(r, 0.0),
                            refl[kind][i, col])
    rp, rn = refl["power"], refl["number"]
    tot_p, tot_n = float(above["power"].sum()), float(above["number"].sum())
    first = Hits(**{**hits.__dict__, "power": hits.power - rp.sum(axis=1),
                    "photons": hits.photons - rn.sum(axis=1)})

    rec = {k: [] for k in ("power", "photons", "energy", "point", "object", "triangle", "tag",
                           "arriving", "u", "v", "order", "history", "source")}
    out = dict(lost_power=0.0, lost_photons=0.0, unfinished_power=0.0)
    if tot_p <= 0 or n_photons <= 0:
        n_photons = 0
    n_half = n_photons // 2
    counts = {"power": n_photons - n_half, "number": n_half}
    proposal = above
    norm_p, norm_n = tot_p, tot_n
    if importance is not None:
        bias = np.asarray(importance, dtype=float)
        if bias.shape != (n,) or not np.isfinite(bias).all() or np.any(bias <= 0):
            raise ValueError("importance must be positive and finite for each first hit")
        if n:
            bias = bias / bias.max()
        if np.any(bias < 1e-10):
            raise ValueError("importance range exceeds 1e10")
        proposal = {k: above[k] * bias[:, None] for k in counts}
        norm_p, norm_n = (float(proposal[k].sum()) for k in ("power", "number"))
    cum = {k: np.cumsum(proposal[k].ravel()) for k in counts}
    done = 0
    rays = np.zeros(n_photons, dtype=np.int64)
    start_e, start_w = np.zeros(n_photons), np.zeros(n_photons)
    for kind, total in counts.items():
        for start in range(0, total, batch):
            nb = min(batch, total - start)
            # stratified choice of the rays
            u = (start + np.arange(nb) + rng.random(nb)) / total * cum[kind][-1]
            j = np.minimum(np.searchsorted(cum[kind], u, side="right"), 2 * n - 1)
            ray, is_pi = j // 2, (j % 2).astype(bool)
            rays[done:done + nb] = ray
            e = np.empty(nb)
            d = hits.direction[ray]
            for k, (sp, _) in enumerate(spectra):
                m = owner[ray] == k
                if sp is None:
                    e[m] = hits.energy[ray[m]]
                    continue
                e[m] = sp.sample(kind, is_pi[m], scale[ray[m]], angle[ray[m]], rng, e_min)
            normal = _normals(scene, hits, ray, d)
            # photon rate per macro-photon: the inverse of the combined density
            w = 1.0 / (counts["power"] * e * E_CHARGE / norm_p + counts["number"] / norm_n)
            if importance is not None:
                w /= bias[ray]
            start_e[done:done + nb], start_w[done:done + nb] = e, w
            _follow(scene, surfaces, rng, hits.point[ray], d, normal, hits.tag[ray], e, w,
                    np.arange(done, done + nb), hits.source[ray], rec, out, max_reflections,
                    roulette)
            done += nb
    cat = {k: (np.concatenate(v) if v else np.zeros((0, 3) if k == "point" else 0))
           for k, v in rec.items()}
    for k in ("object", "triangle", "tag", "order", "history", "source"):
        cat[k] = cat[k].astype(np.int64)
    return ReflectedLight(first=first, n_photons=n_photons, reflected_power=tot_p,
                          reflected_photons=tot_n, ray=rays, incident=hits,
                          start_photons=start_w, start_energy=start_e, owner=owner,
                          spectra=[sp for sp, _ in spectra], e_min=float(e_min),
                          cut_power=float(rp.sum()) - tot_p, cut_photons=float(rn.sum()) - tot_n,
                          **cat, **out)


def importance_from(pilot: ReflectedLight, target, groups, weight="power", floor=0.1):
    """``importance`` for ``reflect_light`` that lowers the noise on a part of
    the wall, from a short run without it.

    pilot: its result, with another seed than the run that follows. target:
    mask over its later hits (``pilot.power``), True on the part of interest.
    groups: a whole number from 0 for every direct hit; those with the same number
    get the same importance, e.g. ``np.digitize(s, edges)``. Each group needs
    some macro-photons in the pilot. weight: "power" or "photons".
    floor: smallest importance over the largest, so that light that the pilot
    missed is still followed.

    The importance is the root mean square of what a macro-photon of the group
    leaves on the target, relative to its start: the choice with the least noise."""
    if weight not in ("power", "photons"):
        raise ValueError('weight is "power" or "photons"')
    if not 0 < floor <= 1:
        raise ValueError("floor must be above 0, and at most 1")
    groups = np.asarray(groups)
    if groups.shape != (len(pilot.first),) or groups.dtype.kind not in "iu" or np.any(groups < 0):
        raise ValueError("groups must be a whole number from 0 for every direct hit")
    left = np.bincount(pilot.history, weights=getattr(pilot, weight) * target,
                       minlength=pilot.n_photons)
    start = pilot.start_photons * (pilot.start_energy * E_CHARGE if weight == "power" else 1.0)
    if not left.any():
        raise ValueError("no light of the pilot reached the target: take more macro-photons")
    g = groups[pilot.ray]
    k = int(groups.max()) + 1
    square = np.bincount(g, weights=left**2 / start, minlength=k)
    total = np.bincount(g, weights=start, minlength=k)
    mean = np.sqrt(square.sum() / total.sum())          # for groups without a macro-photon
    rms = np.sqrt(np.divide(square, total, out=np.full(k, mean**2), where=total > 0))
    return np.maximum(rms / rms.max(), floor)[groups]


def _normals(scene, hits, ray, d):
    """Surface normals at the direct hits, by tracing the last 1e-6 m of the rays."""
    back = 1e-6
    h = scene.trace(hits.point[ray] - back * d, d)
    bad = (h.object != hits.object[ray]) | (h.prim != hits.triangle[ray])
    if np.any(bad):      # start point behind another surface: a shorter step
        i = np.nonzero(bad)[0]
        q = scene.trace(hits.point[ray[i]] - 1e-9 * d[i], d[i])
        use = q.object >= 0
        h.normal[i[use]] = q.normal[use]
    return h.normal


def _follow(scene, surfaces, rng, p, d, normal, tag, e, w, history, source, rec, out,
            max_reflections, roulette):
    w0 = w.copy()
    # Only predict multiple bounces when every reflection is specular.
    bulk = (isinstance(surfaces, Surface) and surfaces.sigma == 0 and not scene.unions
            and hasattr(scene._core, "predict"))
    pending = None
    for order in range(1, max_reflections + 1):
        if isinstance(surfaces, Surface):
            new, factor = scatter(d, normal, e, surfaces, rng)
        else:
            new, factor = np.empty_like(d), np.ones(len(e))
            for surf, m in _by_surface(surfaces, scene, tag):
                if np.any(m):
                    new[m], factor[m] = scatter(d[m], normal[m], e[m], surf, rng)
        d, w = new, w * factor
        origin = p + 1e-9 * normal
        if bulk:
            from .scene import Hit
            core = scene._core
            if pending is None or not len(pending):
                depth = min(getattr(core, "depth", 8), max_reflections-order+1)
                pending = core.predict(origin, d, 1e-12, depth)
            idx, pending = pending[0], pending[1:]
            h = Hit(*core.refine(origin, d, 1e-12, idx))
            predicted = core.ids[idx]
            bad = (idx < 0) | (predicted[:, 0] != h.object) | (predicted[:, 1] != h.prim)
            if bad.any():
                pending[:, bad] = -1
        else:
            h = scene.trace(origin, d)
        hit = h.object >= 0
        complete = np.all(hit)
        if not complete:
            out["lost_photons"] += float(w[~hit].sum())
            out["lost_power"] += float((w * e)[~hit].sum() * E_CHARGE)
        p = p + h.t[:, None] * d
        normal, tag = h.normal, h.tag
        r = np.zeros(len(e))
        cosi = np.clip(-np.einsum("ij,ij->i", d, normal), 0.0, 1.0)
        on = np.nonzero(hit)[0]
        for surf, m in _by_surface(surfaces, scene, tag[on]):
            if surf is not None and surf.reflectivity is not None:
                i = on[m]
                r[i] = surf.effective(e[i], np.arcsin(cosi[i]))
        a = w * (1 - r)
        for k, v in (("power", a * e * E_CHARGE), ("photons", a), ("arriving", w), ("energy", e),
                     ("point", p), ("object", h.object), ("triangle", h.prim), ("tag", tag), ("u", h.u),
                     ("v", h.v), ("order", np.full(len(e), order)), ("history", history),
                     ("source", source)):
            rec[k].append(v if complete else v[hit])
        w = w * r
        low = w < roulette * w0
        live = hit & (w > 0) & (~low | (rng.random(len(w)) < 0.5))
        w = np.where(low, 2 * w, w)
        if np.all(live):
            continue
        if bulk:
            pending = pending[:, live]
        p, d, normal, tag, e, w, w0, history, source = (
            v[live] for v in (p, d, normal, tag, e, w, w0, history, source))
        if len(e) == 0:
            return
    out["unfinished_power"] += float((w * e).sum() * E_CHARGE)
