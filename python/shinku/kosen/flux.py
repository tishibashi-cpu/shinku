"""Photon flux on the wall above energy thresholds: the input of
photon-stimulated desorption (Kiryu).

``photon_flux`` collects from ``direct_light`` or ``reflect_light`` the number
of photons above one or several energies, per bin of s and per triangle of the
wall, with the areas and the beam current:

    f = photon_flux(light, scene, sources, table, s_edges, e_min=(0, 10))
    f.per_length(10)              # absorbed photons [1/s/m] above 10 eV
    f.dose(10, ampere_hours=100)  # photons per metre after 100 A h
    f.save("flux.npz")

"absorbed" counts every photon once, where the wall takes it up. "arriving"
counts it again at every hit. docs/photons.md says which one to use.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields, replace

import numpy as np

from .post import _above, _limit, _parts, _refuse, deposits
from .scene import Scene

E_MIN = 10.0       # [eV] threshold in common use for photon-stimulated desorption


@dataclass
class Faces:
    """The lit triangles (or faces of plates). Rates [1/s], shape (n_e_min, n)."""

    object: np.ndarray         # object of the scene
    triangle: np.ndarray       # its triangle; plates: 0, 1 faces, 2 walls of the holes
    tag: np.ndarray            # index into PhotonFlux.tags
    area: np.ndarray           # [m^2]
    absorbed: np.ndarray
    absorbed_error: np.ndarray
    arriving: np.ndarray
    arriving_error: np.ndarray


@dataclass
class PhotonFlux:
    """Photons on the wall above the energies e_min. Rates in 1/s at the beam
    current ``current``, shape (n_e_min, n_bins); errors: statistical, of the
    reflected light only."""

    e_min: np.ndarray          # [eV]
    current: float             # [A]
    s_edges: np.ndarray        # [m]
    absorbed: np.ndarray
    absorbed_error: np.ndarray
    arriving: np.ndarray
    arriving_error: np.ndarray
    total: np.ndarray          # absorbed on the whole wall, also outside s_edges
    tags: list                 # names of the surface tags
    faces: Faces = None

    def index(self, e_min=None) -> int:
        """Row of a threshold (None: the only one)."""
        if e_min is None:
            if len(self.e_min) != 1:
                raise ValueError(f"choose e_min from {self.e_min.tolist()}")
            return 0
        i = np.nonzero(np.isclose(self.e_min, e_min, rtol=1e-9, atol=1e-12))[0]
        if len(i) == 0:
            raise ValueError(f"{e_min} eV is not one of the thresholds {self.e_min.tolist()}")
        return int(i[0])

    def per_length(self, e_min=None, count="absorbed"):
        """Photon rate per length [1/s/m] in the bins of s."""
        return getattr(self, count)[self.index(e_min)] / np.diff(self.s_edges)

    def per_area(self, e_min=None, count="absorbed"):
        """Photon rate per area [1/s/m^2] of the lit triangles."""
        if self.faces is None:
            raise ValueError("photon_flux(..., faces=True) is needed for this")
        return getattr(self.faces, count)[self.index(e_min)] / self.faces.area

    def per_tag(self, e_min=None, count="absorbed") -> dict:
        """Photon rate [1/s] per surface tag."""
        if self.faces is None:
            raise ValueError("photon_flux(..., faces=True) is needed for this")
        n = np.bincount(self.faces.tag, weights=getattr(self.faces, count)[self.index(e_min)],
                        minlength=len(self.tags))
        return dict(zip(self.tags, n.tolist()))

    def dose(self, e_min=None, ampere_hours=1.0, count="absorbed", per="length"):
        """Photons per metre (per="length") or per square metre of the lit
        triangles (per="area") after a beam dose [A h]. The rates are
        proportional to the current."""
        if per not in ("length", "area"):
            raise ValueError(f"per must be length or area, not {per!r}")
        rate = (self.per_length if per == "length" else self.per_area)(e_min, count)
        return rate / self.current * ampere_hours * 3600.0

    def at_current(self, current: float) -> "PhotonFlux":
        """The same light at another beam current [A]."""
        k = current / self.current
        names = ("absorbed", "absorbed_error", "arriving", "arriving_error")
        q = self.faces
        if q is not None:
            q = replace(q, **{n: k * getattr(q, n) for n in names})
        return replace(self, current=current, total=k * self.total, faces=q,
                       **{n: k * getattr(self, n) for n in names})

    def save(self, path):
        """All of it in one .npz file (``PhotonFlux.load`` reads it)."""
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "faces"}
        d["tags"] = np.array(self.tags, dtype=str)
        if self.faces is not None:
            d.update({"faces_" + f.name: getattr(self.faces, f.name) for f in fields(Faces)})
        with open(path, "wb") as f:
            np.savez_compressed(f, **d)

    @classmethod
    def load(cls, path) -> "PhotonFlux":
        """Read a file written by ``save``."""
        with np.load(path, allow_pickle=False) as d:
            q = Faces(**{f.name: d["faces_" + f.name] for f in fields(Faces)}) \
                if "faces_area" in d else None
            kw = {f.name: d[f.name] for f in fields(cls) if f.name != "faces"}
        kw["current"], kw["tags"] = float(kw["current"]), kw["tags"].tolist()
        return cls(**kw, faces=q)

    def write_csv(self, path):
        """The rates per length [1/s/m]: a row per bin of s, four columns per
        threshold."""
        names = ("absorbed", "absorbed_error", "arriving", "arriving_error")
        ds = np.diff(self.s_edges)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["s0", "s1"] + [f"{n}_{e:g}eV" for e in self.e_min for n in names])
            cols = [getattr(self, n)[i] / ds for i in range(len(self.e_min)) for n in names]
            w.writerows(zip(self.s_edges[:-1], self.s_edges[1:], *cols))


def photon_flux(light, scene: Scene, sources, table, s_edges, e_min=(E_MIN,),
                faces: bool = True) -> PhotonFlux:
    """Photons on the wall above the energies e_min [eV].

    light: result of ``direct_light`` (then everything is absorbed where it
    lands) or ``reflect_light`` on this scene, with its sources and element
    table; when its own e_min was given, no threshold here can be below it.
    s_edges: bins along the chamber [m]. faces: also per triangle."""
    e_min = np.atleast_1d(np.asarray(e_min, dtype=float))
    if np.any(e_min < _limit(light, "absorbed")):
        _refuse(_limit(light, "absorbed"))
    s_edges = np.asarray(s_edges, dtype=float)
    if len(s_edges) < 2 or np.any(np.diff(s_edges) <= 0):
        raise ValueError("s_edges must increase")
    d = deposits(light, scene, sources, table)
    names = list(scene.tags)
    n_e, n_s = len(e_min), len(s_edges) - 1
    if faces:
        m = int(d.triangle.max(initial=0)) + 1
        key, cell = np.unique(d.object.astype(np.int64) * m + d.triangle, return_inverse=True)
        obj, tri = key // m, key % m
        tag = np.zeros(len(key), dtype=np.int64)
        tag[cell] = d.tag
        area = np.empty(len(key))
        for o in np.unique(obj):
            area[obj == o] = scene.areas(int(o))[tri[obj == o]]
    out, face, total = {}, {}, np.zeros(n_e)
    for kind in ("absorbed", "arriving"):
        out[kind], out[kind + "_error"] = np.zeros((2, n_e, n_s))
        if faces:
            face[kind], face[kind + "_error"] = np.zeros((2, n_e, len(area)))
        for i, e in enumerate(e_min):
            # the hits are the same for every kind and energy, only their weights differ
            n = np.concatenate([_above(light, q, kind, e)[1] for q in _parts(light, kind)])
            q = replace(d, photons=n)
            out[kind][i], out[kind + "_error"][i] = q.histogram(q.s, s_edges, "photons")
            if kind == "absorbed":
                total[i] = n.sum()
            if faces:
                face[kind][i], face[kind + "_error"][i] = q._sum(cell, len(area), n)
    lit = Faces(obj, tri, tag, area, **face) if faces else None
    incident = light.incident if hasattr(light, "first") else light
    return PhotonFlux(e_min, float(incident.current), s_edges, total=total, tags=names,
                      faces=lit, **out)
