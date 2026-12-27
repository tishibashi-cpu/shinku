"""Gas from the wall: photon-stimulated and thermal desorption."""

from __future__ import annotations

import numpy as np

from ..constants import K_BOLTZMANN
from ..kosen.flux import E_MIN
from ..kosen.post import deposits
from .patches import Patches


def photons_on(patches: Patches, light, sources, table, e_min: float = E_MIN):
    """Absorbed photons [1/s] above e_min [eV] on every patch, from the result of
    ``direct_light`` or ``reflect_light`` on the same scene (parts added to it
    after the light was computed, such as closed ends, stay dark). Light that lands
    outside the range of ``s_edges`` is left out."""
    p = patches
    d = deposits(light, p.scene, sources, table, "absorbed", e_min)
    s = np.asarray(d.s, dtype=float)
    lo, hi = p.s_edges[[0, -1]]
    ok = (s >= lo) & (s <= hi) & (d.photons > 0)
    i = p.find_s(p.offset[d.object[ok]] + d.triangle[ok], s[ok])
    if np.any(i < 0):
        raise ValueError("light on a triangle without a patch: is it the same scene?")
    return np.bincount(i, weights=d.photons[ok], minlength=len(p))


def dose(patches: Patches, photons, seconds, width=None):
    """Photons per metre [1/m] on every patch after a time at this rate.

    Yields are measured on pieces of chamber and given against photons per metre
    of the chamber. width=None: all photons in the cell of s, over its length, as
    in those measurements. width [m]: photons per area of the patch times this
    width, for walls where a narrow part takes most of the light."""
    p = patches
    photons = np.asarray(photons, dtype=float)
    if width is None:
        n = np.bincount(p.piece, weights=photons)[p.piece]
        return n / np.diff(p.s_edges)[p.cell] * seconds
    return photons / p.area * width * seconds


def psd(patches: Patches, photons, yields, ampere_hours, current, width=None) -> dict:
    """Photon-stimulated desorption, {gas: molecules/s per patch}.

    photons: from ``photons_on``, at the beam current [A]. ampere_hours: beam dose
    before [A h]. yields: {gas: Yield}, or {tag: {gas: Yield}} with "default" for
    other surfaces (``shinku.kiryu.gas.YIELDS`` has some materials)."""
    p = patches
    photons = np.asarray(photons, dtype=float)
    d = dose(p, photons, ampere_hours * 3600.0 / current, width)
    by_tag = any(isinstance(v, dict) for v in yields.values())
    names = {i: t for t, i in p.scene.tags.items()}
    gases = {g for v in yields.values() for g in v} if by_tag else set(yields)
    out = {g: np.zeros(len(p)) for g in sorted(gases)}
    for i in np.unique(p.patch_tag):
        m = p.patch_tag == i
        if not by_tag:
            use = yields
        elif names[i] in yields or "default" in yields:
            use = yields.get(names[i], yields.get("default"))
        elif np.any(photons[m] > 0):
            raise KeyError(f"no yields for the surface {names[i]!r}")
        else:
            continue
        for g, y in use.items():
            out[g][m] = photons[m] * y(d[m])
    return out


def outgassing(exchange, rate, temperature=293.15):
    """Thermal outgassing, molecules/s per patch. rate: [Pa m^3 / (s m^2)]
    (1 mbar l/(s cm^2) = 1000 Pa m^3/(s m^2)); a number or one value per patch."""
    return np.asarray(rate, dtype=float) * exchange.area / (K_BOLTZMANN * temperature)
