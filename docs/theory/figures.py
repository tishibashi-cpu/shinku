"""Figures of the theory pages. A few seconds: python3 docs/theory/figures.py

The scattering factors of copper are downloaded from CXRO (LBNL) at the first use.
"""

import warnings
from pathlib import Path

import numpy as np

from shinku.kagero.scatter import bremsstrahlung
from shinku.kiryu.conductance import tube_transmission
from shinku.kosen.facets import FacetReflectivity
from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.plots import SERIES, new_axes, style
from shinku.kosen.roughness import roughness_g
from shinku.kosen.spectrum import energy_scale, fraction_above, number_pdf, pi_fraction, power_pdf
from shinku.kosen.water import water_film

out = Path(__file__).parent / "img"
out.mkdir(exist_ok=True)
SIZE = (6.5, 3.6)


def save(ax, name, x, y, legend=True):
    if legend:
        ax.legend(frameon=False, fontsize=9)
    style(ax, x, y).figure.savefig(out / name, dpi=130, bbox_inches="tight")


# ---- radiation: spectrum from the angles, and the angles
x = np.sinh(np.linspace(-6, 6, 2001))
dx = np.gradient(x)
u = np.geomspace(1e-4, 12, 400)                     # E / Ec
above = {}
for kind, pdf in (("power", power_pdf), ("number", number_pdf)):
    w = pdf(x) * dx
    total = 0
    for pol in ("sigma", "pi"):
        part = pi_fraction(x, kind) if pol == "pi" else 1 - pi_fraction(x, kind)
        xi = u[:, None] / energy_scale(1.0, x)
        total = total + (fraction_above(xi, kind, pol) * part * w).sum(axis=1)
    above[kind] = total
p, n = (np.interp(0.0, np.log(u), above[k]) for k in ("power", "number"))
print(f"above the critical energy: {100 * p:.1f} % of the power, {100 * n:.1f} % of the photons")
ax = new_axes(None, SIZE)
for k, (kind, name) in enumerate((("power", "power"), ("number", "photons"))):
    ax.plot(u, -np.gradient(above[kind], np.log(u)), color=SERIES[k], lw=1.8, label=name)
ax.set_xscale("log")
save(ax, "spectrum.png", "$E/E_c$", "share per unit of ln $E$")

ax = new_axes(None, SIZE)
v = np.linspace(-3, 3, 400)
for k, (pdf, name) in enumerate(((power_pdf, "power"), (number_pdf, "photons"))):
    ax.plot(v, pdf(v), color=SERIES[k], lw=1.8, label=name)
save(ax, "opening.png", r"$X = \gamma\psi$", "share per unit of $X$")
print(f"rms of X for the power: {np.sqrt((power_pdf(x) * x**2 * dx).sum()):.3f}")

# ---- reflection
copper = Reflectivity.from_layers(Layer("Cu", 8.96))
angle = np.geomspace(1e-3, 0.3, 200)
ax = new_axes(None, SIZE)
for k, e in enumerate((30.0, 100.0, 1000.0)):
    ax.plot(1e3 * angle, np.exp(-roughness_g(np.full(200, e), np.sin(angle), 0.4e-6)),
            color=SERIES[k], lw=1.8, label=f"{e:g} eV")
ax.set_xscale("log")
save(ax, "specular.png", "grazing angle [mrad]", "specular part $e^{-g}$")

facet = FacetReflectivity(copper, 0.4e-6, 20e-6)
ax = new_axes(None, SIZE)
for k, e in enumerate((100.0, 1000.0)):
    ax.plot(1e3 * angle, copper(np.full(200, e), angle), color=SERIES[k], lw=1.8,
            label=f"{e:g} eV, smooth and Kirchhoff")
    ax.plot(1e3 * angle, facet(np.full(200, e), angle), color=SERIES[k], lw=1.8, ls="--",
            label=f"{e:g} eV, facets")
ax.set_xscale("log")
save(ax, "facets.png", "grazing angle [mrad]", "reflectivity of copper")

# ---- flow
ratio = np.geomspace(0.05, 100, 200)
ax = new_axes(None, SIZE)
ax.plot(ratio, [tube_transmission(r, 1) for r in ratio], color=SERIES[0], lw=1.8, label="tube")
ax.plot(ratio[ratio > 1.4], 4 / (3 * ratio[ratio > 1.4]), color=SERIES[1], lw=1.4, ls="--",
        label="long tube, $4d/3l$")
ax.set_xscale("log")
ax.set_yscale("log")
save(ax, "transmission.png", "length / diameter", "part that gets through")
print("transmission of tubes: " + ", ".join(f"l/d {r:g}: {tube_transmission(r, 1):.3f} "
                                            f"({4 / (3 * r):.3f})" for r in (1, 10, 100)))

# ---- heat
ax = new_axes(None, SIZE)
flow = np.geomspace(1.5, 30, 60)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for k, d in enumerate((8e-3, 12e-3)):
        f = [water_film(q, d) for q in flow]
        ax.plot([w.velocity for w in f if w.reynolds > 3000],
                [w.h / 1e3 for w in f if w.reynolds > 3000], color=SERIES[k], lw=1.8,
                label=f"round channel, {1e3 * d:g} mm")
ax.set_xlim(0, 5)
ax.set_ylim(0, 25)
save(ax, "film.png", "velocity of the water [m/s]", "h [kW/m$^2$/K]")

# ---- lifetime: cross sections
ax = new_axes(None, SIZE)
d = np.geomspace(1e-3, 0.05, 100)
for k, g in enumerate(("H2", "CO", "CO2")):
    ax.plot(100 * d, 1e28 * bremsstrahlung(d, g), color=SERIES[k], lw=1.8, label=g)
ax.set_xscale("log")
ax.set_yscale("log")
save(ax, "bremsstrahlung.png", "momentum acceptance [%]", "cross section [barn/molecule]")
print("bremsstrahlung above 1 %: " + ", ".join(
    f"{g} {1e28 * float(bremsstrahlung(0.01, g)):.2f} barn" for g in ("H2", "CO", "CO2")))
