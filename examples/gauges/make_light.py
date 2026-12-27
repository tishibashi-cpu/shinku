"""Photons absorbed along the invented test ring, for factor.toml (1 A, above 10 eV, about a minute).

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/gauges/make_light.py
"""

from pathlib import Path

import numpy as np

from shinku.kosen.direct import direct_light
from shinku.kosen.flux import photon_flux
from shinku.kosen.sources import build_sources
from shinku.kosen.wall3d import Wall3D
from shinku.sad.export import export_lattice

here = Path(__file__).parent
table = export_lattice((here.parent / "test_ring/test_ring.sad").read_text(), use="RING")
sources, _ = build_sources(table)
scene = Wall3D.read(here.parent / "lifetime/wall.wall3d").to_scene(table, n_theta=120, tol_shape=1e-3)
light = direct_light(sources, table, scene, current=1.0)
edges = np.linspace(0, 384.0, 769)
flux = photon_flux(light, scene, sources, table, edges, e_min=(10.0,), faces=False)
np.savetxt(here / "light.csv", np.c_[0.5 * (edges[1:] + edges[:-1]), flux.per_length()], delimiter=",",
           fmt=("%.2f", "%.4e"), comments="", header="s_m,photons_absorbed_per_s_m")
