"""Light on the chamber of a small invented ring: tables and figures.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/plots/ring_plots.py [output directory]

Takes about a minute. See docs/post.md.
"""

import sys
from pathlib import Path

import numpy as np

from shinku.kosen.builder import WallBuilder, circle, cut, racetrack
from shinku.kosen.direct import direct_light
from shinku.kosen.flux import photon_flux
from shinku.kosen.joints import joint_report, scan_joints
from shinku.kosen.optics import Reflectivity
from shinku.kosen.plots import (
    plot_3d,
    plot_around,
    plot_origins,
    plot_plan,
    plot_profile,
    plot_radii,
    plot_source_map,
    plot_spectrum,
    plot_unrolled,
)
from shinku.kosen.post import deposits, energy_spectrum, write_table
from shinku.kosen.reflect import Surface, reflect_light
from shinku.kosen.sources import build_sources
from shinku.sad.export import export_lattice

lattice = Path(__file__).parents[1] / "test_ring/test_ring.sad"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "ring_plots")
out.mkdir(exist_ok=True)

table = export_lattice(lattice.read_text(), use="RING")
sources, _ = build_sources(table)
pipe = racetrack(0.045, 0.025)
w = WallBuilder("-y").pipe(0, 10, pipe).taper(10, 10.5, pipe, circle(0.03))
w.pipe(10.5, 40, circle(0.03))
w.modify(8.0, 8.05, lambda q: cut(q, x_max=0.030), ramp=(0.3, 0.05))       # a mask
for s in (6.0, 9.0, 12.0, 15.0):
    w.joint(s, f"flange {s:g}")
wall = w.build()
scene = wall.to_scene(table)

light = direct_light(sources, table, scene, current=0.1, select=sources.s < 15, h_res=2e-3)

# an invented reflectivity: 1 at angle 0, falling with energy times angle
energy, angle = np.geomspace(1, 1e5, 60), np.geomspace(1e-4, np.pi / 2, 60)
r = 0.95 / (1 + (energy[:, None] * angle / 40.0) ** 4)
result = reflect_light(light, scene, Surface(Reflectivity(energy, angle, r), 2e-7, 5.5e-6),
                       n_photons=100_000)

cases = {"direct": deposits(result, scene, sources, table, "direct"),
         "absorbed": deposits(result, scene, sources, table),
         "after reflection": deposits(result, scene, sources, table, "reflected")}
d = cases["absorbed"]
part = (d.s > 0) & (d.s < 16)
edges = np.arange(0, 16.01, 0.1)

figures = {
    "profile": plot_profile(cases, edges),
    "photons": plot_profile({f"above {e} eV": deposits(result, scene, sources, table, e_min=e)
                             for e in (0, 10, 1000)}, edges, weight="photons"),
    "radii": plot_radii(scene, table, edges, up="-y"),
    "unrolled": plot_unrolled(d, edges, np.arange(-180, 181, 4), scene=scene, up="-y"),
    "around_mask": plot_around(d[(d.s > 7.7) & (d.s < 8.05)], up="-y"),
    "spectrum": plot_spectrum({k: energy_spectrum(result, k) for k in
                               ("direct", "absorbed", "reflected")}),
    "origins": plot_origins(d[part].by_element("element")),
    "fields": plot_origins(d[part].by_element("field")),
    "source_map": plot_source_map(d, edges, edges),
    "plan": plot_plan(sources, table, scene, (0, 12), rays=cases["direct"]),
    "3d": plot_3d(scene, table, (5, 12), d, up="-y"),
}
for name, ax in figures.items():
    ax.figure.savefig(out / f"{name}.png", dpi=150)
write_table(out / "origins.csv", d[part].by_element("element"))

photon_flux(result, scene, sources, table, edges).write_csv(out / "photons.csv")

for row in d[part].by_element("name")[:5]:
    print(f"{row.name:<8} {row.power:9.2f} W")
print(joint_report(scan_joints(sources, table, scene, wall.joints, current=0.1,
                               select=sources.s < 15)))
