"""Tutorial, part 5: beam lifetime (docs/tutorials/lifetime.md). About a minute.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 part5_lifetime.py [folder of the figures]
"""

import sys
from pathlib import Path

import numpy as np

import shinku
from shinku.constants import AVOGADRO, C_LIGHT, K_BOLTZMANN, R_E

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

# the pressure of part 4, with fewer rays
ring = shinku.load(here / "pressure.toml").changed(pressure={"rays": 256}).run(progress=False)

case = shinku.load({
    "title": "Tutorial ring",
    "lattice": {"file": "ring.sad", "line": "RING"},
    "aperture": {"wall": "wall.wall3d"},
    "beam": {"current": 0.5},
    "touschek": {"bunches": 240, "emittance_y": 1.2e-9},
    "pressure": [{"name": "ring", "file": ring.cases[1].orbit, "period": 9.0}],
}, folder=here)
r = case.run()
print(r.report())
r.plot("ring")[0].figure.savefig(out / "lifetime_ring.png", dpi=130)

# by hand, for CO: bremsstrahlung above the momentum acceptance, and scattering on the nuclei
o, co = r.ring.optics, r.by("process", gas="CO")
pressure = ring.cases[1].orbit.average()["CO"]
n = pressure / (K_BOLTZMANN * 293.15)                       # molecules per m^3
x0 = 1 / (12.011 / 28.010 / 42.70 + 15.999 / 28.010 / 34.24)        # radiation length [g/cm^2]
brems = (4 / 3 * np.log(1 / r.ring.acceptance.mean()) - 5 / 6) * 28.010 / (AVOGADRO * x0) * 1e-4
# only the vertical aperture, the tighter one
nuclei = 2 * np.pi * R_E**2 * (6**2 + 8**2) * o.average(o.beta[:, 1]) / (
    o.gamma**2 * r.ring.aperture.two_j[1])
print("\nCO alone, by hand and from Kagero")
for name, sigma, rate in (("bremsstrahlung", brems, co["bremsstrahlung"]),
                          ("nuclei", nuclei, co["nuclei"])):
    print(f"{name:18} {1 / (C_LIGHT * n * sigma) / 3600:6.1f} h {1 / rate / 3600:6.1f} h")

case["beam"]["measured_lifetime"] = 5 * 3600
text = case.run(progress=False).report()
print("\n" + text[text.index("measured"):text.index("process  ")].rstrip())
del case["beam"]["measured_lifetime"]

print("\n  A h   mean pressure [Pa]   gas [h]   Touschek [h]   together [h]")
for c in ring.cases:
    case["pressure"][0]["file"] = c.orbit
    q = case.run(progress=False)
    print(f"{c.ampere_hours:5g} {c.orbit.average()['total']:15.2e} {q.lifetime / 3600:13.2f} "
          f"{q.ring.touschek.lifetime / 3600:12.2f} {q.total / 3600:14.2f}")

print("\nafter 100 A h, a vertical collimator at s = 24 m")
case["pressure"][0]["file"] = ring.cases[1].orbit
for gap in (None, 10e-3, 5e-3, 3e-3):
    if gap:
        case["collimator"] = [{"name": "V", "s": 24.0, "y": [-gap, gap]}]
    q = case.run(progress=False)
    print(f"{'none' if gap is None else f'+-{1e3 * gap:g} mm':8} 2 Jy {q.ring.aperture.two_j[1]:.2e} m"
          f"   gas {q.lifetime / 3600:5.2f} h   together {q.total / 3600:5.2f} h")
