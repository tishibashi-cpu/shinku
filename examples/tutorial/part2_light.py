"""Tutorial, part 2: light on the wall (docs/tutorials/light.md). Half a minute.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 part2_light.py [folder of the figures]
"""

import sys
from pathlib import Path

import numpy as np

import shinku
from shinku.constants import ALPHA, E_CHARGE, HBARC, MC2, R_E
from shinku.kosen.joints import joint_report
from shinku.kosen.plots import plot_across, plot_plan, plot_profile
from shinku.kosen.spectrum import power_pdf

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)
CURRENT = 0.5                                       # [A]


def by_hand():
    gamma = 3e9 / MC2
    rho = 2.5 / 0.1308996939
    rate = CURRENT / E_CHARGE                       # electrons per second
    critical = 1.5 * HBARC * gamma**3 / rho
    loss = 4 * np.pi / 3 * R_E * MC2 * gamma**4 / rho
    photons = 5 / (2 * np.sqrt(3)) * ALPHA * gamma / rho * rate
    angle = np.arccos(rho / (rho + 0.045))          # at which the light meets the wall
    print(f"radius {rho:.2f} m, gamma {gamma:.0f}, 1/gamma {1e6 / gamma:.0f} urad")
    print(f"critical energy       {critical:8.0f} eV")
    print(f"energy loss per turn  {loss / 1e3:8.1f} keV, power {loss * CURRENT / 1e3:.1f} kW")
    print(f"in the bends          {loss * CURRENT / (2 * np.pi * rho):8.0f} W/m, "
          f"{photons:.2e} photons/s/m")
    far = rho * np.tan(angle)
    x = np.linspace(-50, 50, 200001)                # gamma times the angle out of the plane
    rms = np.sqrt(np.average(x**2, weights=power_pdf(x)))
    print(f"distance to the wall  {far:8.2f} m, angle there {1e3 * angle:.0f} mrad")
    print(f"rms height there      {1e3 * rms * far / gamma:8.3f} mm")


print("---- by hand")
by_hand()

print("---- Kosen")
ring = shinku.Lattice(here / "ring.sad", "RING")
print(f"energy loss per turn  {ring.sources.energy_loss() / 1e3:.1f} keV")
# the third cell: light from both cells before
cell = dict(s_range=(18, 27), upstream=18, current=CURRENT)
light = ring.light(here / "wall.wall3d", size="none", **cell)
print(light.report())
print(f"1/24 of the ring      {ring.sources.energy_loss() * CURRENT / 24:.0f} W")
d = light.deposits
bend = d.between(21, 21.6)                          # the part of the bend with even light
print(f"in the bend           {bend.power.sum() / 0.6:.0f} W/m, "
      f"{bend.photons.sum() / 0.6:.2e} photons/s/m")

# 1. seen from above, and along the chamber with and without the mask
plot_plan(light.sources, light.table, light.scene, (18, 22.5), rays=d.between(18, 22.5)
          ).figure.savefig(out / "light_plan.png", dpi=130)
plain = ring.light(here / "plain.wall3d", size="none", **cell).deposits
ax = plot_profile({"plain pipe": plain, "with masks": d}, light.edges)
ax.figure.savefig(out / "light_profile.png", dpi=130)
print(f"in the shadow, 22.11 to 22.30 m: {d.between(22.11, 22.30).power.sum():.3g} W, "
      f"without the mask {plain.between(22.11, 22.30).power.sum():.0f} W")

# 2. the height of the light, without and with the size of the beam
BEAM = {"emit_y": 1.2e-9}
near = dict(s_range=(21, 21.6), upstream=1.8, current=CURRENT, n_number=8, h_res=0.01)
rows = {"orbit only": ring.light(here / "wall.wall3d", size="none", n_power=400, **near),
        "with beam size": ring.light(here / "wall.wall3d", size=BEAM, n_power=200, **near)}
rows = {name: q.deposits for name, q in rows.items()}
bins = np.linspace(-1.5e-3, 1.5e-3, 61)
for name, q in rows.items():
    density = q.histogram(q.y, bins)[0] / 0.6 / np.diff(bins) * 1e-6
    print(f"height, {name}: rms {1e3 * np.sqrt(np.average(q.y**2, weights=q.power)):.3f} mm, "
          f"highest density {density.max():.2f} W/mm^2")
plot_across(rows, bins, length=0.6).figure.savefig(out / "light_height.png", dpi=130)

# 3. a gasket that stands out at the flanges, with and without the masks
for name, file in (("plain pipe", "plain.wall3d"), ("with masks", "wall.wall3d")):
    q = ring.light(here / file, size=BEAM, h_res=0.01, beam_rays=1, **cell)
    print(f"\n{name}\n{joint_report(q.joints())}")
