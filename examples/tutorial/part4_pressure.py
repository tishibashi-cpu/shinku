"""Tutorial, part 4: gas and pressure (docs/tutorials/pressure.md). About a minute.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 part4_pressure.py [folder of the figures]
"""

import sys
from pathlib import Path

import shinku
from shinku.constants import K_BOLTZMANN
from shinku.kiryu.chamber import racetrack
from shinku.kiryu.conductance import duct
from shinku.kiryu.gas import YIELDS
from shinku.kiryu.plots import plot_pressure

here = Path(__file__).parent
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

case = shinku.load(here / "pressure.toml")
r = case.run()
print(r.report())
ax = plot_pressure({f"after {c.ampere_hours:g} A h": (c.orbit.s, c.orbit.total) for c in r.cases},
                   xlabel="s [m]")
ax.figure.savefig(out / "pressure_dose.png", dpi=130)
r.plot("pressure_100Ah").figure.savefig(out / "pressure_gases.png", dpi=130)

# by hand: the gas that the light frees after 100 A h, as if it were spread evenly
lo, hi = case["wall"]["range"]
photons = r.light[(r.light.s >= lo) & (r.light.s < hi)].total("photons")[0]     # [1/s]
dose = photons / (hi - lo) * 100 * 3600 / case["beam"]["current"]               # [1/m]
print(f"\nby hand: {dose:.2e} photons/m in 100 A h")
for gas, law in YIELDS["copper"].items():
    if gas in r.cases[1].gas:
        q = law(dose) * photons * K_BOLTZMANN * 293.15
        print(f"{gas:3} {law(dose):.2e} molecules per photon, {q:.2e} Pa m^3/s; "
              f"Kiryu {r.cases[1].by_source[gas]['light on the wall']:.2e}")

# by hand: gas spread evenly, a pump every 4.5 m
c, length = r.cases[1], 4.5
print("\nthe pressure by hand: evenly spread gas, a pump every 4.5 m")
for gas, speed in case["pump"][0]["speed"].items():
    load = sum(c.gas[gas]) / (2 * length)                       # [Pa m^3/s per m]
    pipe = duct(racetrack(0.090, 0.050), gas)                   # conductance times length [m^4/s]
    at_pump, rise = load * length / speed, load * length**2 / (12 * pipe)
    print(f"{gas:3} {load:.2e} Pa m^2/s, pipe {pipe:.4f} m^4/s: {at_pump:.2e} at the pump + "
          f"{rise:.2e} on average between them = {at_pump + rise:.2e} Pa; "
          f"Kiryu {c.orbit.average()[gas]:.2e} Pa")

print("\nmean pressure on the beam after 100 A h against the length of the cells")
for cell in (0.2, 0.1, 0.05, 0.025):
    q = case.changed(pressure={"cell": cell, "rays": 256}, dose={"ampere_hours": 100}).run(
        progress=False)
    print(f"{cell:5g} m: " + ", ".join(f"{k} {v:.3e} Pa" for k, v in
                                       q.cases[0].orbit.average().items()))
