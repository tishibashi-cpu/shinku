"""SuperKEKB LER: what does a residual gas analyser (RGA) say about the gas from the walls?
(docs/results/superkekb.md) A second, no SAD.

    python3 examples/superkekb/rga.py

Partial pressures per ampere in the straight section D02 in spring 2019, and the gauge D02_L22 near by.
Unknown: how much of each gas the walls give off, and how fast the pumps are.
"""

from pathlib import Path

import numpy as np

from shinku.kiryu.chamber import racetrack
from shinku.kiryu.conductance import duct
from shinku.kiryu.factor import SENSITIVITY
from shinku.kiryu.line import Line
from shinku.research.vacuum import Gas, Observation, reconstruct

data = np.genfromtxt(Path(__file__).parent / "data/ler_rga.csv", delimiter=",", names=True,
                     dtype=None, encoding=None, skip_header=2)
days = data[data["dose_Ah"] < 1600]                         # until June 2019
GASES = {"H2": "m2", "CO": "m28", "CO2": "m44", "CH4": "m16"}      # 28 may hold some N2, 16 some CO, O
h2 = np.median(days["m2"])
rga = {"H2": h2}
for g in ("CO", "CO2", "CH4"):
    r = np.percentile(days[GASES[g]] / days["m2"], [50, 16, 84])
    rga[g] = h2 * r[0]
    print(f"{g}/H2, partial pressures: {r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f}), {len(days)} days")
seen = sum(SENSITIVITY[g] * rga[g] for g in GASES)
GAUGE = 4.9e-8                                              # D02_L22, fall at beam aborts, same months
print(f"a gauge would show {seen:.1e} Pa/A for these pressures; the gauge near by: {GAUGE:.1e} Pa/A")

# Beam pipe of copper, 40 m, all of it alike: getter strips along 80 % of the length, an ion pump
# every 10 m. Speeds behind the screens, assumed: strips calculated and brought to the speed measured
# for N2 (Y. Suetsugu et al., 2016), ion pumps estimated. Getters do not pump methane.
STRIP = {"H2": 0.27, "CO": 0.163, "CO2": 0.13, "CH4": 0.0}  # [m^3/s per m of strip]
ION = {"H2": 0.10, "CO": 0.05, "CO2": 0.05, "CH4": 0.05}    # [m^3/s]
names = [f"{g} from the wall" for g in GASES] + ["speed of the strips", "speed of the ion pumps"]
GUESS = 1e-9                                                # unit of the gas loads [Pa m^3/s/m/A]


def gas(g):
    line = Line(np.linspace(0, 40, 201), duct(racetrack(0.220, 0.090), g), ring=True)
    n = len(line.s)
    source, pump, response = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros((5, n))
    source[:, list(GASES).index(g)] = GUESS * line.length
    pump[:, 4] = 0.8 * STRIP[g] * line.length
    pump[:, 5] = sum(line._put(ION[g], s) for s in (5, 15, 25, 35))
    at = line._put(1.0, 15.0)                               # RGA and gauge: at an ion pump
    response[list(GASES).index(g)] = at
    response[4] = SENSITIVITY[g] * at
    return Gas(line, source, pump, response)


# errors: 10 % for the partial pressures, 20 % for the gauge
readings = np.r_[list(rga.values()), GAUGE]
error = np.r_[0.1 * readings[:4], 0.2 * GAUGE]
known = np.r_[np.full(4, 10.0), 1.0, 1.0], np.r_[np.full(4, np.inf), 0.5, 0.5]
fit = reconstruct([Observation([gas(g) for g in GASES], readings, error)], [10, 1, 1, 1, 1, 1],
                  prior=known[0], prior_error=known[1])
print(f"\n{'':26}{'value':>8}{'error':>8}   error from the readings alone")
for name, x, s, d in zip(names, fit.x, fit.std, fit.data_std):
    print(f"{name:26}{x:8.2g}{s:8.2g}   {'not determined' if np.isinf(d) else f'{d:.2f}'}")
print(f"{fit.data_rank} of {len(names)} combinations of the unknowns are determined by the readings")

print("\nwall, relative to H2 (error)")
rel = fit.x / fit.x[0]
for i, g in list(enumerate(GASES))[1:]:
    d = np.zeros(6)
    d[i], d[0] = 1 / fit.x[i], -1 / fit.x[0]
    print(f"{g:4} {rel[i]:.2g} +- {rel[i] * np.sqrt(d @ fit.covariance @ d):.1g}    "
          f"in the pressures: {readings[i] / readings[0]:.3f}")
