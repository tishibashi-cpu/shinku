"""A pipe with a pump on a branch: conductance of the branch, effective speed, pressures.

    python examples/chamber/branch.py [folder]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from shinku.kiryu import plots
from shinku.kiryu.chamber import Chamber
from shinku.kiryu.conductance import conductance, speed_at, tube
from shinku.kiryu.model import Model

out = Path(sys.argv[1] if len(sys.argv) > 1 else "branch")
out.mkdir(parents=True, exist_ok=True)
SPEED = {"H2": 0.06, "N2": 0.05}         # of the pump [m^3/s]

# the branch alone: from its mouth to the pump
b = Chamber().pipe("port", 0.06, 0.15, ends=("mouth", "pump"))
c = conductance(b, "mouth", "pump", list(SPEED))
s = speed_at(b, "mouth", speeds={"pump": SPEED}, gases=list(SPEED))
for g in SPEED:
    print(f"{g}: branch {1e3 * c.value[g]:.1f} l/s (formula {1e3 * tube(0.15, 0.06, g):.1f}), "
          f"pump {1e3 * SPEED[g]:.0f} l/s, at the mouth {1e3 * s.speed[g]:.1f} l/s")

# everything together
ch = Chamber().pipe("main", 0.10, 0.40, ends=("leak", "main"))
ch.pipe("port", 0.06, 0.20, start=(0, 0, 0.2), direction=(1, 0, 0), ends=(None, "pump"))
m = Model(ch, size=0.0125, n_rays=512)
m.pump("pump", "pump", speed=SPEED)
m.outgassing({"main": {"H2": 1e-8}}).leak("leak", {"N2": 1e-9}, tag="leak")
r = m.solve()
print(r.report())
r.write_html(out / "wall.html", "Pipe with a branch")
q = r.along((0, 0, 0.01), (0, 0, 0.39), 40)
plots.plot_pressure(q, log=False).figure.savefig(out / "axis.png", dpi=160)
plots.plot_wall(r).figure.savefig(out / "wall.png", dpi=160)
plots.plot_speeds({"pump": SPEED, "conductance": c, "at the mouth": s}).figure.savefig(
    out / "speeds.png", dpi=160)
