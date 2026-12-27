"""From the lattice to the beam lifetime in one script: how the lifetime of an invented ring grows
while the light cleans the chamber.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/python/conditioning.py [output directory]

Takes about a minute. The same lines work in a notebook, where the figures appear by themselves.
See docs/python.md.
"""

import sys
from pathlib import Path

import shinku

here = Path(__file__).parents[1]
out = Path(sys.argv[1] if len(sys.argv) > 1 else "conditioning")
out.mkdir(exist_ok=True)

# the ring
lattice = shinku.Lattice(here / "toy_ring/toy_ring.sad", line="RING")
print(lattice.report())
beta, dispersion = lattice.plot("optics", s_range=(0, 48))
beta.figure.savefig(out / "optics.png", dpi=150)

# light, gas and pressure in one bend and the straight after it, at three beam doses
case = shinku.load(here / "run/ring.toml")
case["dose"]["ampere_hours"] = [100, 1000, 10000]
case["light"]["photons"] = 50_000
ring = case.run()
ring.plot("power").figure.savefig(out / "power.png", dpi=150)

# the lifetime, with this pressure there and its mean in the rest of the ring
lifetime = shinku.load({
    "title": "Invented ring",
    "lattice": {"file": here / "toy_ring/toy_ring.sad", "line": "RING"},
    "aperture": {"two_jx": 2e-5, "two_jy": 1e-5, "momentum": 0.008},
    "beam": {"current": case["beam"]["current"]},
    "pressure": [{"name": "rest", "value": 1e-7}, {"name": "bend", "value": 1e-7}],
})
print("\n  A h   pressure [Pa]   lifetime [h]")
for c in ring.cases:
    mean = c.orbit.average()
    total = mean.pop("total")
    lifetime["pressure"] = [{"name": "rest", "value": total, "gases": mean},
                            {"name": "bend", "file": c.orbit}]
    r = lifetime.run(progress=False)            # optics and aperture: only the first time
    print(f"{c.ampere_hours:5g} {total:15.2e} {r.lifetime / 3600:14.1f}")
r.plot("shares").figure.savefig(out / "shares.png", dpi=150)
