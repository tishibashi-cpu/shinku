"""Less noise in the shadow of a mask: importance sampling of the reflected light (docs/research.md).
About a minute.

    SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/research/importance.py [folder of the figure]

The ring, the chamber and the shadow behind the mask are those of the tutorial, part 3.
"""

import sys
import time
from pathlib import Path

import numpy as np

import shinku
from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.plots import INK, SERIES, new_axes, style
from shinku.kosen.reflect import Surface, importance_from

tutorial = Path(__file__).parents[1] / "tutorial"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
out.mkdir(exist_ok=True)

ring = shinku.Lattice(tutorial / "ring.sad", "RING")
direct = ring.light(tutorial / "wall.wall3d", (18, 32), current=0.5, upstream=12, size="none",
                    h_res=0.01, n_number=24)
copper = Reflectivity.from_layers(Layer("Cu", 8.96))
surface = Surface(copper, sigma=0.4e-6, corr=20e-6)
shadow = (22.11, 22.30)


def s_of(light):
    """s [m] of the hits of a result of direct_light or reflect_light."""
    return direct.scene.interpolate("sxy", light.object, light.triangle, light.u, light.v)[:, 0]


# 1. a short run: which direct light sends power into the shadow?
s = s_of(direct.hits)
pilot = direct.reflected(surface, n_photons=20_000, seed=1000).result
target = (s_of(pilot) >= shadow[0]) & (s_of(pilot) <= shadow[1])
edges = np.arange(np.floor(s.min()), s.max() + 0.25, 0.25)
groups = np.digitize(s, edges)
importance = importance_from(pilot, target, groups)

# 2. the same number of macro-photons without and with it, several seeds
runs = {}
for name, w in (("without", None), ("with importance", importance)):
    t = time.time()
    v = np.array([direct.reflected(surface, n_photons=10_000, seed=k, importance=w).deposits
                  .between(*shadow).total() for k in range(1, 9)])
    runs[name] = v
    print(f"{name:16} {v[:, 0].mean():6.2f} +- {v[:, 0].std(ddof=1) / len(v)**0.5:.2f} W, "
          f"one run +- {v[:, 0].std(ddof=1):.2f} W (its own estimate {v[:, 1].mean():.2f}), "
          f"{(time.time() - t) / len(v):.2f} s for each run")

# 3. where the light comes from
fig = new_axes(size=(8.0, 3.2))
i = np.argsort(s)
fig.step(s[i], importance[i], color=SERIES[0], lw=1.6)
fig.axvspan(*shadow, color=SERIES[1], alpha=0.4, lw=0)
fig.annotate("shadow", (shadow[1], 0.9), (4, 0), textcoords="offset points", color=INK)
fig.set_ylim(0, 1.05)
style(fig, "s of the first hit [m]", "importance")
fig.figure.savefig(out / "importance.png", dpi=130)
