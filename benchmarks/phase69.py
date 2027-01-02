"""Run with PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from shinku.inputfile import read_toml
from shinku.kagero import touschek as T
from shinku.kiryu import factor
from shinku.kiryu.patches import Patches, exchange
from shinku.kosen.wall3d import Wall3D

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tests"))
from test_kiryu import Z, tube  # noqa: E402
from test_reflect import Surface, Wall, _constant, _hits, reflect_light  # noqa: E402
from test_touschek import smooth  # noqa: E402


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[2])
    opts = dict(workers=workers) if workers else {}
    stats = dict(workers=workers, omp=os.getenv("OMP_NUM_THREADS"))
    p = Patches(tube(1.), np.linspace(0, 1, 81), 4, axis=Z)

    def gas():
        e = exchange(p, 1024, batch=32768, **opts)
        return dict(G=e.G.toarray(), area=e.area, flight=e.flight, lost=e.lost)

    folder = root / 'examples/gauges'
    d = read_toml(folder / 'factor.toml')
    d['output'] = dict(samples=64, seed=123)
    d = factor.complete(d)

    def uncertainty():
        r = factor.run(d, folder, **opts)
        return dict(**r.varied, **{'fit_' + k: v for k, v in r.varied_fit.items()})

    b = T.beam(smooth(n=1024))
    delta = np.tile(np.linspace(.008, .03, 8), 6)
    particles = np.linspace(1e10, 2e10, len(delta))

    def scan():
        rates = (T.loss_rate_scan(b, delta, particles, **opts) if workers else
                 np.array([T.loss_rate(b, a, n) for a, n in zip(delta, particles)]))
        return dict(rates=rates)

    for key, fn in [('gas', gas), ('uncertainty', uncertainty), ('scan', scan), ('arc', arc(stats))]:
        times = []
        for i in range(4):
            start = time.perf_counter()
            data = fn()
            times.append(time.perf_counter() - start)
            if not i:
                first = data
            else:
                for k, v in data.items():
                    np.testing.assert_array_equal(v, first[k])
        np.savez(dest / key, **data)
        stats[key] = times
        print(key, times, flush=True)
        (dest / 'times.json').write_text(json.dumps(stats, indent=2))


def arc(stats):
    model = Wall3D.read(root / 'examples/superkekb/sler_1802_60_1.wall3d')
    section = next(s for s in model.sections if not s.sub)
    shape = model.shapes[section.shape]
    xy = shape.outline()
    stats['shape'] = str(section.shape)
    stats['vertices'] = len(xy)
    # Extrude a real cross-section along a synthetic straight, with open ends.
    n = len(xy)
    i = np.arange(n)
    j = (i + 1) % n
    vertices = np.c_[np.tile(xy, (2, 1)), np.repeat([-1., 1.], n)]
    wall = Wall(vertices, np.vstack([np.c_[i, j, i+n], np.c_[j, j+n, i+n]]))
    angle = np.linspace(0., 2*np.pi, 64, endpoint=False)
    h = _hits(wall, np.zeros((64, 3)), np.c_[np.cos(angle), np.sin(angle), np.full(64, .2)])
    assert (h.triangle >= 0).all()
    surface = Surface(_constant(.6))

    def run():
        r = reflect_light(h, wall, surface, n_photons=12000, max_reflections=5,
                          seed=42, roulette=0.)
        return dict(point=r.point, energy=r.energy, power=r.power, photons=r.photons,
                    order=r.order, triangle=r.triangle, history=r.history, direct=r.first.power,
                    lost=r.lost_power, unfinished=r.unfinished_power)
    return run


if __name__ == "__main__":
    main()
