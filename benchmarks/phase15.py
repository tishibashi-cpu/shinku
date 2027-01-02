"""Run from the source checkout with PYTHONPATH=python and pytest installed."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from shinku.kiryu.line import Line
from shinku.kosen.scene import Scene
from shinku.kosen.wall import Wall

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_reflect import Surface, _box, _constant, _hits, reflect_light  # noqa: E402


def main():
    rng = np.random.default_rng(58)
    wall = _box(10., 1., 1.)
    scene = Scene.from_wall(wall)
    org = np.tile([.1, .5, .5], (100000, 1))
    d = rng.normal(size=org.shape)
    d /= np.linalg.norm(d, axis=1)[:, None]
    h = _hits(wall, org[:1], [[1., -.5, 0.]])
    surface = Surface(_constant(.5))
    line = Line(np.linspace(0, 500, 4097), .05, ring=True)
    line.speed[::32] = .1
    loads = rng.random((4096, 32)) * 1e-8
    data = dict(threads=os.getenv("OMP_NUM_THREADS"), numpy=np.__version__,
                scipy=scipy.__version__, python=sys.version)

    x, y = np.indices((101, 101))
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    ids = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()[:, None]
    mesh = Scene.from_wall(Wall(vertices, np.vstack((ids + [0, 101, 102], ids + [0, 102, 1]))))
    origins = rng.uniform(0, 100, org.shape)
    origins[:, 2] = 1
    down = np.tile([0., 0., -1.], (len(org), 1))

    def pressure():
        if hasattr(line, "solve_many"):
            return line.solve_many(loads)
        out = []
        for col in loads.T:
            line.gas = col
            out.append(line.solve())
        return np.column_stack(out)

    def small():
        for _ in range(100):
            hit = scene.trace(org[:1024], d[:1024])
        return hit

    def reflect():
        r = reflect_light(h, wall, surface, n_photons=30000, seed=9,
                          max_reflections=6, roulette=0.)
        return (r.point, r.power, r.photons, r.energy, r.history, r.order, r.triangle,
                r.unfinished_power, r.lost_power, r.first.power)

    for name, fn in [('small', small), ('trace', lambda: scene.trace(org, d)),
                     ('mesh', lambda: mesh.trace(origins, down)),
                     ('reflect', reflect), ('pressure', pressure)]:
        times = []
        for _ in range(6):
            start = time.perf_counter()
            result = fn()
            times.append(time.perf_counter() - start)
        arrays = (result,) if name == 'pressure' else result
        hashes = [hashlib.sha256(np.asarray(a).tobytes()).hexdigest() for a in arrays]
        data[name] = dict(seconds=times[1:], hashes=hashes)
        if name == 'pressure':
            np.save(sys.argv[1] + '.npy', result)
            data[name]['residual'] = float(np.max(abs(line.matrix() @ result - loads)))
        print(name, np.median(times[1:]), flush=True)
    Path(sys.argv[1] + '.json').write_text(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
