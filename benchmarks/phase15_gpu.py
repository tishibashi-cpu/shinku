"""Compare device-assisted tracing with identical CPU inputs and repeated timings."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from shinku.kiryu.patches import Patches, exchange
from shinku.kosen.gpu import accelerate
from shinku.kosen.scene import Scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_kiryu import Z, tube  # noqa: E402
from test_reflect import Surface, _box, _constant, _hits, reflect_light  # noqa: E402


def main():
    backend, output = sys.argv[1:]
    results = {}

    def compare(name, cpu, gpu, device):
        record = results[name] = dict(cpu=[], gpu=[])
        for i in range(6):
            for key, fn in ([('cpu', cpu), ('gpu', gpu)][::(-1 if i % 2 else 1)]):
                start = time.perf_counter()
                value = fn()
                record[key].append(time.perf_counter() - start)
                if i == 0:
                    record[key+'_shape'] = [np.shape(v) for v in value]
                    if key == 'cpu':
                        ref = value
                    else:
                        delta = []
                        for a, b in zip(ref, value):
                            if np.shape(a) != np.shape(b):
                                delta.append(['shape', None])
                                continue
                            mask = np.asarray(a) != b
                            err = np.abs(np.asarray(a)[mask]-np.asarray(b)[mask])
                            delta.append([int(mask.sum()), float(err.max()) if err.size else 0.])
                        record['diff'] = delta
        record['stats'] = device._core.stats.copy()
        print(name, np.median(record['cpu'][1:]), np.median(record['gpu'][1:]), record['diff'])
        Path(output).write_text(json.dumps(results, indent=2))

    sc = tube(1.)
    gpu = accelerate(sc, backend, verify=False)
    rng = np.random.default_rng(76)
    o = np.zeros((200000, 3))
    o[:, 2] = rng.random(len(o))
    d = rng.normal(size=o.shape)
    d /= np.linalg.norm(d, axis=1)[:, None]
    compare('trace', lambda: sc.trace(o, d), lambda: gpu.trace(o, d), gpu)
    a, b = [Patches(q, np.linspace(0, 1., 81), 4, axis=Z) for q in (sc, gpu)]

    def gas(p):
        e = exchange(p, 1024, seed=1, batch=32768)
        return e.G.toarray(), e.area, e.flight, e.lost

    compare('gas', lambda: gas(a), lambda: gas(b), gpu)
    wall = _box()
    sc = Scene.from_wall(wall)
    gpu = accelerate(sc, backend, verify=False)
    h = _hits(wall, [[.5]*3]*3, [[1, .2, .1], [.1, .9, .3], [.2, .1, -1]])
    surface = Surface(_constant(.6))

    def reflect(scene):
        r = reflect_light(h, scene, surface, n_photons=30000, seed=9, max_reflections=6, roulette=0.)
        return (r.point, r.triangle, r.order, r.energy, r.power, r.photons,
                r.unfinished_power, r.lost_power)

    reflect(sc)
    compare('reflect', lambda: reflect(sc), lambda: reflect(gpu), gpu)


if __name__ == '__main__':
    main()
