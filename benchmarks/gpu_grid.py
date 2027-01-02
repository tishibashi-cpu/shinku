"""Stress a large BVH with incoherent rays on a tessellated planar wall."""
import json
import sys
import time

import numpy as np

from shinku.kosen.gpu import accelerate
from shinku.kosen.scene import Scene


def main(backend):
    n = 512
    x, y = np.indices((n+1, n+1))
    v = np.column_stack([x.ravel()/n, y.ravel()/n, np.zeros(x.size)])
    ids = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()[:, None]
    f = np.vstack([ids + [0, n+1, n+2], ids + [0, n+2, 1]])
    scene = Scene()
    scene.add_mesh(v, f)
    scene._build()
    start = time.perf_counter()
    gpu = accelerate(scene, backend, verify=False)
    times = dict(upload=time.perf_counter()-start, triangles=len(f), cpu=[], gpu=[])
    origin = np.random.default_rng(658).random((200000, 3))
    origin[:, 2] = 1
    direction = np.tile([0., 0., -1.], (len(origin), 1))
    for i in range(6):
        for k, sc in [('cpu', scene), ('gpu', gpu)][::(-1 if i % 2 else 1)]:
            start = time.perf_counter()
            hit = sc.trace(origin, direction)
            times[k].append(time.perf_counter()-start)
            if i == 0 and k == 'cpu':
                ref = hit
            if k == 'gpu':
                times['diff'] = [int(np.count_nonzero(a != b)) for a, b in zip(ref, hit)]
    times['stats'] = gpu._core.stats
    print(json.dumps(times, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
