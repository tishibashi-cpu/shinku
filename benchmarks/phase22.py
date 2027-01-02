"""Time the production selectors, including checks and transfers."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from shinku import _metal
from shinku.kiryu.chamber import ellipse
from shinku.kiryu.conductance import duct
from shinku.kosen.gpu import accelerate
from shinku.kosen.scene import Scene
from shinku.kosen.wall3d import Wall3D


def grid(n, count):
    x, y = np.indices((n+1, n+1))
    v = np.column_stack([x.ravel()/n, y.ravel()/n, np.zeros(x.size)])
    ids = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()[:, None]
    f = np.vstack([ids + [0, n+1, n+2], ids + [0, n+2, 1]])
    sc = Scene()
    sc.add_mesh(v, f)
    sc._build()
    o = np.random.default_rng(658).random((count, 3))
    o[:, 2] = 1
    return sc, o, np.tile([0., 0., -1.], (len(o), 1))


def main():
    dest = Path(sys.argv[1])
    wall = Wall3D.read(Path(__file__).resolve().parents[1] /
                       "examples/superkekb/sler_1802_60_1.wall3d")
    section = next(s for s in wall.sections if not s.sub)
    outline = wall.shapes[section.shape].outline()
    theta = np.arange(720) * (2*np.pi / 720)
    fine = np.column_stack((.045*np.cos(theta), .025*np.sin(theta)))
    notch = np.array([[0, 0], [3, 0], [3, 3], [2, 3], [2, 1], [1, 1], [1, 3], [0, 3]])*.01
    cases = [('ellipse', ellipse(.09, .05), 4096), ('LER', outline, 4096),
             ('notch', notch, 4096), ('fine', fine, 8192), ('small', fine, 16)]
    result = dict(threads=os.getenv("OMP_NUM_THREADS"), numpy=np.__version__,
                  mode=os.getenv("SHINKU_TUNE_MODE", "sprint"), cases={})

    def compare(name, functions, stats):
        record = result['cases'][name] = {key: [] for key in functions}
        for i in range(6):
            order = list(functions)
            for key in order[i % len(order):]+order[:i % len(order)]:
                start = perf_counter()
                value = functions[key]()
                record[key].append(perf_counter()-start)
                if not i and key == "cpu":
                    ref = value
                if len(ref) != len(value) or not all(np.array_equal(a, b) for a, b in zip(ref, value)):
                    raise ArithmeticError((name, key, i))
        record["stats"] = stats
        record["equal"] = True
        dest.write_text(json.dumps(result, indent=2))
        print(name, [round(1000*np.median(record[k][1:]), 3) for k in functions], stats, flush=True)

    for name, p, n in cases:
        stats = {k: {} for k in ("cpu", "adaptive", "auto", "metal")}
        compare(name, {k: lambda k=k: (duct(p, n=n, backend=k, stats=stats[k]),)
                       for k in stats}, stats)
        raw = _metal.paths
        audit = {"paths": 0, "fallback": 0}

        def count(*args):
            values = raw(*args)
            audit["paths"] += values[0].size
            audit["fallback"] += values[1]
            result["device"] = values[2]
            return values

        try:
            _metal.paths = count
            assert duct(p, n=n, backend="verify") == duct(p, n=n, backend="cpu")
        finally:
            _metal.paths = raw
        result['cases'][name]["audit"] = audit

    for size, count in [(32, 4096), (512, 200000)]:
        sc, o, d = grid(size, count)
        scenes = {"cpu": sc, "adaptive": accelerate(sc, "adaptive", reuse=32),
                  "auto": accelerate(sc, "auto", reuse=32)}
        stats = {k: scene._core.stats for k, scene in scenes.items() if k != "cpu"}
        compare("grid"+str(size), {k: lambda s=v: s.trace(o, d)
                                    for k, v in scenes.items()}, stats)
        start = perf_counter()
        bounded = accelerate(sc, "metal", verify=False)
        bounded._core.guard = True
        setup = perf_counter() - start
        compare("guard"+str(size), {"cpu": lambda: sc.trace(o, d),
                                    "guard": lambda: bounded.trace(o, d)},
                dict(setup=setup, trace=bounded._core.stats))


if __name__ == "__main__":
    main()
