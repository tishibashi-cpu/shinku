"""Run in the checkout with the matching Metal extension and test dependencies."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from phase22 import grid

from shinku.kiryu.patches import Patches, exchange
from shinku.kosen.gpu import Resident
from shinku.kosen.scene import Scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_kiryu import Z, tube  # noqa: E402
from test_reflect import Surface, _box, _constant, _hits, reflect_light  # noqa: E402


def main(dest):
    results = {"threads": os.getenv("OMP_NUM_THREADS"), "numpy": np.__version__, "cases": {}}

    def compare(name, jobs):
        times = {k: [] for k in jobs}
        rec = results["cases"][name] = {"seconds": times}
        keys = list(jobs)
        for i in range(6):
            for key in keys[i % len(keys):]+keys[:i % len(keys)]:
                start = perf_counter()
                data = jobs[key]()
                times[key].append(perf_counter()-start)
                if not i and key == "cpu":
                    ref = data
                    rec["shapes"] = [np.shape(a) for a in ref]
                if len(ref) != len(data):
                    raise AssertionError(key)
                for idx, (a, b) in enumerate(zip(ref, data)):
                    if not np.array_equal(a, b):
                        raise AssertionError((name, key, idx, np.shape(a), np.shape(b)))
        rec["equal"] = True
        print(name, {k: round(1000*np.median(t[1:]), 3) for k, t in times.items()}, flush=True)
        dest.write_text(json.dumps(results, indent=2))

    sc, o, d = grid(512, 200000)
    start = perf_counter()
    resident = Resident(sc)
    results["upload"] = perf_counter()-start
    start = perf_counter()
    views = [resident.scene(verify=False) for _ in range(100)]
    results["view"] = (perf_counter()-start)/100
    assert all(v._core.device is views[0]._core.device for v in views)
    scenes = dict(cpu=sc, guarded=views[0], hybrid=resident.scene(cpu_fraction=.5, verify=False),
                  sorted=resident.scene(sort=True, verify=False),
                  both=resident.scene(sort=True, cpu_fraction=.5, verify=False))
    compare("grid", {k: lambda v=v: v.trace(o, d) for k, v in scenes.items()})
    results["grid_stats"] = {k: v._core.stats for k, v in scenes.items() if k != "cpu"}

    sc = tube(1.)
    holder = Resident(sc)
    gas_view = holder.scene(cpu_fraction=.5, sort=True, verify=False)
    a, b = [Patches(q, np.linspace(0, 1., 81), 4, axis=Z) for q in (sc, gas_view)]

    def gas(p, counts):
        r = exchange(p, 1024, seed=1, batch=131072, counts=counts)
        return r.G.toarray(), r.area, r.flight, r.lost

    compare("gas", dict(cpu=lambda: gas(a, "cpu"), histogram=lambda: gas(a, "metal"),
                        hybrid=lambda: gas(b, "cpu"), combined=lambda: gas(b, "metal")))
    results["gas_stats"] = gas_view._core.stats
    wall = _box()
    box = Scene.from_wall(wall)
    engine = Resident(box)
    h = _hits(wall, [[.5]*3]*3, [[1, .2, .1], [.1, .9, .3], [.2, .1, -1]])
    surf = Surface(_constant(.9))

    def reflect(scene):
        r = reflect_light(h, scene, surf, n_photons=12000, seed=9, max_reflections=24, roulette=0.)
        return (r.point, r.triangle, r.order, r.energy, r.power, r.photons,
                r.unfinished_power, r.lost_power)

    reflect(box)
    scenes = dict(cpu=box, single=engine.scene(depth=1, verify=False),
                  eight=engine.scene(depth=8, verify=False), resident=engine.scene(verify=False))
    compare("reflect", {k: lambda v=v: reflect(v) for k, v in scenes.items()})
    results["reflect_stats"] = {k: v._core.stats for k, v in scenes.items() if k != "cpu"}
    for name in ("grid_stats", "reflect_stats"):
        assert not any(s["fallback"] for s in results[name].values())
    assert not results["gas_stats"]["fallback"]
    results["complete"] = True
    dest.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
