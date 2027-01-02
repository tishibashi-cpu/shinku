"""Full ring light comparison on the bundled SuperKEKB lattice and wall."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import shinku
from shinku.kosen.direct import direct_light


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ring", choices=["LER", "HER"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--photons", type=int, default=50000)
    parser.add_argument("--theta", type=int, default=16)
    args = parser.parse_args()
    stem, line, direction = (("sler_1802_60_1", "ASC", "+s") if args.ring == "LER"
                             else ("sher_5781_60_1", "ASCE", "-s"))
    path = Path(__file__).resolve().parents[1] / 'examples/superkekb'
    start = time.perf_counter()
    ring = shinku.Lattice(path / (stem+'.sad'), line, bend_ramps=True)
    light = ring.light(path / (stem+'.wall3d'), (0., ring.circumference), upstream=0,
                       size={"emit_y": 4e-11}, direction=direction, method="montecarlo",
                       n_photons=args.photons, seed=23,
                       precision=dict(n_theta=args.theta, tol=.001, tol_shape=.002))
    sc = light.scene
    sc._build()
    data = dict(ring=args.ring, length=ring.circumference, theta=args.theta, photons=args.photons,
                triangles=sum(len(p[1]) for p in sc.parts), objects=len(sc.objects),
                unions=len(sc.unions), setup=time.perf_counter()-start)
    print(data, flush=True)

    def run(scene):
        return direct_light(light.sources, light.table, scene, light.current, light.select,
                            beam=light.beam, reverse=light.reverse, **light.options)

    def timed(scene, key):
        times = []
        for _ in range(1 if key == "cpu" and args.backend != "cpu" else 4):
            t = time.perf_counter()
            h = run(scene)
            times.append(time.perf_counter()-t)
        data[key] = times
        arrays = {k: v for k, v in vars(h).items() if isinstance(v, np.ndarray)}
        data[key+'_hash'] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
        data[key+'_power'] = float(h.power.sum())
        data[key+'_hits'] = len(h.power)
        print(key, times, len(h.power), flush=True)
        return arrays

    ref = timed(sc, 'cpu')
    if args.backend != 'cpu':
        from shinku.kosen.gpu import accelerate
        start = time.perf_counter()
        gpu = accelerate(sc, args.backend, verify=False)
        data['upload'] = time.perf_counter()-start
        actual = timed(gpu, 'gpu')
        data['stats'] = gpu._core.stats.copy()
        data['changed_shapes'] = [k for k in ref if ref[k].shape != actual[k].shape]
        data['diff'] = {k: [int(np.count_nonzero(ref[k] != actual[k])),
                            float(np.max(np.abs(ref[k].astype(float)-actual[k])))]
                        for k in ref if ref[k].shape == actual[k].shape and ref[k].size}
        data['mismatch'] = [k for k in ref if not np.array_equal(ref[k], actual[k], equal_nan=True)]
        gpu._core.verify = True
        t = time.perf_counter()
        checked = run(gpu)
        data['checked_s'] = time.perf_counter()-t
        data['checked_match'] = all(np.array_equal(a, getattr(checked, k), equal_nan=True)
                                    for k, a in ref.items())
        data['audit_stats'] = gpu._core.stats.copy()
    args.out.write_text(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
