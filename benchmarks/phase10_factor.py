"""End-to-end comparison on the shipped gauge example."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from shinku.inputfile import read_toml
from shinku.kiryu import factor

folder = Path(__file__).resolve().parents[1] / "examples/gauges"
d = read_toml(folder / "factor.toml")
d["output"] = dict(samples=64, seed=123)
d = factor.complete(d)
times = {"cpu": [], "metal": []}
ref = None
for i in range(6):
    for backend in (("cpu", "metal") if i % 2 == 0 else ("metal", "cpu")):
        start = time.perf_counter()
        r = factor.run(d, folder, workers=1, duct_backend=backend)
        times[backend].append(time.perf_counter()-start)
        values = [r.model.duct, *r.case.pressure.values(), *r.varied.values(), *r.varied_fit.values()]
        if ref is None:
            ref = [v.copy() for v in values]
        assert len(ref) == len(values)
        for a, b in zip(ref, values):
            np.testing.assert_array_equal(a, b)
            assert np.isfinite(b).all()
times["equal"] = True
times["values"] = sum(a.size for a in ref)
Path(sys.argv[1]).write_text(json.dumps(times, indent=2))
