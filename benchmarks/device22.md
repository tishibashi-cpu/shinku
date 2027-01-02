# Automatic selection for Kiryu and Kosen

CPU is the default. Build the optional Metal extension in a clean
Apple Silicon checkout with `SHINKU_BUILD_METAL=1 python -m pip install .`.
CUDA remains an explicit, unvalidated 3D prototype. Automatic modes do
not select CUDA. CPU-only installations work without CuPy or Metal.

```python
from shinku.kiryu.chamber import ellipse
from shinku.kiryu.conductance import duct
from shinku.kosen.gpu import accelerate

info = {}
value = duct(ellipse(.09, .05), backend="adaptive", stats=info)
print(value, info)
# scene is a built or unbuilt CPU Scene. Treat it as immutable after this.
trial = accelerate(scene, backend="adaptive", reuse=32)
hit = trial.trace(origins, directions)
print(trial._core.stats)
```

* Set `SHINKU_DEVICE=auto` or `adaptive` for duct and factor.run, or pass
  a backend explicitly (duct_backend on factor.run). Scalar diameters
  still use the analytic formula. For a 3D scene call accelerate explicitly;
  pass backend=None to read the environment. The legacy accelerate(scene)
  request still selects Metal with exhaustive CPU verification.
  Existing CPU scenes are never globally replaced.
* Kiryu auto requires a strictly convex, adequately resolved polygon, at
  least 128 interior samples, 16–8192 edges, and at least two million
  ray-edge pairs. A ray from the interior of a convex polygon has one
  forward exit. The GPU proposes an edge. CPU double precision evaluates
  the hit, with exhaustive search for uncertain or invalid candidates.
  Check sensitive geometries with backend="verify" to compare all paths.
  Adaptive also measures both implementations with actual sample points
  and compares every probe distance. It requires a CPU/Metal ratio above
  1.10. Failed automatic runs restart the entire integral on CPU.
* Kosen automatic modes use a snapshot. Pass it to direct light, Patches
  or reflection routines. Rebuild it whenever geometry changes.
  Unions, plates, transformed instances, skip queries, fewer than 32768
  triangles or rays, and reuse estimates below two stay on CPU.
  Auto also requires 131072 rays and reuse × rays >= 4 × triangles.
  Both modes time guarded traversal on a ray subset, compare exact
  arrays, and amortize upload over the specified reuse count. This
  requires a trial upload even if CPU wins. GPU candidates are upper
  bounds for CPU nearest-hit search. The unchecked multi-bounce prediction
  route is not used by automatic modes. Explicit verify=True adds a full
  CPU reference. Use CPU for strict reproducibility.
* SHINKU_TUNE_MODE defaults to sprint. Sprint, quick and full use one,
  three and five timed pairs after a warmup and approximate ray budgets
  of 8192, 32768 and 65536 for adaptive measurements. Kiryu limits each
  direction to 4096 points. Kosen auto uses a fixed 8192-ray probe.
  The profiler measures actual inputs, not an entire benchmark suite.
  This is a sample-based estimate, not a mathematical speed guarantee.
* Timing pairs are stored under ~/Library/Caches/shinku or SHINKU_TUNE_DIR.
  Use a fresh directory and process to recalibrate after hardware or driver
  changes. Keys include node, OS, CPU count, Python, NumPy, OMP and OpenBLAS
  thread settings, tuning mode and geometry. Do not share cache directories
  across machines. Ray direction spread and batch size are bucketed.
  The cache contains timings only. Multi-process first runs can duplicate
  measurement. No elapsed-time cap is enforced.

Run benchmarks/phase22.py with an output JSON path on a Metal build.
The manual 3D guard comparison uses internal instrumentation and is not
an API example. See benchmarks/gpu15.md for explicit verification,
input limitations and rebuilding instructions.
