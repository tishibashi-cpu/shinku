# Experimental 3D device tracing

CPU remains the default. Metal requires a fresh Apple Silicon build with
`SHINKU_BUILD_METAL=1`. The CUDA prototype uses CuPy RawKernel and the
installed NVIDIA driver/NVRTC. Install a CuPy build matching the local CUDA
toolkit separately. CuPy is imported only on request. CUDA hardware testing
is still required. Always rebuild the C++ extension with these sources.

```python
from shinku.kosen.gpu import accelerate

# scene is an existing CPU Scene. All mesh vertices must be in world coordinates.
trial = accelerate(scene, backend="metal", verify=True)
hit = trial.trace(origins, directions)
print(trial._core.stats)
```

Pass the trial scene to direct_light, reflect_light or Kiryu Patches as
usual. Do not modify geometry or transforms after creating the snapshot.
Use backend="cuda" for the CuPy port. Do not mix CUDA devices in a snapshot.
The packed forest is limited to fewer than 2**24 triangles and nodes.
Plates and transformed instances require the CPU implementation. Queries
with explicit skip indices (including union retries) stay on CPU.

The GPU traverses a preorder BVH with escape links. It uses FP32 edge
vectors and splits large absolute coordinates into high and low components
before subtraction. The original CPU triangles provide double precision
intersection, tag and normal evaluation. Missing, invalid and edge hits
revert to a CPU nearest-hit query. For union scenes, a refined candidate is only an upper bound
for a CPU closest-hit search. For other scenes a valid candidate need
not be nearest.
Default verification also runs the CPU traversal and returns the CPU
answer. Inspect discrepancies even if the output looks correct.
Use verify=False only for benchmarking. GPU selection errors can change
which surface is illuminated even at constant total power.

For smooth, uniform surfaces without unions, reflect_light predicts up to
eight specular bounces per device dispatch. CPU replay applies the original
surface physics, probability weights, RNG and recording. Failed predictions
invalidate later hints for that ray. The separate specular iterator traces
ideal geometric paths only. Rough surfaces use single-step tracing.
The GPU does not solve pressures or perform a full stochastic history.

Run in a source checkout with test dependencies installed and an installed
matching wheel. Substitute cuda for metal only on a CUDA machine.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 SHINKU_GPU_TEST=metal
python -m pytest -q tests/test_gpu15.py
python benchmarks/phase15_gpu.py metal micro.json
python benchmarks/gpu_grid.py metal > grid.json
# Set SHINKU_SAD to a validated SAD executable for these runs.
for r in HER LER; do
    python benchmarks/ring15.py "$r" "cpu-$r.json"
    python benchmarks/ring15.py "$r" "metal-$r.json" --backend metal
done
```

The ring script measures Monte Carlo direct light with a fixed seed on the
bundled wall models. The CPU run gives four timings. Device mode records
one CPU reference, upload time, four unchecked device runs and one verified
run. Check mismatch, changed_shapes and audit_stats.discrepancies. Use
identical parameters for comparisons. These reduced-resolution tests are
not a convergence study or a comparison to measured machine data.
