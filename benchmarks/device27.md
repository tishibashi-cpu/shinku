# Reusing Metal geometry and counting molecular transitions

Build a fresh Apple Silicon wheel with SHINKU_BUILD_METAL=1. These
experiments are opt-in. The CPU and Phase 22 selection defaults are unchanged.

```python
from shinku.kosen.gpu import Resident
from shinku.kiryu.patches import Patches, exchange

# scene is an immutable, built or unbuilt CPU mesh in world coordinates.
pool = Resident(scene)
view = pool.scene(cpu_fraction=0.5, sort=True, depth=8)  # checked against the CPU
hit = view.trace(origins, directions)
print(view._core.stats)
# For a closed chamber with a suitable axis and longitudinal bin edges
patches = Patches(view, edges, 4, axis=axis)
result = exchange(patches, 1024, seed=1, batch=131072, counts="metal")
```

A Resident owns a single Metal mesh and BVH upload. Views share it and
the grow-only input and output buffers. Concurrent calls serialize buffer
use. Recreate the pool and views after any change to geometry or transforms.
Never mutate arrays while tracing. Release all views to free the buffers.
Use CPU scenes for plates or transformed meshes.

cpu_fraction in [0,1) splits batches of at least 4096 single-step rays.
The CPU traces the prefix while Metal predicts candidates for the suffix.
CPU nearest-hit refinement of the suffix follows. Skip requests stay on
CPU. Optional stable sorting groups direction octants and spatial cells.
Only predictions are sorted. The result order is restored before refinement.
For uniform smooth reflections, depth (1..32) limits the number of predicted
specular intersections per Metal dispatch. Physics, weights, stopping and
final records remain on CPU. Invalid predictions and later hints on the
same path are discarded. Union scenes use single-step tracing.
Each view compares its device-assisted hits with a full CPU reference and
returns the CPU result; verify=False leaves this out, for timing only. The
nearest-hit guard stays on in both cases. If a Metal dispatch raises
a runtime or memory error the view falls back to CPU. Inspect fallback in
the view statistics. Geometry setup still requires working Metal hardware.

The exchange keyword counts defaults to cpu and is independent of tracing.
metal uses integer atomics for patch-pair counts and CPU float64 accumulation
of identical weights. auto tries this from 65536 valid hits per batch with
CPU fallback. The strict metal path limits a batch to 8 million keys and
4194304 dense bins (row span times patch count). Reduce batch if necessary.
Sobol sampling, cosine directions, flight integrals, sparse assembly and
the pressure solver stay on the host. A smaller batch or sorting can hurt
performance. Benchmark your own workload before changing defaults.
