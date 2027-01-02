# Experimental Metal support for Kiryu

On Apple Silicon with Xcode command line tools, build in a fresh checkout and
virtual environment. The standard build and default calculation use CPU.
Build each variant in a separate clean tree because the wheel tags coincide.

```sh
SHINKU_BUILD_METAL=1 python -m pip install '.[test]'
SHINKU_TEST_METAL=1 python -m pytest -q tests/test_phase10.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python benchmarks/phase10.py metal4.json
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python benchmarks/phase10_factor.py gauges.json
```

```python
from shinku.kiryu.chamber import ellipse
from shinku.kiryu.conductance import duct

section = ellipse(.09, .05)
checked = duct(section, backend="verify")
value = duct(section, backend="metal")
```

For the gauge example pass `duct_backend="metal"` to `kiryu.factor.run`.
This only affects construction of ducts from geometric cross sections.
Scalar diameters use the analytic formula. Shape-free input tables bypass it.
All other stages, including the pressure solve and 3D tracing, stay on CPU.

Metal selects the nearest edge in FP32. The CPU computes the final distance
in FP64 and searches all edges for flagged or invalid candidates. The
ambiguity test is heuristic. Thin gaps, extreme coordinate ranges and nearly
coincident boundaries can change the selected edge. Use `verify` for every
new geometry and sampling configuration. It checks every distance against
the CPU and raises on disagreement. Use CPU for production validation.
Neither backend changes the Sobol points or the quadrature order.

Metal takes between 1 and 4,000,000 interior samples and at most
one million edges. The extension reports failure if Metal is unavailable.
Compilation and device initialization affect the first call. A first call
in a new process may benefit from a cached shader. The benchmark reports
six full calls per backend, alternating their order, and audits the paths
separately. GPU timestamps cover only the command buffer in the audit.
