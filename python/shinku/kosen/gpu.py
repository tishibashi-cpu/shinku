"""Optional GPU mesh traversal. Build a new snapshot after geometry changes."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np

from .. import _device, _kosen
from .scene import Hit


class _Cuda:
    def __init__(self, boxes, triangles):
        import cupy as cp
        self.cp = cp
        self.boxes, self.tris = cp.asarray(boxes), cp.asarray(triangles)
        self.kernel = cp.RawKernel(_kosen._rays_source, "rays", options=("--fmad=false",))
        cp.cuda.get_current_stream().synchronize()

    def predict(self, rays, depth, eps):
        cp = self.cp
        n = len(rays)
        out = cp.empty((depth, n), dtype=cp.int32)
        sizes = tuple(map(np.int32, (len(self.boxes), len(self.tris), n, depth)))
        self.kernel(((n+127)//128,), (128,), (self.boxes, self.tris, cp.asarray(rays),
                                              out, *sizes, np.float32(eps)))
        return cp.asnumpy(out)


def _pack(sc):
    if not sc.objects or any(obj[0] != 'mesh' for obj in sc.objects):
        raise ValueError("GPU tracing requires a triangle mesh scene without plates")
    n = sum(len(sc.parts[q[1]][1]) for q in sc.objects)
    if not 0 < n < 2**24:
        raise ValueError("GPU triangle count outside 1..16777215")
    triangles = np.empty((n, 12), np.float32)
    ids = np.empty((n, 2), np.int32)
    forest = []
    offset = start = 0
    for obj, (_, part, origin, axes) in enumerate(sc.objects):
        vertices, faces, _ = sc.parts[part]
        boxes, order = sc._core._packed(part)
        if len(faces) != len(order):
            raise ValueError("rebuild stale scene")
        if not np.array_equal(axes, np.eye(3)) or np.any(origin):
            raise ValueError("GPU needs vertices in world coordinates")
        if start + len(boxes) >= 2**24:
            raise ValueError("GPU BVH index limit")
        boxes[:, 6] += offset
        boxes[:, 8] += start
        start += len(boxes)
        forest.append(boxes)
        for i in range(0, len(order), 65536):
            index = order[i:i+65536]
            segment = slice(offset+i, offset+i+len(index))
            v = vertices[faces[index]]
            v[:, 1:] -= v[:, :1]
            triangles[segment, :9] = v.reshape(-1, 9)
            # Split absolute coordinates before subtraction on the device.
            triangles[segment, 9:] = v[:, 0] - triangles[segment, :3]
            ids[segment, 0], ids[segment, 1] = obj, index
        offset += len(order)
    return np.concatenate(forest), triangles, ids


class _Tracer:
    def __init__(self, scene, backend, verify):
        boxes, triangles, self.ids = _pack(scene)
        if backend == "metal":
            from .. import _metal
            self.device = _metal.RayEngine(boxes, triangles)
        elif backend == "cuda":
            self.device = _Cuda(boxes, triangles)
        else:
            raise ValueError("backend must be metal or cuda")
        self.host = scene._core
        self.guard = bool(scene.unions)
        self.verify = verify
        self.stats = dict(rays=0, missing=0, corrected=0, checked=0, discrepancies=0)

    def predict(self, o, d, eps, depth):
        if o.ndim != 2 or o.shape != (len(o), 3) or o.shape != d.shape:
            raise ValueError("expected matching (n,3) arrays")
        if type(depth) is not int or not 1 <= depth <= 32:
            raise ValueError("depth must be 1..32")
        result = np.empty((depth, len(o)), np.int32)
        for i in range(0, len(o), 65536):
            rays = np.column_stack((o[i:i+65536], d[i:i+65536])).astype(np.float32)
            low = o[i:i+len(rays)] - rays[:, :3]
            rays = np.column_stack((rays, low.astype(np.float32)))
            if not np.isfinite(rays).all():
                raise ValueError("nonfinite FP32 ray")
            result[:, i:i+len(rays)] = self.device.predict(rays, depth, eps)
        return result

    def refine(self, o, d, eps, indices):
        hints = self.ids[indices].astype(np.int64)
        hints[indices < 0] = -1
        result = self.host.trace(o, d, eps, _hints=hints, _guard=self.guard)
        self.stats["rays"] += len(o)
        self.stats["missing"] += int(np.sum(indices < 0))
        self.stats["corrected"] += int(np.sum((result[1] != hints[:, 0]) | (result[2] != hints[:, 1])))
        if self.verify:
            ref = self.host.trace(o, d, eps)
            self.stats['checked'] += len(o)
            bad = np.zeros(len(o), bool)
            for a, b in zip(ref, result):
                bad |= np.any(a != b, axis=1) if a.ndim == 2 else a != b
            self.stats["discrepancies"] += int(bad.sum())
            return ref
        return result

    def trace(self, o, d, eps, *skip):
        if skip:
            return self.host.trace(o, d, eps, *skip)
        return self.refine(o, d, eps, self.predict(o, d, eps, 1)[0])


class _Selector:
    """Lazy snapshot. Never expose unchecked prediction to reflection callers."""

    def __init__(self, scene, mode, reuse, verify):
        self.scene = copy(scene)
        self.host = scene._core
        self.mode = mode
        self.verify = verify
        self.reuse = reuse
        self.engine = None
        self.failed = False
        self.stats = dict(selected="cpu", reason="not traced", setup=0.)
        self.eligible = (bool(scene.objects) and not scene.unions
                         and all(o[0] == "mesh" and not np.any(o[2])
                                 and np.array_equal(o[3], np.eye(3)) for o in scene.objects))
        self.size = sum(len(scene.parts[o[1]][1]) for o in scene.objects) if self.eligible else 0
        self.key = None

    def _choose(self, o, d, eps):
        from time import perf_counter

        if self.failed or not self.eligible or not 32768 <= self.size < 2**24:
            return False, "ineligible or unavailable"
        if len(o) < 32768 or self.reuse < 2:
            return False, "small or single use"
        if self.mode == "auto":
            # Guarded search also pays for a CPU BVH traversal. Require
            # a larger workload and amortize the upload conservatively.
            if len(o) < 131072 or self.reuse * len(o) < self.size * 4:
                return False, "transfer cost"
        if self.engine is None:
            start = perf_counter()
            self.engine = _Tracer(self.scene, "metal", self.verify)
            self.engine.guard = True
            self.stats["setup"] = perf_counter() - start
        if self.key is None:
            h = hashlib.sha256()
            for obj in self.scene.objects:
                v, f, _ = self.scene.parts[obj[1]]
                for a in (v, f):
                    h.update(str((a.shape, a.dtype)).encode())
                    h.update(np.ascontiguousarray(a).view(np.uint8))
            self.key = h.hexdigest()
        _, _, limit = _device.budget() if self.mode == "adaptive" else ("auto", 1, 8192)
        n = min(limit, len(o))
        # Separate coherent and divergent beams and batch-size regimes.
        spread = float(np.linalg.norm(np.std(d[:256], axis=0)))
        key = ("trace", self.mode, self.verify, self.key, len(o).bit_length(), n, int(spread * 4))

        def a():
            return self.host.trace(o[:n], d[:n], eps)

        def b():
            return self.engine.trace(o[:n], d[:n], eps)

        cpu, gpu = _device.calibrate(key, a, b)
        setup = self.stats["setup"] * n / len(o)
        return _device.profitable(cpu, gpu, setup, self.reuse), "guarded probe"

    def trace(self, o, d, eps, *skip):
        if skip:
            return self.host.trace(o, d, eps, *skip)
        try:
            use, reason = self._choose(o, d, eps)
            if use:
                result = self.engine.trace(o, d, eps)
                self.stats.update(selected="metal", reason=reason)
                return result
        except _device.FAILURES as error:
            self.failed = True
            reason = str(error)
        self.stats.update(selected="cpu", reason=reason)
        return self.host.trace(o, d, eps)


def accelerate(scene, backend="metal", *, verify=None, reuse=1):
    """Return a mesh scene using device hints and double precision refinement.

    Use backend=None to read SHINKU_DEVICE. For auto/adaptive, reuse
    estimates calls with unchanged geometry. Always guard the nearest hit.
    Explicit metal/cuda defaults to verify=True. It compares each hit and uses
    CPU truth. The unchecked path can silently select another surface.
    Geometry must remain fixed. For Kiryu, pass this scene to Patches.
    """
    backend = _device.resolve(backend)
    if backend == "verify":
        backend, verify = "metal", True
    if verify is None:
        verify = backend in ("metal", "cuda")
    if type(reuse) is not int or reuse < 1:
        raise ValueError("reuse must be a positive integer")
    if type(verify) is not bool or isinstance(scene._core, (_Tracer, _Selector)):
        raise ValueError("use a CPU scene and a boolean verify flag")
    if scene._core is None:
        scene._build()
    result = copy(scene)
    if backend in ("auto", "adaptive"):
        if backend == "adaptive":
            _device.budget()
        result._core = _Selector(scene, backend, reuse, verify)
    elif backend != "cpu":
        result._core = _Tracer(scene, backend, verify)
    return result


def specular(scene, origins, directions, depth=4, t_min=1e-9):
    """GPU batch of ideal mirror paths; yield a Hit per bounce.

    Unweighted geometric trajectories only. No roughness, material model
    or unions. Diverged predictions revert to CPU tracing for that ray.
    """
    if not isinstance(scene._core, _Tracer) or scene.unions:
        raise ValueError("requires accelerated scene without unions")
    o, d = np.asarray(origins, float), np.asarray(directions, float)
    predictions = scene._core.predict(o, d, t_min, depth)
    invalid = np.zeros(len(o), bool)
    for indices in predictions:
        indices[invalid] = -1
        hit = Hit(*scene._core.refine(o, d, t_min, indices))
        proposed = scene._core.ids[indices]
        invalid |= (indices < 0) | (hit.object != proposed[:, 0]) | (hit.prim != proposed[:, 1])
        o = o + np.where(hit.object < 0, 0., hit.t)[:, None] * d
        d = d - 2 * np.sum(d * hit.normal, axis=1)[:, None] * hit.normal
        yield hit


def _ray_order(origin, direction):
    """Group nearby origins within each direction octant; keep ties stable."""
    octant = ((direction[:, 0] < 0).astype(np.int32) * 4
              + (direction[:, 1] < 0) * 2 + (direction[:, 2] < 0))
    lower = origin.min(axis=0)
    scale = np.ptp(origin, axis=0)
    scale[scale == 0] = 1
    key = octant
    for j in range(3):
        cell = ((origin[:, j] - lower[j]) * (31. / scale[j])).astype(np.int32)
        key = key * 32 + cell
    return np.argsort(key, kind="stable")


class _Resident(_Tracer):
    def predict(self, o, d, eps, depth):
        if self.failed:
            return np.full((depth, len(o)), -1, dtype=np.int32)
        try:
            if self.sort and len(o) >= 1024:
                index = _ray_order(o, d)
                hints = super().predict(o[index], d[index], eps, depth)
                restored = np.empty_like(hints)
                restored[:, index] = hints
                return restored
            return super().predict(o, d, eps, depth)
        except (RuntimeError, MemoryError, ArithmeticError):
            self.failed = True
            self.stats["fallback"] = True
            return np.full((depth, len(o)), -1, dtype=np.int32)

    def trace(self, o, d, eps, *skip):
        if skip or self.failed:
            return self.host.trace(o, d, eps, *skip)
        cut = int(len(o) * self.cpu_fraction)
        if cut < 1 or len(o) < 4096:
            return super().trace(o, d, eps)
        # CPU traversal releases the GIL. Wait for it before CPU refinement
        # to avoid running two full C++ thread teams simultaneously.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.host.trace, o[:cut], d[:cut], eps)
            hints = self.predict(o[cut:], d[cut:], eps, 1)[0]
            left = future.result()
        right = self.refine(o[cut:], d[cut:], eps, hints)
        self.stats["split_cpu_rays"] += cut
        return tuple(np.concatenate((a, b)) for a, b in zip(left, right))


class Resident:
    """Explicit lifetime for one static, world-coordinate Metal mesh.

    Create once, then use scene() to share the uploaded mesh and BVH across
    policies. Do not mutate the source geometry or its transforms. Each
    returned Scene keeps the buffers alive. A new source core invalidates
    creation of further views. All views enable CPU nearest-hit guarding.
    """

    def __init__(self, scene):
        if isinstance(scene._core, (_Selector, _Tracer)):
            raise ValueError("expected a CPU scene")
        if scene._core is None:
            scene._build()
        self.source = scene
        self.template = _Resident(scene, "metal", False)
        self.template.guard = True

    def scene(self, *, cpu_fraction=0., sort=False, depth=32, verify=True):
        """Return a view. CPU split applies to single-step traces only.

        verify (default) compares each device-assisted hit with the CPU and returns the CPU
        hit, as in ``accelerate``. verify=False is for timing; the nearest-hit guard stays on.
        """
        if self.source._core is not self.template.host:
            raise ValueError("source changed; rebuild Resident")
        if not 0 <= cpu_fraction < 1 or type(depth) is not int or not 1 <= depth <= 32:
            raise ValueError("expected 0 <= cpu_fraction < 1 and depth from 1 to 32")
        if type(sort) is not bool or type(verify) is not bool:
            raise ValueError("sort and verify must be bool")
        view = copy(self.source)
        core = view._core = copy(self.template)
        core.verify, core.depth, core.sort = verify, depth, sort
        core.cpu_fraction, core.failed = cpu_fraction, False
        core.stats = dict(core.stats, split_cpu_rays=0, fallback=False)
        return view
