"""Opt-in Metal selection. Only speed measurements are persisted."""
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from pathlib import Path
from statistics import median
from threading import Lock
from time import perf_counter

import numpy as np

_BUDGET = {"sprint": (1, 8192), "quick": (3, 32768), "full": (5, 65536)}
_lock = Lock()
_memory = {}
FAILURES = (ImportError, OSError, RuntimeError, MemoryError, ArithmeticError, ValueError)


def resolve(backend=None):
    """The name of the backend: the argument, else SHINKU_DEVICE, else cpu."""
    mode = os.getenv("SHINKU_DEVICE", "cpu") if backend is None else backend
    if mode not in ("cpu", "metal", "cuda", "auto", "adaptive", "verify"):
        raise ValueError("invalid Shinku backend")
    return mode


def budget():
    """Name, repetitions and number of rays of the speed probe (SHINKU_TUNE_MODE)."""
    name = os.getenv("SHINKU_TUNE_MODE", "sprint")
    if name not in _BUDGET:
        raise ValueError("SHINKU_TUNE_MODE must be sprint, quick or full")
    return name, *_BUDGET[name]


def _path(key):
    info = (1, platform.node(), key, budget()[0], platform.machine(), platform.release(),
            platform.processor(), os.cpu_count(), sys.version, np.__version__,
            os.getenv("OMP_NUM_THREADS"), os.getenv("OPENBLAS_NUM_THREADS"))
    name = hashlib.sha256(json.dumps(info).encode()).hexdigest()
    folder = os.getenv("SHINKU_TUNE_DIR")
    return (Path(folder) if folder else Path.home() / "Library/Caches/shinku") / (name + ".json")


def _measure(cpu, gpu, repeats):
    times = [[], []]
    for i in range(repeats + 1):
        results = [None, None]
        for j in ((1, 0) if i % 2 else (0, 1)):
            start = perf_counter()
            results[j] = (cpu, gpu)[j]()
            times[j].append(perf_counter() - start)
        if len(results[0]) != len(results[1]) or any(
                not np.array_equal(a, b) for a, b in zip(*results)):
            raise ArithmeticError("CPU and GPU probe disagree")
    return [median(t[1:]) for t in times]


def calibrate(key, cpu, gpu):
    """Compare actual outputs before accepting new timings."""
    path = _path(key)
    with _lock:
        if path in _memory:
            return _memory[path]
        try:
            values = json.loads(path.read_text())
            if (isinstance(values, list) and len(values) == 2
                    and all(type(x) is float and 0 < x < 3600 and math.isfinite(x) for x in values)):
                _memory[path] = values
                return values
        except (OSError, ValueError, RecursionError):
            pass
        values = _measure(cpu, gpu, budget()[1])
        _memory[path] = values
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                name = Path(tmp.name)
            try:
                name.write_text(json.dumps(values))
                name.replace(path)
            finally:
                name.unlink(missing_ok=True)
        except OSError:
            pass
        return values


def profitable(cpu, gpu, setup=0., reuse=1):
    """Whether the GPU, with its share of the setup, is clearly faster (10%) than the CPU. Times in s."""
    return cpu > 1.10 * (gpu + setup / reuse)
