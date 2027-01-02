"""Run in fresh processes for each OMP_NUM_THREADS value. GPU timing includes synchronization."""
import json
import os
import platform
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shinku import _kosen, _metal
from shinku.kiryu.chamber import ellipse
from shinku.kiryu.conductance import duct
from shinku.kosen.wall3d import Wall3D


def main():
    root = Path(__file__).resolve().parents[1]
    wall = Wall3D.read(root / "examples/superkekb/sler_1802_60_1.wall3d")
    section = next(s for s in wall.sections if not s.sub)
    outline = wall.shapes[section.shape].outline()
    theta = np.arange(720) * (2*np.pi / 720)
    fine = np.column_stack((.045*np.cos(theta), .025*np.sin(theta)))
    notch = np.array([[0, 0], [3, 0], [3, 3], [2, 3], [2, 1], [1, 1], [1, 3], [0, 3]])*.01
    cases = [('ellipse', ellipse(.09, .05), 4096), ('LER', outline, 4096),
             ('notch', notch, 4096), ('fine', fine, 8192)]
    data = dict(threads=os.getenv('OMP_NUM_THREADS'), python=platform.python_version(),
                numpy=np.__version__, section=str(section.shape), cases={})
    for name, shape, n in cases:
        record = dict(n=n, cpu=[], metal=[])
        data['cases'][name] = record
        for rep in range(6):
            for backend in (('cpu', 'metal') if rep % 2 == 0 else ('metal', 'cpu')):
                start = time.perf_counter()
                value = duct(shape, n=n, backend=backend)
                record[backend].append(time.perf_counter() - start)
                record[backend+'_value'] = value
                if rep == 0 and backend == 'cpu':
                    ref = value
                if value != ref or not np.isfinite(value):
                    raise ArithmeticError((name, ref, value))
        record.update(paths=0, fallback=0, mismatches=0, max_abs=0., gpu_seconds=0.)
        native = _metal.paths

        def audit(p, d, x, c, s):
            distances, count, device, seconds = answer = native(p, d, x, c, s)
            data['device'] = device
            record['gpu_seconds'] += seconds
            record['fallback'] += count
            record['paths'] += distances.size
            for i, row in enumerate(distances):
                expected = _kosen._duct_paths(p, d, x, c[i], s[i])
                record['mismatches'] += int(np.count_nonzero(expected != row))
                record['max_abs'] = max(record['max_abs'], float(np.max(abs(expected-row))))
            return answer

        with patch.object(_metal, 'paths', audit):
            duct(shape, n=n, backend='verify')
        print(name, record, flush=True)
        Path(sys.argv[1]).write_text(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
