"""Vacuum chamber walls as triangle meshes.

A ``Wall`` holds vertices and triangles in the global frame of SAD's
geometry (``LINE["GX".."GCHI3"]``) and a BVH for ray queries (C++,
``shinku._kosen``). Walls come from STL files (e.g. exported from CAD) or
from cross-sections given in the local frame of the reference orbit.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import _kosen
from ..sad.export import ElementTable
from .sources import sad_frame


@dataclass
class Wall:
    """A mesh of triangles."""

    vertices: np.ndarray            # (nv, 3) [m]
    faces: np.ndarray               # (nf, 3) vertex indices
    labels: np.ndarray = None       # (nf,) integer label per triangle (e.g. section index)
    _mesh: object = field(default=None, repr=False)

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=float)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        if self.labels is None:
            self.labels = np.zeros(len(self.faces), dtype=np.int64)
        self._mesh = _kosen.Mesh(self.vertices, self.faces)

    def __len__(self) -> int:
        return len(self.faces)

    @property
    def corners(self) -> np.ndarray:
        """(nf, 3, 3): the three corners of every triangle."""
        return self.vertices[self.faces]

    @property
    def normals(self) -> np.ndarray:
        """Unit normals, (b - a) x (c - a) normalized."""
        c = self.corners
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        return n / np.linalg.norm(n, axis=1)[:, None]

    @property
    def areas(self) -> np.ndarray:
        """Area of every triangle [m^2]."""
        c = self.corners
        return 0.5 * np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1)

    @property
    def centroids(self) -> np.ndarray:
        """Centre of every triangle [m]."""
        return self.corners.mean(axis=1)

    def trace(self, origins, dirs, t_min=1e-12, skip=None):
        """Closest hit of each ray: (t, triangle, u, v); triangle -1 for a miss."""
        return self._mesh.trace(np.ascontiguousarray(origins, dtype=float),
                                np.ascontiguousarray(dirs, dtype=float), t_min, skip)

    # ---- constructors -------------------------------------------------

    @classmethod
    def from_stl(cls, path, scale: float = 1.0) -> "Wall":
        """Read an ASCII or binary STL file (lengths multiplied by scale)."""
        data = Path(path).read_bytes()
        tris = _read_stl(data) * scale
        verts, faces = _weld(tris.reshape(-1, 3))
        return cls(verts, faces.reshape(-1, 3))

    @classmethod
    def from_sections(cls, table: ElementTable, s, polygons, closed_ends=False) -> "Wall":
        """Wall from cross-sections along the reference orbit.

        s: positions of the sections (increasing). polygons: one (m, 2)
        array per section, the outline (x, y) in the local frame of the
        reference orbit at s (SAD's x and y), all with the same number of
        vertices m, in the same order. Consecutive sections are joined by
        quadrilaterals (two triangles each); triangle labels are the index of
        the section in front. closed_ends: also close the first and last
        sections with fans (photons stop there).
        """
        s = np.asarray(s, dtype=float)
        polys = [np.asarray(p, dtype=float) for p in polygons]
        m = len(polys[0])
        if any(len(p) != m for p in polys):
            raise ValueError("all sections need the same number of vertices")
        if np.any(np.diff(s) <= 0):
            raise ValueError("sections must be at increasing s")
        verts = []
        for sk, p in zip(s, polys):
            r, ex, ey, _ = reference_frame(table, sk)
            verts.append(r + p[:, :1] * ex + p[:, 1:2] * ey)
        verts = np.vstack(verts)
        faces, labels = [], []
        for k in range(len(s) - 1):
            a0, b0 = k * m, (k + 1) * m
            for j in range(m):
                j1 = (j + 1) % m
                faces.append((a0 + j, a0 + j1, b0 + j1))
                faces.append((a0 + j, b0 + j1, b0 + j))
                labels += [k, k]
        if closed_ends:
            for k, lab in ((0, -1), (len(s) - 1, len(s) - 1)):
                c = len(verts)
                verts = np.vstack([verts, verts[k * m:(k + 1) * m].mean(axis=0)])
                for j in range(m):
                    faces.append((c, k * m + j, k * m + (j + 1) % m))
                    labels.append(lab)
        return cls(verts, np.array(faces), np.array(labels))


def reference_frame(table: ElementTable, s: float):
    """Position and axes (x, y, s) of the reference orbit at s, global frame.

    Inside a bend the reference orbit is an arc in the plane of the rotated
    bend (as in ``global_sources``).
    """
    i = int(np.searchsorted(table.s, s, side="right") - 1)
    i = min(max(i, 0), len(table) - 1)   # last row starting at or before s
    return element_frame(table, i, s)


def unrolled_table(table: ElementTable) -> ElementTable:
    """The table of a ring with its elements repeated in front of s = 0, at
    s - circumference."""
    gap = np.abs(table.geometry[-1, :3] - table.geometry[0, :3]).max()
    if gap > 1e-3:
        raise ValueError(f"the lattice is not a ring: its end is {gap:.3g} m from its start")
    n = len(table) - 1                              # without the row of the end

    def twice(a):
        return np.concatenate([a[:n], a])

    return replace(table, name=table.name[:n] + table.name, type=table.type[:n] + table.type,
                   s=np.concatenate([table.s[:n] - table.s[-1], table.s]),
                   param={k: twice(v) for k, v in table.param.items()},
                   orbit=twice(table.orbit), geometry=twice(table.geometry))


def frame_jumps(table: ElementTable, s0: float, s1: float, tol: float = 1e-6):
    """Places in s0 < s < s1 where the reference frame is not continuous
    (SAD's solenoid entrances and exits, where the axis of the frame changes
    from the design orbit to the solenoid axis): [(s, row before)]. tol: shift
    [m] or change of the axes [rad] that counts."""
    rows = np.nonzero(table.param["L"] > 0)[0]     # markers may carry other frames
    s = table.s[rows]
    out = []
    for k in np.nonzero((s > s0) & (s < s1))[0]:
        if k == 0:
            continue
        a = element_frame(table, rows[k - 1], s[k])
        b = element_frame(table, rows[k], s[k])
        if max(np.abs(p - q).max() for p, q in zip(a, b)) > tol:
            out.append((float(s[k]), int(rows[k - 1])))
    return out


def element_frame(table: ElementTable, i: int, s: float):
    """``reference_frame`` at s, continued from the entrance of row i."""
    g = table.geometry[i]
    r0 = g[:3]
    ex, ey, es = sad_frame(*g[3:6]).T
    L = float(table.param["L"][i])
    t = s - table.s[i]
    if table.type[i] == "BEND" and L > 0 and table.param["ANGLE"][i] != 0:
        h = table.param["ANGLE"][i] / L
        c, sn = math.cos(table.param["ROTATE"][i]), math.sin(table.param["ROTATE"][i])
        eu, ev = c * ex - sn * ey, sn * ex + c * ey
        ca, sa = math.cos(h * t), math.sin(h * t)
        r = r0 + (sa / h) * es + ((ca - 1.0) / h) * eu
        eu_t, es_t = ca * eu + sa * es, ca * es - sa * eu
        ex_t, ey_t = c * eu_t + sn * ev, -sn * eu_t + c * ev
        return r, ex_t, ey_t, es_t
    return r0 + t * es, ex, ey, es


def _read_stl(data: bytes) -> np.ndarray:
    """(n, 3, 3) triangle corners from STL bytes."""
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                      ("a", "<u2")]), count=n, offset=84)
            return rec["v"].astype(float)
    text = data.decode("ascii", errors="replace").split()
    vals = []
    for k, w in enumerate(text):
        if w == "vertex":
            vals.extend(float(v) for v in text[k + 1:k + 4])
    arr = np.array(vals)
    if arr.size == 0 or arr.size % 9:
        raise ValueError("not a valid STL file")
    return arr.reshape(-1, 3, 3)


def _weld(points: np.ndarray, tol: float = 1e-9):
    """Merge equal points; returns (unique vertices, index per point)."""
    key = np.round(points / tol).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return points[first], inverse.reshape(-1)
