"""The wall cut into patches, and the exchange of molecules between them.

``Patches`` groups the triangles of a ``Scene`` into patches: cells of the
position s along the chamber and of the angle around it, separately for surfaces
that face along the chamber (steps, the two sides of a mask) and for each tag and
object. Triangles that are longer than a cell belong to several patches; nothing
is cut, the strip of a triangle between two values of s has a closed-form area
and is sampled directly.

``exchange`` traces rays from points that are uniform on the wall, with the
cosine distribution of molecules leaving a rough surface. The rays from patch i
that land on patch j, times the area each ray stands for, estimate

    G_ij = area of i x (probability that a molecule from i lands next on j).

G is symmetric (reciprocity) and its rows add up to the areas (nothing is lost).
Both hold exactly here: G and its transpose are averaged, and the areas are taken
from the rows. A chamber without pumps and sources therefore has exactly the same
pressure everywhere, whatever the number of rays. G depends on the geometry only:
gases, pumps and sources enter in ``shinku.kiryu.solve``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.stats import qmc

from .._ordered import ordered
from ..kosen.scene import Scene

END = "end"         # tag of the surfaces that close the ends


def close_ends(scene: Scene, tag: str = END, objects=None) -> list[int]:
    """Close the two ends of a chamber made by ``Wall3D.to_scene``: a fan over
    each open rim at the smallest and the largest s. Returns the new objects.
    Choose ends where no side chamber passes. objects: those of one chamber, if the
    scene has several (default: all)."""
    data = scene.vertex_data.get("sxy")
    if not data:
        raise ValueError("the scene has no wall coordinates (Wall3D.to_scene)")
    own = {o: a for o, a in data.items() if objects is None or o in set(objects)}
    lo = min(a[:, 0].min() for a in own.values())
    hi = max(a[:, 0].max() for a in own.values())
    out = []
    for o, local in own.items():
        v, f, _ = scene.parts[scene.objects[o][1]]
        g = scene.objects[o][2] + v @ scene.objects[o][3]
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        key = np.sort(e, axis=1)
        _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
        rim = e[first[count == 1]]                    # edges of one triangle only
        for s in (lo, hi):
            r = rim[np.all(np.abs(local[rim, 0] - s) < 1e-6, axis=1)]
            if len(r) == 0:
                continue
            used, inv = np.unique(r, return_inverse=True)
            inv = inv.reshape(-1, 2)
            pts, loc = g[used], local[used]
            faces = np.column_stack([inv, np.full(len(inv), len(used))])
            n = scene.add_mesh(np.vstack([pts, pts.mean(axis=0)]), faces, tag)
            data[n] = np.vstack([loc, loc.mean(axis=0)])
            out.append(n)
    return out


def _below(t, a, b, c):
    """Part of a triangle's area below the level t; a <= b <= c: levels of
    its corners."""
    with np.errstate(divide="ignore", invalid="ignore"):
        low = (t - a) ** 2 / ((b - a) * (c - a))
        high = 1 - (c - t) ** 2 / ((c - b) * (c - a))
    return np.where(t <= a, 0.0, np.where(t >= c, 1.0, np.where(t < b, low, high)))


def _level(q, a, b, c):
    """Inverse of ``_below``."""
    mid = np.where(c > a, (b - a) / np.where(c > a, c - a, 1.0), 0.0)
    low = a + np.sqrt(np.maximum(q * (b - a) * (c - a), 0.0))
    high = c - np.sqrt(np.maximum((1 - q) * (c - b) * (c - a), 0.0))
    return np.where(q < mid, low, high)


class Patches:
    """Patches of the meshes of a scene.

    s_edges: edges of the cells along the chamber [m]; n_angle: cells around it
    (angle seen from the reference orbit, first cell centred at +x). axis:
    for scenes without wall coordinates (STL, meshes): (origin, direction) of a
    straight axis, s is the position along it. chambers: lists of objects that have
    their own s (two rings that meet at a collision point); by default there is one
    chamber. Perforated plates are not supported yet."""

    def __init__(self, scene: Scene, s_edges, n_angle: int = 8, axis=None, chambers=None):
        self.scene, self.axis = scene, axis
        self.s_edges = np.asarray(s_edges, dtype=float)
        if np.any(np.diff(self.s_edges) <= 0):
            raise ValueError("s_edges must increase")
        self.n_angle = int(n_angle)
        corners, local, tag, obj = [], [], [], []
        data = scene.vertex_data.get("sxy", {})
        self.offset = np.full(len(scene.objects), -1, dtype=np.int64)
        self.chamber = np.zeros(len(scene.objects), dtype=np.int64)
        if chambers is not None:
            if sorted(o for c in chambers for o in c) != list(range(len(scene.objects))):
                raise ValueError("chambers must name every object once")
            for k, c in enumerate(chambers):
                self.chamber[list(c)] = k
        count = 0
        for o, ob in enumerate(scene.objects):
            if ob[0] != "mesh":
                raise NotImplementedError("perforated plates in Kiryu")
            v, f, t = scene.parts[ob[1]]
            g = ob[2] + v @ ob[3]
            if axis is not None:
                q = _along(g, *axis)
            elif o in data:
                q = data[o]
            else:
                raise ValueError("a part without wall coordinates: give the axis")
            self.offset[o] = count
            count += len(f)
            corners.append(g[f])
            local.append(q[f])
            tag.append(t)
            obj.append(np.full(len(f), o))
        self.corners, self.local = np.concatenate(corners), np.concatenate(local)
        self.tag, self.object = np.concatenate(tag), np.concatenate(obj)
        c = self.corners
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        size = np.linalg.norm(n, axis=1)
        self.tri_area = 0.5 * size
        self.normal = n / np.where(size > 0, size, 1.0)[:, None]
        self._strips()
        self._orient()

    # ---- triangles, strips, patches ----

    def _strips(self):
        s, e = self.local[:, :, 0], self.s_edges
        lo, hi = s.min(axis=1), s.max(axis=1)
        nb = len(e) - 1
        k0 = np.clip(np.searchsorted(e, lo + 1e-9, side="right") - 1, 0, nb - 1)
        k1 = np.clip(np.searchsorted(e, hi - 1e-9, side="left") - 1, k0, nb - 1)
        self.first, self.last = k0, k1
        # slope along the chamber, from the triangle's own frame: the height of the
        # normal over the direction in which s grows (0 on a straight pipe)
        along = self._gradient()
        self.facing = np.einsum("ij,ij->i", self.normal, along)
        kind = np.where(self.facing < -0.3, 0, np.where(self.facing > 0.3, 2, 1))
        m = self.local.mean(axis=1)
        width = 2 * np.pi / self.n_angle
        turn = np.floor((np.arctan2(m[:, 2], m[:, 1]) + width / 2) / width).astype(int)
        turn %= self.n_angle
        key = ((self.object * (self.tag.max() + 1) + self.tag) * 3 + kind) * self.n_angle + turn
        self.group = np.unique(key, return_inverse=True)[1]
        n = k1 - k0 + 1
        tri = np.repeat(np.arange(len(n)), n)
        cell = k0[tri] + np.arange(len(tri)) - np.repeat(np.cumsum(n) - n, n)
        a, b, c = np.sort(s, axis=1).T
        flat = c - a < 1e-9
        low = np.where(cell == k0[tri], -np.inf, e[cell])         # ends included
        up = np.where(cell == k1[tri], np.inf, e[cell + 1])
        q0 = np.where(flat[tri], 0.0, _below(low, a[tri], b[tri], c[tri]))
        q1 = np.where(flat[tri], 1.0, _below(up, a[tri], b[tri], c[tri]))
        area = self.tri_area[tri] * (q1 - q0)
        keys = self.group[tri].astype(np.int64) * nb + cell
        ok = area > 0
        self.keys, pid = np.unique(keys[ok], return_inverse=True)
        order = np.argsort(pid, kind="stable")
        self.strip_tri = tri[ok][order]
        self.strip_patch = pid[order]
        self.strip_q = np.stack([q0[ok][order], q1[ok][order]], axis=1)
        self.strip_area = area[ok][order]
        self.flat = flat
        n = len(self.keys)
        self.area = np.bincount(pid, weights=area[ok], minlength=n)
        self.cell = self.keys % nb
        first = np.searchsorted(self.strip_patch, np.arange(n))
        t = self.strip_tri[first]
        self.patch_tag, self.patch_angle = self.tag[t], turn[t] * width
        self.patch_object, self.patch_kind = self.object[t], kind[t] - 1
        # numbers of the pieces of chamber (cells of s, separately for each chamber)
        self.piece = np.unique(self.chamber[self.patch_object] * nb + self.cell,
                               return_inverse=True)[1]

    def _gradient(self):
        """Unit direction of growing s of the wall coordinates at each triangle."""
        out = np.zeros((len(self.corners), 3))
        for o in np.unique(self.object):
            i = np.nonzero(self.object == o)[0]
            c, q = self.corners[i], self.local[i]
            # rows of the frame from the two edges: solve E = L F with s, x, y
            e = np.stack([c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]], axis=1)
            d = np.stack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]], axis=1)
            n, m = np.cross(e[:, 0], e[:, 1]), np.cross(d[:, 0], d[:, 1])
            E = np.concatenate([e, n[:, None]], axis=1)
            D = np.concatenate([d, m[:, None]], axis=1)       # rotation: the same in both frames
            good = np.abs(np.linalg.det(D)) > 1e-300
            F = np.zeros_like(E)
            F[good] = np.linalg.solve(D[good], E[good])       # E = D F, rows of F: s, x, y axes
            size = np.linalg.norm(F[:, 0], axis=1)
            out[i] = F[:, 0] / np.where(size > 0, size, 1.0)[:, None]
        return out

    def _orient(self, n=2000):
        """Turn the normals towards the gas: for tubes and their ends from the wall
        coordinates, for other meshes the side from which more rays hit something
        (the ends must be closed)."""
        rng = np.random.default_rng(0)
        self.sign = np.ones(len(self.scene.objects))
        tubes = self.scene.vertex_data.get("sxy", {}) if self.axis is None else {}
        for o in range(len(self.scene.objects)):
            i = np.nonzero(self.object == o)[0]
            if o in tubes:
                q = self.local[i]
                n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) / 2      # (s, x, y): right-handed
                m = q.mean(axis=1)
                out = np.sum(n[:, 1:] * (m[:, 1:] - m[:, 1:].mean(axis=0)))  # 2 x volume, open ends
                if abs(out) > 1e-6 * np.abs(n).sum() * np.ptp(m[:, 1:], axis=0).max():
                    self.sign[o] = -np.sign(out)
                else:                                       # a flat end: towards the other end
                    s = self.local[self.chamber[self.object] == self.chamber[o], :, 0]
                    first = m[0, 0] < 0.5 * (s.min() + s.max())
                    self.sign[o] = np.sign(n[:, 0].sum()) * (1 if first else -1)
                continue
            w = np.cumsum(self.tri_area[i])
            t = i[np.minimum(np.searchsorted(w, rng.random(n) * w[-1]), len(i) - 1)]
            u = rng.random((n, 4))
            p = self._inside(t, u[:, 0], u[:, 1])
            d = _cosine(self.normal[t], u[:, 2], u[:, 3])
            hits = [np.mean(self.scene.trace(p + 1e-9 * g * d, g * d).object >= 0)
                    for g in (1.0, -1.0)]
            if max(hits) - min(hits) < 0.05:
                warnings.warn(f"object {o}: the side of the gas is not clear", stacklevel=3)
            self.sign[o] = 1.0 if hits[0] >= hits[1] else -1.0

    def _inside(self, tri, a, b):
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        c = self.corners[tri]
        return c[:, 0] + a[:, None] * (c[:, 1] - c[:, 0]) + b[:, None] * (c[:, 2] - c[:, 0])

    def __len__(self):
        return len(self.keys)

    @property
    def s(self):
        """Middle of the cell of each patch [m]."""
        return 0.5 * (self.s_edges[self.cell] + self.s_edges[self.cell + 1])

    def find(self, obj, tri, u, v):
        """Patch of hits on the scene (-1: no hit)."""
        ok = np.asarray(obj) >= 0
        out = np.full(len(ok), -1, dtype=np.int64)
        t = self.offset[np.asarray(obj)[ok]] + np.asarray(tri)[ok]
        q = self.local[t, :, 0]
        a, b = np.asarray(u)[ok], np.asarray(v)[ok]
        out[ok] = self.find_s(t, (1 - a - b) * q[:, 0] + a * q[:, 1] + b * q[:, 2])
        return out

    def find_s(self, t, s):
        """Patch at the position s of the triangles t (counted over all objects)."""
        k = np.clip(np.searchsorted(self.s_edges, s, side="right") - 1, self.first[t], self.last[t])
        key = self.group[t].astype(np.int64) * (len(self.s_edges) - 1) + k
        i = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        return np.where(self.keys[i] == key, i, -1)

    def points(self, strip, x, y):
        """Points uniform on strips from uniform numbers x, y: position,
        triangle, barycentric coordinates."""
        t = self.strip_tri[strip]
        q0, q1 = self.strip_q[strip].T
        q = q0 + x * (q1 - q0)
        s = self.local[t, :, 0]
        o = np.argsort(s, axis=1)
        a, b, c = np.take_along_axis(s, o, axis=1).T
        z = _level(q, a, b, c)
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.clip(np.where(c > a, (z - a) / (c - a), 0), 0, 1)         # on the edge a-c
            low = np.clip(np.where(b > a, (z - a) / (b - a), 0), 0, 1)         # on a-b
            high = np.clip(np.where(c > b, (z - b) / (c - b), 0), 0, 1)        # on b-c
        up = z >= b
        # weights of the corners a, b, c at both ends of the chord
        p = np.stack([1 - far, np.zeros(len(t)), far], axis=1)
        r = np.where(up[:, None], np.stack([np.zeros(len(t)), 1 - high, high], axis=1),
                     np.stack([1 - low, low, np.zeros(len(t))], axis=1))
        w = p + y[:, None] * (r - p)
        flat = self.flat[t]
        if flat.any():          # no extent in s: the plain way
            g = np.sqrt(x[flat])
            w[flat] = np.stack([1 - g, g * (1 - y[flat]), g * y[flat]], axis=1)
        bary = np.empty_like(w)
        np.put_along_axis(bary, o, w, axis=1)
        return np.einsum("ij,ijk->ik", bary, self.corners[t]), t, bary

    def valid(self, tri, bary):
        """Points that are really wall: not inside another member of a union."""
        ok = np.ones(len(tri), dtype=bool)
        obj = self.object[tri]
        for objs, test in self.scene.unions:
            m = np.nonzero(np.isin(obj, objs))[0]
            if len(m):
                ok[m] = ~test(self.scene, obj[m], tri[m] - self.offset[obj[m]], bary[m, 1],
                              bary[m, 2])
        return ok

    def select(self, s=None, angle=None, tag=None, kind=None, chamber=None):
        """Mask over the strips: part of the wall with the triangle's centre
        inside the ranges. s: (s0, s1) [m]; angle: (a0, a1) [deg], from a0
        counterclockwise to a1; tag: name; kind: 0 along the chamber, -1 or 1
        facing it (steps); chamber: number."""
        t = self.strip_tri
        m = np.ones(len(t), dtype=bool)
        if s is not None:
            m &= (self.s[self.strip_patch] > s[0]) & (self.s[self.strip_patch] < s[1])
        if angle is not None:
            c = self.local.mean(axis=1)
            phi = np.degrees(np.arctan2(c[:, 2], c[:, 1]))[t]
            m &= (phi - angle[0]) % 360.0 <= angle[1] - angle[0]
        if tag is not None:
            if tag not in self.scene.tags:
                raise KeyError(f"no surface has the tag {tag!r}")
            m &= self.tag[t] == self.scene.tags[tag]
        if kind is not None:
            m &= self.patch_kind[self.strip_patch] == kind
        if chamber is not None:
            m &= self.chamber[self.object[t]] == chamber
        return m


def _along(points, origin, direction):
    """(s, x, y) of points relative to a straight axis."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    ex = ref - (ref @ d) * d
    ex /= np.linalg.norm(ex)
    q = np.asarray(points) - np.asarray(origin, dtype=float)
    return np.stack([q @ d, q @ ex, q @ np.cross(d, ex)], axis=1)


def _cosine(normal, x, y):
    """Directions with the cosine distribution about the normals."""
    r, phi = np.sqrt(x), 2 * np.pi * y
    ref = np.where(np.abs(normal[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    a = np.cross(normal, ref)
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(normal, a)
    return ((r * np.cos(phi))[:, None] * a + (r * np.sin(phi))[:, None] * b
            + np.sqrt(np.maximum(1 - x, 0.0))[:, None] * normal)


@dataclass
class Exchange:
    """Result of ``exchange``."""

    patches: Patches
    G: sparse.csr_matrix       # [m^2]
    area: np.ndarray           # rows of G [m^2]
    lost: float                # part of the rays that hit nothing
    n_rays: int
    flight: np.ndarray = None  # area times mean distance to the next wall [m^3]; sum: 4 volumes


def _metal_matrix(rows, cols, area, n_rays, n):
    """Count integer transitions on Metal and replay per-row FP64 sums."""
    from .. import _metal

    if not len(rows):
        return sparse.csr_matrix((n, n))
    first = int(rows.min())
    height = int(rows.max()) - first + 1
    if height*n > 4194304 or len(rows) > 8000000:
        raise ValueError("reduce exchange batch for Metal transition counts")
    keys = np.asarray((rows - first)*n + cols, dtype=np.uint32)
    counts = _metal.transitions(keys, height*n).reshape(height, n)
    if counts.sum() != len(rows):
        raise ArithmeticError("incomplete Metal transition count")
    i, j = counts.nonzero()
    multiplicity = counts[i, j]
    # COO -> CSR adds identical weights for duplicates. Repeated addition
    # preserves its rounding, unlike a single count * weight multiplication.
    weight = area[first:first+height] / n_rays
    width = int(multiplicity.max())
    if height*width > 8000000:
        raise ValueError("reduce exchange batch for weight replay")
    partial = np.cumsum(np.broadcast_to(weight[:, None], (height, width)), axis=1)
    values = partial[i, multiplicity-1]
    return sparse.csr_matrix((values, (i+first, j)), shape=(n, n))


def exchange(patches: Patches, n_rays: int = 4096, seed: int = 1,
             batch: int = 4_000_000, *, workers: int = 1, counts="cpu") -> Exchange:
    """The matrix G (module docstring). n_rays: rays from each patch.

    workers processes batches in parallel with ordered reduction. Each worker
    can hold a full batch. Set OMP_NUM_THREADS=1 for outer parallelism.
    counts="metal" requests GPU histogramming; "auto" permits CPU fallback.
    Scene selection and histogramming are independent.
    """
    if counts not in ("cpu", "metal", "auto"):
        raise ValueError("counts must be cpu, metal or auto")
    p, n = patches, len(patches)
    m = int(np.ceil(np.log2(max(n_rays, 2))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = qmc.Sobol(5, seed=seed).random(2**m)[:n_rays]
    rng = np.random.default_rng(seed)
    start = np.searchsorted(p.strip_patch, np.arange(n))
    cum = np.r_[0.0, np.cumsum(p.strip_area)]
    G = sparse.csr_matrix((n, n))
    lost = total = 0.0
    flight = np.zeros(n)
    step = max(1, batch // n_rays)
    if workers != 1 and p.scene._core is None:
        p.scene._build()

    def jobs():
        for k in range(0, n, step):
            i = np.arange(k, min(k + step, n))
            yield i, rng.random((len(i), 1, 5))

    def trace(job):
        i, offset = job
        u = ((base[None] + offset) % 1.0).reshape(-1, 5)
        row = np.repeat(i, n_rays)
        end = np.r_[start, len(p.strip_patch)]
        at = cum[start[row]] + u[:, 0] * (cum[end[row + 1]] - cum[start[row]])
        strip = np.clip(np.searchsorted(cum, at, side="right") - 1, start[row], end[row + 1] - 1)
        # the place inside the strip from the rest of the same number
        x, t, bary = p.points(strip, u[:, 1], u[:, 2])
        ok = p.valid(t, bary)
        x, t, row, u = x[ok], t[ok], row[ok], u[ok]
        normal = p.normal[t] * p.sign[p.object[t]][:, None]
        d = _cosine(normal, u[:, 3], u[:, 4])
        h = p.scene.trace(x + 1e-9 * normal, d)
        j = p.find(h.object, h.prim, h.u, h.v)
        w = p.area[row] / n_rays
        hit = j >= 0
        path = (w * h.t)[hit]
        rows, cols = row[hit], j[hit]
        distance = tuple(0.5 * np.bincount(idx, weights=path, minlength=n) for idx in (rows, cols))
        matrix = None
        if counts == "metal" or (counts == "auto" and len(rows) >= 65536):
            try:
                matrix = _metal_matrix(rows, cols, p.area, n_rays, n)
            except (ImportError, AttributeError, ValueError, RuntimeError, ArithmeticError, MemoryError):
                if counts == "metal":
                    raise
        if matrix is None:
            matrix = sparse.coo_matrix((w[hit], (rows, cols)), shape=(n, n)).tocsr()
        return w[~hit].sum(), w.sum(), distance, matrix

    for missing, weight, distance, matrix in ordered(trace, jobs(), workers):
        lost += missing
        total += weight
        for v in distance:
            flight += v
        G = G + matrix
    lost = float(lost / total)
    if lost > 1e-3:
        warnings.warn(f"{100 * lost:.2g}% of the molecules leave through openings of the scene: "
                      "close its ends (close_ends)", stacklevel=2)
    G = (0.5 * (G + G.T)).tocsr()
    return Exchange(p, G, np.asarray(G.sum(axis=1)).ravel(), lost, n * n_rays, flight)
