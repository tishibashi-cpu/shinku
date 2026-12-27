"""Meshes of a wall cut at places s, for parts with their own surface and for pieces of a
chamber."""

from __future__ import annotations

import numpy as np

from .scene import Scene
from .wall3d import _UnionTest

SNAP = 1e-7         # [m] corners closer to a cut are taken to lie on it


def cut_mesh(vertices, local, faces, places):
    """Cut triangles where their first wall coordinate s crosses the places. Returns
    (vertices, local, faces, parent triangle). Triangles that share an edge share the new
    corners, so that a closed mesh stays closed; nothing moves."""
    points = _Points(np.asarray(vertices, dtype=float), np.asarray(local, dtype=float))
    f, places = np.asarray(faces), np.unique(places)
    done, todo = [], [(f, np.arange(len(f)), 0, len(places))]
    while todo:                     # the middle place first, then each side with its own places
        f, parent, i, j = todo.pop()
        if i == j or len(f) == 0:
            done.append((f, parent))
            continue
        mid = (i + j) // 2
        f, parent = _cut(points, f, parent, places[mid])
        d = points.q[f, 0] - places[mid]
        left = d.min(axis=1) < -SNAP
        todo += [(f[left], parent[left], i, mid), (f[~left], parent[~left], mid + 1, j)]
    f, parent = (np.concatenate(x) for x in zip(*done))
    return points.v[:points.n], points.q[:points.n], f, parent


class _Points:
    """Corners with room for more: v in space, q along the wall."""

    def __init__(self, v, q):
        self.v, self.q, self.n = v, q, len(v)

    def add(self, v, q) -> int:
        """Number of the first of the new ones."""
        n, m = self.n, self.n + len(v)
        if m > len(self.v):
            room = np.zeros((max(m, 3 * n // 2) - n, 3))
            self.v, self.q = np.vstack([self.v[:n], room]), np.vstack([self.q[:n], room])
        self.v[n:m], self.q[n:m], self.n = v, q, m
        return n


def _cut(points, f, parent, s0):
    """The faces with those that cross s0 cut there."""
    d = points.q[f, 0] - s0
    side = np.where(np.abs(d) < SNAP, 0.0, np.sign(d))
    cross = (side.min(axis=1) < 0) & (side.max(axis=1) > 0)
    if not cross.any():
        return f, parent
    g, sg, pg = f[cross], side[cross], parent[cross]
    # turn each triangle so that corner 0 is alone on its side, or lies on the cut
    on = np.any(sg == 0, axis=1)
    alone = np.where(np.sum(sg, axis=1) > 0, np.argmin(sg, axis=1), np.argmax(sg, axis=1))
    first = np.where(on, np.argmax(sg == 0, axis=1), alone)
    k = (first[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(g, k, axis=1).T
    edges = np.concatenate([np.stack([b, c], 1)[on], np.stack([a, b], 1)[~on],
                            np.stack([a, c], 1)[~on]])
    edges = np.sort(edges, axis=1)
    used, inv = np.unique(edges, axis=0, return_inverse=True)
    v0, v1 = points.v[used.T]
    q0, q1 = points.q[used.T]
    w = ((q0[:, 0] - s0) / (q0[:, 0] - q1[:, 0]))[:, None]
    new = (1 - w) * q0 + w * q1
    new[:, 0] = s0
    inv = inv.ravel() + points.add((1 - w) * v0 + w * v1, new)
    n, m = int(on.sum()), int((~on).sum())
    x, ab, ac = inv[:n], inv[n:n + m], inv[n + m:]
    f = np.concatenate([f[~cross], np.stack([a[on], b[on], x], 1), np.stack([a[on], x, c[on]], 1),
                        np.stack([a[~on], ab, ac], 1), np.stack([ab, b[~on], c[~on]], 1),
                        np.stack([ab, c[~on], ac], 1)])
    return f, np.concatenate([parent[~cross], pg[on], pg[on], pg[~on], pg[~on], pg[~on]])


def cut_scene(scene: Scene, places, s_range=None):
    """A copy of a scene made by ``Wall3D.to_scene``, cut at the places. s_range: only
    what lies between two of them. Returns (scene, object map, triangle maps): the old number
    of each object, and for each the old number of its triangles."""
    out = Scene()
    out.tags = dict(scene.tags)
    objects, parents = [], []
    for o, local in scene.vertex_data["sxy"].items():
        ob = scene.objects[o]
        v, f, t = scene.parts[ob[1]]
        v, q, f, old = cut_mesh(ob[2] + v @ ob[3], local, f, places)
        if s_range is not None:
            m = q[f, 0].mean(axis=1)
            keep = (m >= s_range[0] - SNAP) & (m <= s_range[1] + SNAP)
            f, old = f[keep], old[keep]
            if len(f) == 0:
                continue
            used, inv = np.unique(f, return_inverse=True)
            v, q, f = v[used], q[used], inv.reshape(-1, 3)
        n = out.add_mesh(v, f, t[old])
        out.vertex_data.setdefault("sxy", {})[n] = q
        if o in scene.chambers:
            out.chambers[n] = scene.chambers[o]
        objects.append(o)
        parents.append(old)
    new = {o: n for n, o in enumerate(objects)}
    for objs, test in scene.unions:
        if not isinstance(test, _UnionTest):
            raise NotImplementedError("only unions of wall files can be cut")
        rings = {new[o]: r for o, r in test.rings_of.items() if o in new}
        if len(rings) > 1:
            out.add_union(list(rings), _UnionTest(test.wall, rings))
    return out, np.array(objects), parents
