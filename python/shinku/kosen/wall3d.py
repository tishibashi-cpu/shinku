"""Reader and writer of synrad3d wall files (``&place`` and ``&shape_def`` namelists).

Implemented from the format description in the synrad3d and Bmad manuals
(no code of either is used):

* a section is placed at s with "<sub_chamber>:<shape>@<START|END>";
  sub-chambers with START and END are tubes between those sections, the
  one with a blank name runs through the whole file; the chamber is the
  union of the sub-chambers;
* a shape is a list of vertices (x, y, radius_x, radius_y, tilt) relative
  to its origin r0 (or absolute), counter-clockwise; the segment before a
  vertex is straight, a circular arc (radius_x) or an elliptic arc
  (radius_x, radius_y, tilt); the centre of an arc is the solution nearer
  to the origin for positive radii and the farther one for negative radii;
  vertices only in y >= 0 (or x >= 0, or the first quadrant) are mirrored;
  a single vertex with a radius is an ellipse centred on it, without one a
  rectangle;
* between two sections, at a polar angle theta about the origin (itself
  interpolated linearly), the wall radius is the linear interpolation in s
  of the radii of the two sections at theta.

``Wall3D.to_scene`` builds one triangle mesh per sub-chamber tube: rings
of points at the sections (and, inside bends, at intermediate positions so
that the curved reference orbit is followed within ``tol``), joined so that
the mesh is closed between neighbouring rings. Points on a ring sit on the
exact outline; between rings the surface is the linear interpolation at
fixed angle, as in synrad3d. Hits on a sub-chamber's wall inside another
sub-chamber are skipped (the union).
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..sad.export import ElementTable
from .scene import Scene
from .wall import element_frame, frame_jumps, reference_frame, unrolled_table

TWO_PI = 2 * math.pi
S_TOL = 1e-7               # [m], for positions at the ends of a tube


# ---- shapes -----------------------------------------------------------------

def _arc(a, b, rx, ry, tilt, step):
    """Points strictly between a and b on the arc of a circle (ry = 0) or
    ellipse; centre nearer the origin for rx > 0, farther for rx < 0."""
    sign = 1.0 if rx > 0 else -1.0
    rx = abs(rx)
    ry = abs(ry) if ry != 0 else rx
    c, s = math.cos(tilt), math.sin(tilt)
    rot = np.array([[c, s], [-s, c]])            # global -> ellipse axes
    scale = np.array([1.0, rx / ry])
    pa, pb = rot @ a * scale, rot @ b * scale     # circle of radius rx
    o = rot @ np.zeros(2) * scale
    mid, d = 0.5 * (pa + pb), pb - pa
    half = 0.5 * np.hypot(*d)
    if half == 0:
        return np.zeros((0, 2))
    h = math.sqrt(max(rx * rx - half * half, 0.0))
    nrm = np.array([-d[1], d[0]]) / (2 * half)
    cands = [mid + h * nrm, mid - h * nrm]
    dist = [np.hypot(*(q - o)) for q in cands]
    ctr = cands[int(np.argmin(dist))] if sign > 0 else cands[int(np.argmax(dist))]
    fa = math.atan2(*(pa - ctr)[::-1])
    fb = math.atan2(*(pb - ctr)[::-1])
    df = (fb - fa + math.pi) % TWO_PI - math.pi   # the shorter arc
    n = max(int(math.ceil(abs(df) / step)), 1)
    f = fa + df * np.arange(1, n) / n
    pts = ctr + rx * np.stack([np.cos(f), np.sin(f)], axis=1)
    return (pts / scale) @ rot                    # back: rot.T applied to rows


def _polyline(verts, closed, step):
    """Points from vertex 0 to the last (closing back to vertex 0 if
    closed); the segment before vertex i uses its radii."""
    out = [verts[0, :2]]
    n = len(verts)
    for i in list(range(1, n)) + ([0] if closed else []):
        a, b = verts[i - 1, :2], verts[i, :2]
        if verts[i, 2] != 0:
            out.extend(_arc(a, b, verts[i, 2], verts[i, 3], verts[i, 4], step))
        if not (closed and i == 0):
            out.append(b)
    return np.array(out, dtype=float)


def _dedupe(p, tol=1e-12):
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > tol]
    p = p[keep]
    if len(p) > 1 and np.hypot(*(p[-1] - p[0])) <= tol:
        p = p[:-1]
    return p


@dataclass
class Shape:
    """A cross section as in a synrad3d wall file: points and arcs around the origin r0. One quadrant or
    one half is completed by reflection."""

    name: str
    verts: np.ndarray                  # (k, 5): x, y, radius_x, radius_y, tilt
    r0: np.ndarray = field(default_factory=lambda: np.zeros(2))
    absolute: bool = False
    _polar: tuple = field(default=None, repr=False)

    def outline(self, step=math.radians(2.0)) -> np.ndarray:
        """Closed counter-clockwise outline (m, 2) relative to the origin r0,
        with arcs sampled every `step` radians of their own angle."""
        v = np.array(self.verts, dtype=float).reshape(-1, 5)
        if self.absolute:
            v[:, :2] -= self.r0
        if len(v) == 1 and v[0, 2] != 0:
            rx, ry = abs(v[0, 2]), abs(v[0, 3]) or abs(v[0, 2])
            f = np.arange(0, TWO_PI, step)
            c, s = math.cos(v[0, 4]), math.sin(v[0, 4])
            e = np.stack([rx * np.cos(f), ry * np.sin(f)], axis=1)
            return v[0, :2] + e @ np.array([[c, s], [-s, c]])
        x, y = v[:, 0], v[:, 1]
        if np.all(x >= 0) and np.all(y >= 0):           # first quadrant
            q = _polyline(v, False, step)
            half = np.vstack([q, (q * [-1, 1])[::-1]])
            p = np.vstack([half, (half * [1, -1])[::-1]])
        elif np.all(y >= 0):                             # mirror about x
            q = _polyline(v, False, step)
            p = np.vstack([q, (q * [1, -1])[::-1]])
        elif np.all(x >= 0):                             # mirror about y
            q = _polyline(v, False, step)
            p = np.vstack([q, (q * [-1, 1])[::-1]])
        else:
            p = _polyline(v, True, step)
        return _dedupe(p)

    def polar(self):
        """(angles, points): outline points sorted by angle about the origin."""
        if self._polar is None:
            p = self.outline()
            a = np.mod(np.arctan2(p[:, 1], p[:, 0]), TWO_PI)
            o = np.argsort(a, kind="stable")
            self._polar = (a[o], p[o])
        return self._polar

    def radius(self, theta) -> np.ndarray:
        """Distance from the origin to the outline at polar angles theta."""
        a, p = self.polar()
        th = np.mod(np.asarray(theta, dtype=float), TWO_PI)
        k = np.searchsorted(a, th, side="right")          # segment p[k-1] -> p[k]
        p0 = p[(k - 1) % len(p)]
        p1 = p[k % len(p)]
        d = p1 - p0
        u = np.stack([np.cos(th), np.sin(th)], axis=-1)
        num = p0[..., 0] * d[..., 1] - p0[..., 1] * d[..., 0]
        den = u[..., 0] * d[..., 1] - u[..., 1] * d[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = num / den
        bad = ~np.isfinite(r) | (r <= 0)
        if np.any(bad):
            r = np.where(bad, np.hypot(p0[..., 0], p0[..., 1]), r)
        return r


@dataclass
class Section:
    """A cross section placed at s."""

    s: float
    name: str
    sub: str
    shape: str
    edge: str        # "", "START" or "END"


# ---- parsing ----------------------------------------------------------------

def _strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        if "!" not in line:
            out.append(line)
            continue
        q = None
        for i, ch in enumerate(line):
            if q:
                if ch == q:
                    q = None
            elif ch in "\"'":
                q = ch
            elif ch == "!":
                line = line[:i]
                break
        out.append(line)
    return "\n".join(out)


_END = re.compile(r""""[^"]*"|'[^']*'|/|&end""", re.I)


def _namelists(text: str):
    """(name, body) of every &name ... / block (a / inside quotes is text)."""
    text = _strip_comments(text)
    i, n = 0, len(text)
    while True:
        i = text.find("&", i)
        if i < 0:
            return
        m = re.match(r"&(\w+)", text[i:])
        j = i + m.end()
        end = _END.search(text, j)
        while end and end.group()[0] in "\"'":          # quoted text
            end = _END.search(text, end.end())
        k = end.start() if end else n
        yield m.group(1).lower(), text[j:k]
        i = k + 1


_TOKEN = re.compile(r'"[^"]*"|\'[^\']*\'|[^,\s]+')


def _assignments(body: str) -> dict:
    keys = list(re.finditer(r"([A-Za-z_]\w*(?:\(\s*\d+\s*\))?)\s*=", _mask_quotes(body)))
    out = {}
    for m, nxt in zip(keys, keys[1:] + [None]):
        val = body[m.end():nxt.start() if nxt else len(body)]
        out[re.sub(r"\s", "", m.group(1)).lower()] = _TOKEN.findall(val)
    return out


def _mask_quotes(s: str) -> str:
    return re.sub(r'"[^"]*"|\'[^\']*\'', lambda m: "_" * len(m.group(0)), s)


def _unquote(t: str) -> str:
    return t[1:-1] if t[:1] in "\"'" else t


def _num(t: str) -> float:
    return float(t.lower().replace("d", "e"))


_UP = re.compile(r"^[ \t]*![ \t]*up[ \t]*=[ \t]*([+-]y)\b", re.M | re.I)


_JOINT = re.compile(r"""^[ \t]*![ \t]*joint[ \t]*=[ \t]*([-+.\deEdD]+)[ \t]*"""
                    r"""(?:,[ \t]*"([^"\n]*)")?""", re.M | re.I)


def check_up(up):
    """Raise ``ValueError`` unless up is "+y", "-y" or None."""
    if up not in (None, "+y", "-y"):
        raise ValueError(f"up must be '+y', '-y' or None, not {up!r}")


def lattice_sign(up) -> int:
    """+1 if the lattice's +y points up in the real chamber, -1 if down."""
    if up not in ("+y", "-y"):
        raise ValueError(f"the lattice's up must be '+y' or '-y', not {up!r}")
    return 1 if up == "+y" else -1


def _frame_text(up) -> str:
    """What x, y, s of a wall file mean, as comment lines."""
    side = {"-y": "right", "+y": "left"}.get(up)
    return "\n".join([
        "Coordinates: x, y, s [m] of the lattice, right-handed, relative to the reference orbit.",
        f"Seen along +s with up at the top, +x points to the {side} and +y points "
        f"{'down' if up == '-y' else 'up'}." if up else
        "The direction of up is not given (usual for SAD: up = -y, +x to the right seen along +s).",
        *([f"up = {up}"] if up else [])])


class Wall3D:
    """Sections and shapes of a wall, in x, y, s of the lattice. up: which
    of "+y" and "-y" points up in the real chamber, or None if not known. It
    changes no calculation; it is written to files as a comment (``! up =
    -y``) and read back, and tells ``shinku.kosen.view`` how to draw.
    joints: places [(s, name)] where two flanges meet, for
    ``shinku.kosen.joints``; in files they are comments too (``! joint = 12.3,
    "name"``), which synrad3d ignores."""

    def __init__(self, sections, shapes, up=None, joints=()):
        check_up(up)
        self.joints = sorted((float(s), str(name)) for s, name in joints)
        self.sections = sorted(sections, key=lambda x: x.s)
        self.shapes = shapes
        self.up = up

    @classmethod
    def read(cls, path) -> "Wall3D":
        """Read a wall file."""
        return cls.parse(Path(path).read_text(errors="replace"))

    @classmethod
    def parse(cls, text: str) -> "Wall3D":
        """Read the text of a wall file."""
        sections, shapes, surfaces = [], {}, 0
        for name, body in _namelists(text):
            a = _assignments(body)
            if name == "place":
                t = a.get("section")
                if not t or len(t) < 3:
                    raise ValueError(f"bad &place: {body.strip()}")
                if len(t) > 3:
                    raise NotImplementedError("multi_place repeat counts are not supported")
                surfaces += "surface" in a
                sid = _unquote(t[2])
                sub, _, rest = sid.rpartition(":") if ":" in sid else ("", "", sid)
                shp, _, edge = rest.partition("@")
                sections.append(Section(_num(t[0]), _unquote(t[1]), sub, shp, edge.upper()))
            elif name == "shape_def":
                nm = _unquote(a["name"][0])
                vs = sorted((int(re.search(r"\d+", k).group()), v) for k, v in a.items()
                            if k.startswith("v("))
                verts = np.zeros((len(vs), 5))
                for row, (_, v) in enumerate(vs):
                    vals = [_num(x) for x in v]
                    verts[row, :len(vals)] = vals
                r0 = np.array([_num(x) for x in a.get("r0", ["0", "0"])][:2] + [0.0] * 0)
                absolute = bool(a.get("absolute_vertices")) and \
                    a["absolute_vertices"][0].strip(".").upper().startswith("T")
                shapes[nm] = Shape(nm, verts, r0 if len(r0) == 2 else np.zeros(2), absolute)
            elif name in ("multi_place", "subchamber_branch"):
                raise NotImplementedError(f"&{name} is not supported")
        if surfaces:
            warnings.warn(f"the surface given for {surfaces} sections is ignored: the whole "
                          "wall gets one surface", stacklevel=3)
        missing = {x.shape for x in sections} - set(shapes)
        if missing:
            raise ValueError(f"shapes not defined: {sorted(missing)[:5]}")
        up = {m.lower() for m in _UP.findall(text)}
        if len(up) > 1:
            raise ValueError("the file gives both up = +y and up = -y")
        joints = [(_num(m[0]), m[1]) for m in _JOINT.findall(text)]
        return cls(sections, shapes, up.pop() if up else None, joints)

    def to_text(self, title: str = "") -> str:
        """The wall as a synrad3d wall file; ``parse`` gives it back. Comments
        at the top say what the coordinates are."""
        def q(x):
            if '"' in x or "\n" in x:
                raise ValueError(f"name {x!r} cannot be written")
            return f'"{x}"'

        def num(x):
            return repr(float(x) + 0.0)

        out = [("! " + t).rstrip() for t in (title + "\n" + _frame_text(self.up)).splitlines()
               if t or title]
        out += [f"! joint = {num(s)}, {q(name)}" for s, name in self.joints]
        for x in self.sections:
            sid = (x.sub + ":" if x.sub else "") + x.shape + ("@" + x.edge if x.edge else "")
            out.append(f"&place section = {num(x.s)}, {q(x.name)}, {q(sid)} /")
        for n in dict.fromkeys(x.shape for x in self.sections):
            shp = self.shapes[n]
            out += ["", "&shape_def", f"  name = {q(n)}",
                    f"  r0 = {num(shp.r0[0])}, {num(shp.r0[1])}"]
            if shp.absolute:
                out.append("  absolute_vertices = T")
            for i, v in enumerate(np.asarray(shp.verts, dtype=float).reshape(-1, 5), 1):
                k = max(2, int(np.max(np.nonzero(v)[0], initial=0)) + 1)
                out.append(f"  v({i}) = " + ", ".join(num(t) for t in v[:k]))
            out.append("/")
        return "\n".join(out) + "\n"

    def write(self, path, title: str = ""):
        """Write a synrad3d wall file; title lines become comments."""
        text = self.to_text(title)
        Path(path).write_text(text)

    # ---- sub-chambers ---------------------------------------------------------

    def tubes(self):
        """(sub-chamber name, [sections]) of every tube: START..END runs, and
        one run over all sections for sub-chambers without START/END."""
        out = []
        for sub in dict.fromkeys(x.sub for x in self.sections):
            secs = [x for x in self.sections if x.sub == sub]
            if not any(x.edge for x in secs):
                out.append((sub, secs))
                continue
            run = None
            for x in secs:
                if x.edge == "START":
                    if run is not None:
                        raise ValueError(f"nested START in sub-chamber {sub!r} at s = {x.s}")
                    run = [x]
                elif run is None:
                    raise ValueError(
                        f"sub-chamber {sub!r}: the section at s = {x.s} is outside START to END"
                        " (a sub-chamber across the end of a ring is not supported)")
                else:
                    run.append(x)
                    if x.edge == "END":
                        out.append((sub, run))
                        run = None
            if run is not None:
                raise ValueError(f"sub-chamber {sub!r}: START at s = {run[0].s} without END")
        return out

    def unrolled(self, length=None) -> "Wall3D":
        """The wall of a ring with its repetition at s - length in front of
        s = 0. length: circumference (default: the end of the main chamber).
        Returns the wall itself if its main chamber does not start at 0."""
        main = [q for q in self.sections if not q.sub]
        if not main or abs(main[0].s) > S_TOL or main[-1].s <= S_TOL:
            return self
        length = main[-1].s if length is None else float(length)
        if abs(main[-1].s - length) > 0.01:
            raise ValueError(f"the main chamber ends at s = {main[-1].s:g}, not at the "
                             f"circumference {length:g}")
        before = [replace(q, s=min(q.s - length, 0.0)) for q in self.sections]
        # one section where the ends meet, unless the wall has a step there
        after = [q for q in self.sections if q is not main[0] or q.shape != main[-1].shape]
        joints = [(min(s - length, 0.0), n) for s, n in self.joints] + self.joints
        return Wall3D(before + after, self.shapes, self.up, joints)

    # ---- triangles --------------------------------------------------------------

    def to_scene(self, table: ElementTable, scene: Scene = None, s_range=None,
                 n_theta: int = 360, tol: float = 1e-5, tol_shape: float = 2e-4,
                 tag: str = "wall") -> Scene:
        """Add the sub-chamber tubes to a scene (one mesh each, in SAD's
        global frame); returns the scene. s_range: only the part of the
        wall between these positions; in a ring it may start below 0 (the
        end of the ring, at s - circumference; hits there have negative s).
        tol [m]: largest deviation of the
        triangles from the curved reference orbit inside bends. tol_shape
        [m]: largest deviation from the ruled surface between sections of
        different shape (intermediate rings, at most 64 per pair of
        sections); wall files made from CAD are rarely more precise.
        Where the reference frame jumps (the ends of a solenoid region in
        SAD) the wall, given relative to it, has a step at that place.
        The wall's own coordinates (s, x, y) of hits are given by
        ``scene.interpolate("sxy", object, prim, u, v)``."""
        scene = Scene() if scene is None else scene
        objs, rings_of = [], {}
        wall = self
        if s_range is not None:
            if not s_range[0] < s_range[1]:
                raise ValueError(f"the range {s_range[0]:g} to {s_range[1]:g} is empty")
            if s_range[0] < -S_TOL and self.sections and self.sections[0].s >= -S_TOL:
                wall = self.unrolled(table.s[-1])
                if wall is not self:
                    table = unrolled_table(table)
            ends = [q.s for q in wall.sections if not q.sub]
            if ends and (s_range[0] < ends[0] - 1e-3 or s_range[1] > ends[-1] + 1e-3):
                warnings.warn(f"the range {s_range[0]:g} to {s_range[1]:g} m goes beyond the "
                              f"wall, which reaches from {ends[0]:g} to {ends[-1]:g} m",
                              stacklevel=2)
        for sub, secs in wall.tubes():
            if s_range is not None:
                secs = _clip(secs, *s_range)
                if len(secs) < 2:
                    continue
            mesh = self._tube(table, secs, n_theta, tol, tol_shape, s_range)
            o = scene.add_mesh(mesh["vertices"], mesh["faces"], tag)
            scene.vertex_data.setdefault("sxy", {})[o] = mesh["local"]
            objs.append(o)
            scene.chambers[o] = sub or "main"
            rings_of[o] = (secs, mesh["local"])
        if len(objs) > 1:
            scene.add_union(objs, _UnionTest(self, rings_of))
        return scene

    def _angles(self, shape: Shape, base):
        a, _ = shape.polar()
        return _merge(np.concatenate([base, a]))

    def _tube(self, table, secs, n_theta, tol, tol_shape, s_range=None, max_rings=64):
        """Triangles of a tube; s_range: only up to the next ring beyond each end."""
        base = TWO_PI * np.arange(n_theta) / n_theta
        shp = [self.shapes[x.shape] for x in secs]
        own = [self._angles(s, base) for s in shp]
        verts, local, faces = [], [], []
        prev, count = None, 0

        def ring(sk, theta, r, origin, row=None):
            nonlocal prev, count
            x = origin[0] + r * np.cos(theta)
            y = origin[1] + r * np.sin(theta)
            pos, ex, ey, _ = (reference_frame(table, sk) if row is None
                              else element_frame(table, row, sk))
            idx = np.arange(len(theta)) + count
            count += len(theta)
            verts.append(pos + x[:, None] * ex + y[:, None] * ey)
            local.append(np.stack([np.full(len(x), sk), x, y], axis=1))
            if prev is not None:
                faces.append(_zipper(prev[0], prev[1], theta, idx))
            prev = (theta, idx)

        plan = []                                   # (s, arguments of the ring)
        for k in range(len(secs)):
            near = [own[j] for j in (k - 1, k, k + 1) if 0 <= j < len(secs)]
            th = _merge(np.concatenate(near))
            plan.append((secs[k].s, th, shp[k].radius(th), shp[k].r0, None))
            if k + 1 < len(secs):
                s0, s1 = secs[k].s, secs[k + 1].s
                tu = _merge(np.concatenate([own[k], own[k + 1]]))
                r0, r1 = shp[k].radius(tu), shp[k + 1].radius(tu)
                n = _bend_steps(table, s0, s1, tol)
                if s1 > s0:
                    # a band of two triangles per quad departs from the ruled
                    # surface by |change of (r1 - r0) between neighbouring
                    # angles| / 4; intermediate rings divide this
                    dr = r1 - r0
                    twist = np.abs(np.diff(np.r_[dr, dr[:1]])).max() / 4
                    n = max(n, min(int(math.ceil(twist / tol_shape)), max_rings))
                at = [(s0 + i / n * (s1 - s0), 1, None) for i in range(1, n)]
                # the wall steps where the reference frame does: a ring on each side
                for sj, row in frame_jumps(table, s0, s1):
                    at += [(sj, 0, row), (sj, 2, None)]
                if s_range is not None:             # a long piece may reach far beyond the range
                    s = np.array([s0, *(q[0] for q in at), s1])
                    lo = s[s <= s_range[0]].max(initial=s0)
                    hi = s[s >= s_range[1]].min(initial=s1)
                    at = [q for q in at if lo <= q[0] <= hi]
                for sk, _, row in sorted(at, key=lambda q: q[:2]):
                    f = (sk - s0) / (s1 - s0)
                    plan.append((sk, tu, (1 - f) * r0 + f * r1,
                                 (1 - f) * shp[k].r0 + f * shp[k + 1].r0, row))
        if s_range is not None:
            s = np.array([q[0] for q in plan])
            lo = s[s <= s_range[0]].max(initial=-np.inf)
            hi = s[s >= s_range[1]].min(initial=np.inf)
            plan = [q for q in plan if lo <= q[0] <= hi]
        for q in plan:
            ring(*q)
        return {"vertices": np.vstack(verts), "faces": np.vstack(faces),
                "local": np.vstack(local)}

    def radius_at(self, secs, s, x, y):
        """Wall radius of a tube at (s, x, y) along the direction of (x, y)
        from the interpolated origin; returns (r_point, r_wall), nan outside
        the tube's s range."""
        ss = np.array([q.s for q in secs])
        # a hit on the face of a step at the end of the tube has rounding errors in s
        inside = (s >= ss[0] - S_TOL) & (s <= ss[-1] + S_TOL)
        s = np.clip(s, ss[0], ss[-1])
        k = np.clip(np.searchsorted(ss, s, side="right") - 1, 0, len(ss) - 2)
        ds = ss[k + 1] - ss[k]
        f = np.where(ds > 0, (s - ss[k]) / np.where(ds > 0, ds, 1.0), 1.0)
        r_pt = np.full(len(s), np.nan)
        r_w = np.full(len(s), np.nan)
        for kk in np.unique(k[inside]):
            m = inside & (k == kk)
            a, b = self.shapes[secs[kk].shape], self.shapes[secs[kk + 1].shape]
            o = (1 - f[m, None]) * a.r0 + f[m, None] * b.r0
            dx, dy = x[m] - o[:, 0], y[m] - o[:, 1]
            th = np.arctan2(dy, dx)
            r_pt[m] = np.hypot(dx, dy)
            r_w[m] = (1 - f[m]) * a.radius(th) + f[m] * b.radius(th)
        return r_pt, r_w


class _UnionTest:
    """Is a hit on one tube's wall inside another tube?"""

    def __init__(self, wall: Wall3D, rings_of: dict):
        self.wall, self.rings_of = wall, rings_of

    def __call__(self, scene, obj, prim, u, v):
        bad = np.zeros(len(obj), dtype=bool)
        for o, (secs, local) in self.rings_of.items():
            m = obj == o
            if not np.any(m):
                continue
            q = scene.interpolate("sxy", obj[m], prim[m], u[m], v[m])
            hit = np.zeros(m.sum(), dtype=bool)
            for o2, (secs2, _) in self.rings_of.items():
                if o2 == o:
                    continue
                r_pt, r_w = self.wall.radius_at(secs2, q[:, 0], q[:, 1], q[:, 2])
                hit |= np.nan_to_num(r_pt, nan=np.inf) < np.nan_to_num(r_w, nan=0.0) * (1 - 1e-9)
            bad[np.nonzero(m)[0][hit]] = True
        return bad


def _merge(angles, tol=1e-9):
    """Sorted angles in [0, 2 pi), merging those closer than tol."""
    a = np.sort(np.mod(angles, TWO_PI))
    a = a[np.r_[True, np.diff(a) > tol]]
    if len(a) > 1 and a[-1] > TWO_PI - tol:
        a = a[:-1]
    return a


def _clip(secs, s0, s1):
    """Sections of a tube needed to cover [s0, s1] (one beyond each end)."""
    ss = np.array([q.s for q in secs])
    i0 = max(int(np.searchsorted(ss, s0, side="right")) - 1, 0)
    i1 = min(int(np.searchsorted(ss, s1, side="left")), len(secs) - 1)
    return secs[i0:i1 + 1]


def _bend_steps(table: ElementTable, s0: float, s1: float, tol: float) -> int:
    """Number of straight pieces for [s0, s1] so that their deviation from
    the curved reference orbit stays below tol."""
    if s1 <= s0:
        return 1
    i0 = max(int(np.searchsorted(table.s, s0, side="right")) - 1, 0)
    i1 = int(np.searchsorted(table.s, s1, side="left"))
    h = 0.0
    for i in range(i0, min(i1, len(table))):
        L = float(table.param["L"][i])
        if table.type[i] == "BEND" and L > 0:
            h = max(h, abs(float(table.param["ANGLE"][i])) / L)
    if h == 0:
        return 1
    return max(1, int(math.ceil((s1 - s0) / math.sqrt(8 * tol / h))))


def _zipper(ta, ia, tb, ib):
    """Triangles joining two closed rings of points at increasing angles
    (both starting at angle 0), so that the band is closed."""
    na, nb = len(ta), len(tb)
    # one triangle for each step to the next point of either ring, in the
    # order of the angles (first a where they are equal)
    step = np.r_[ta[1:], TWO_PI, tb[1:], TWO_PI]
    order = np.argsort(step, kind="stable")
    on_a = order < na
    i = np.cumsum(on_a) - on_a           # steps already made on each ring
    j = np.cumsum(~on_a) - ~on_a
    a, b = np.asarray(ia), np.asarray(ib)
    return np.where(on_a[:, None],
                    np.stack([a[i % na], a[(i + 1) % na], b[j % nb]], axis=1),
                    np.stack([a[i % na], b[(j + 1) % nb], b[j % nb]], axis=1)).astype(np.int64)
