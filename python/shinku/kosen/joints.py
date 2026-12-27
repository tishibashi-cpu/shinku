"""Direct light on the joints between flanges.

Where two flanges meet there is a gasket, and its edge may stand out into the
chamber by a fraction of a millimetre. ``scan_joints`` computes the direct light
around every joint of a ring and gives the power on the gasket when it is flush
and when it stands out, strongest first:

    joints = read_joints("joints.csv")           # or wall.joints, or [(s, name), ...]
    found = scan_joints(sources, table, wall.to_scene(table), joints, current=1.0)
    print(joint_report(found))

The wall is not changed for this. A gasket that stands out by h catches the rays
that pass the joint closer than h to the wall. For a ray that lands up to 0.3 m
behind the joint, under the angle theta to the wall, this distance is l tan(theta),
with l from the gasket to the hit. The light of wigglers lands under a fraction of
a milliradian, and a gasket has a shadow of metres; for rays that land further
away the distance is taken in the cross-section of the chamber at the joint.
Every joint is treated as if it were the only one that stands out. Study the worst
places with the edge in the wall and ``shinku.kosen.heat``. Reflected light is not
included.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..sad.export import ElementTable
from .direct import direct_light
from .post import locate
from .scene import Scene
from .sources import Sources, global_sources
from .wall import element_frame
from .wall3d import Wall3D

NEAR = 0.3        # [m] behind a joint: wall taken as straight up to the hit


@dataclass(frozen=True)
class Joint:
    """A joint between two flanges."""

    s: float                   # middle of the gasket [m]
    name: str = ""
    tolerance: float = 0.0     # how well s is known [m]
    note: str = ""


@dataclass
class JointLight:
    """Direct light on one joint, largest value within the tolerance of its
    position."""

    s: float
    name: str
    power: float               # [W] at the largest of the heights
    flush: float               # [W] on the gasket if it does not stand out
    line_power: float          # power on the wall per length [W/m]
    angle: float               # between light and wall [rad], mean over the power
    side: str                  # "+x", "-x", "+y" or "-y"
    x: float                   # where most of the light is [m]
    y: float
    height_rms: float          # spread of the light along the edge [m]
    source: str                # element with the largest part of the power
    source_fraction: float
    s_worst: float             # position with the largest power, within the tolerance
    tolerance: float
    note: str
    powers: dict = field(default_factory=dict)     # {height [m]: power [W]}


def read_joints(path) -> list[Joint]:
    """Joints from a CSV file with the columns s [m] and, optionally, name,
    tolerance [m] and note; or from a wall file with ``! joint = s, "name"``
    comments."""
    text = Path(path).read_text(encoding="utf-8-sig")
    if "&place" in text.lower():
        return [Joint(s, n) for s, n in Wall3D.parse(text).joints]
    rows = csv.DictReader(line for line in text.splitlines() if not line.startswith("#"))
    if rows.fieldnames is None or "s" not in rows.fieldnames:
        raise ValueError(f"{path}: a column s is needed")
    return [Joint(float(r["s"]), r.get("name") or "", float(r.get("tolerance") or 0.0),
                  r.get("note") or "") for r in rows]


def joints_from_sections(wall: Wall3D, pattern=r"(?i)flange|flg|joint|gasket") -> list[Joint]:
    """Joints at the sections of the main chamber whose name in the wall file
    matches the pattern."""
    out = {}
    for q in wall.sections:
        if not q.sub and re.search(pattern, q.name):
            out.setdefault(round(q.s, 6), Joint(q.s, q.name))
    return list(out.values())


def _joint(j) -> Joint:
    if isinstance(j, Joint):
        return j
    return Joint(float(j)) if np.ndim(j) == 0 else Joint(float(j[0]), str(j[1]))


def scan_joints(sources: Sources, table: ElementTable, scene: Scene, joints,
                heights=(0.0, 1e-4, 3e-4, 5e-4), width=1e-3, current=1.0, reverse=False,
                beam=None, h_res=4e-3, n_power=4, beam_rays=1, smooth=4e-3, select=None,
                cut=1e-5, refine=30, progress=None, max_sub=128,
                reach=10.0) -> list[JointLight]:
    """Direct light on every joint, largest power (at the largest height) first.

    heights: how far the gasket stands out [m]. width: of the gasket along the
    beam [m]. smooth: length over which the light on the wall is averaged [m]
    (at least the distance of the rays, h_res). reverse: beam towards -s.
    select: mask over the sources (default: all that can reach a joint).
    cut: slices of the orbit that could give a joint less than this power [W] each
    are left out (0: none).
    max_sub: at most this many rays along the wall for one slice of the orbit.
    It sets the time for wigglers, where the light of one slice is spread over
    metres and many slices reach the same place.
    reach: rays that land up to this far behind a joint count [m].
    refine: this many of the strongest joints are computed again, from the slices of the
    orbit whose light passes near them, with rays eight times as close (h_res, max_sub; not
    below 0.25 mm),
    twice as many for n_power and four times as many for beam_rays. Without it, few rays
    meet a gasket and its power scatters by some 20 %.
    beam: beam sizes from ``shinku.kosen.beam`` (recommended: the light is
    often cut by the slot of an antechamber)."""
    joints = sorted((_joint(j) for j in joints), key=lambda j: j.s)
    heights = sorted({0.0, *(float(h) for h in heights)})
    if not joints:
        return []
    circ = float(table.s[-1])
    at = np.array([j.s % circ if j.s < 0 else j.s for j in joints])
    tol = np.array([j.tolerance for j in joints])
    sgn = -1.0 if reverse else 1.0
    behind = max(float(reach), NEAR)
    sections = [_Section(scene, table, a) for a in at]
    sel = np.ones(len(sources.s), dtype=bool) if select is None else np.asarray(select).copy()
    idx = np.nonzero(sel)[0]
    # where each source shines to: only sources whose light comes near a joint count
    pos, dirn = global_sources(sources, table, index=idx)[:2]
    h0 = scene.trace(pos, sgn * dirn)
    s_hit = sources.s[idx] + sgn * np.where(h0.object >= 0, h0.t, 0.0)
    spread = 2.0 + 0.5 * np.abs(s_hit - sources.s[idx])
    ref = np.sort(np.r_[at - circ, at, at + circ])
    k = np.clip(np.searchsorted(ref, s_hit), 1, len(ref) - 1)
    gap = np.minimum(np.abs(ref[k] - s_hit), np.abs(s_hit - ref[k - 1]))
    near = gap < spread + tol.max() + behind
    # blocks of about 4 million rays (as direct_light subdivides the slices)
    cos0 = np.abs(np.einsum("ij,ij->i", dirn, h0.normal))
    swept = np.where(h0.object >= 0, h0.t, 0.0) * np.abs(sources.g[idx]) * sources.ds[idx]
    span = np.maximum(sources.ds[idx] + swept, swept / np.maximum(cos0, 1e-3))
    n_sub = np.clip(span / h_res, 1, max_sub)
    # the largest share of a slice that a gasket can catch
    caught = (width + heights[-1] / np.maximum(cos0, 1e-3)) / span
    near &= (sources.power * sources.ds)[idx] * current * np.minimum(caught, 1.0) >= cut
    rays = np.cumsum(n_sub[near]) * n_power * (beam_rays if beam is not None else 1)
    idx = idx[near]
    origin = np.zeros((len(sources.s), 3))
    origin[idx] = pos[near]
    rec, close = [[] for _ in joints], [[] for _ in joints]
    blocks = np.split(idx, np.searchsorted(rays, np.arange(4e6, rays[-1], 4e6))) \
        if len(idx) else []
    for b, block in enumerate(blocks):
        if progress:
            progress(b, len(blocks))
        if len(block) == 0:
            continue
        m = np.zeros(len(sources.s), dtype=bool)
        m[block] = True
        h = direct_light(sources, table, scene, current=current, reverse=reverse, select=m,
                         beam=beam, h_res=h_res, max_sub=max_sub, n_power=n_power,
                         n_number=2, x_max=10.0, beam_rays=beam_rays)
        if len(h) == 0:
            continue
        sxy = scene.interpolate("sxy", h.object, h.triangle, h.u, h.v) \
            if scene.vertex_data.get("sxy") else np.full((len(h), 3), np.nan)
        lost = ~np.isfinite(sxy[:, 0])
        if lost.any():
            sxy[lost] = locate(h.point[lost], table, sources.s[h.source[lost]])
        c = np.clip(h.cos_incidence, 1e-9, 1 - 1e-12)
        tan = c / np.sqrt(1 - c * c)
        o = np.argsort(sxy[:, 0], kind="stable")
        sxy, tan, src = sxy[o], tan[o], h.source[o]
        point, dirs, power = h.point[o], h.direction[o], h.power[o]
        ss = sxy[:, 0].copy()

        def collect(j):
            """What can reach the gasket at some place within the tolerance."""
            out, seen = [], []
            back, ahead = tol[j] + 0.02, behind + tol[j] + 0.02
            split = tol[j] + NEAR                   # from here on, the section decides
            for turn in (0.0, -circ, circ):
                c = at[j] + turn
                for a, e, far in ((-back, split, False), (split, ahead, True)):
                    a, e = np.searchsorted(ss, sorted((c + sgn * a, c + sgn * e)))
                    if e <= a:
                        continue
                    q = np.arange(a, e)
                    if far:
                        q = q[sections[j].before(origin[src[a:e]], dirs[a:e])]
                        gap, slope = sections[j].distance(point[q], dirs[q])
                        low = gap - tol[j] * np.abs(slope)
                    else:
                        gap, slope = np.full(len(q), np.nan), tan[q]
                        low = (sgn * (ss[q] - c) - tol[j] - 0.5 * width) * slope
                    seen.append(src[q[low < 3 * heights[-1] + 1e-3]])
                    ok = low < heights[-1]
                    q = q[ok]
                    out.append(np.c_[ss[q] - turn, sxy[q, 1:], power[q], slope[ok],
                                     sources.element[src[q]], gap[ok]])
            return out, np.unique(np.concatenate(seen)) if seen else np.zeros(0, int)

        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            for r, c, (new, seen) in zip(rec, close, pool.map(collect, range(len(joints)))):
                r += new
                c.append(seen)
    found = [_evaluate(j, a, np.concatenate(r) if r else np.zeros((0, 7)), heights, width, sgn,
                     smooth, table) for j, a, r in zip(joints, at, rec)]
    out = sorted(found, key=_strongest)
    if refine > 0:
        first = [q for q in out[:refine] if q.power > 0]
        if not first:
            return out
        near = np.zeros(len(sources.s), dtype=bool)
        for c in (c for q, c in zip(found, close) if any(q is f for f in first)):
            for k in (-1, 0, 1):                    # and the slices next to them
                near[np.clip(np.concatenate(c).astype(int) + k, 0, len(near) - 1)] = True
        again = scan_joints(sources, table, scene,
                            [Joint(q.s, q.name, q.tolerance, q.note) for q in first],
                            heights, width, current, reverse, beam,
                            min(h_res, max(h_res / 8, 2.5e-4)),
                            2 * n_power, 4 * beam_rays, smooth, near & sel, cut, 0, progress,
                            8 * max_sub, reach)
        out = sorted(again + [q for q in out if q not in first], key=_strongest)
    return out


class _Section:
    """Outline of the chamber in the plane across the reference orbit at s, as seen
    from the orbit."""

    N = 1440

    def __init__(self, scene, table, s):
        i = int(np.clip(np.searchsorted(table.s, s, side="right") - 1, 0, len(table.s) - 1))
        while i > 0 and table.param["L"][i] <= 0:
            i -= 1
        self.origin, self.ex, self.ey, self.es = element_frame(table, i, s)
        self.step = 2 * np.pi / self.N
        f = self.step * np.arange(self.N + 1)
        d = np.cos(f)[:, None] * self.ex + np.sin(f)[:, None] * self.ey
        h = scene.trace(np.repeat(self.origin[None], len(f), 0), d)
        r = np.where(h.object >= 0, h.t, np.nan)
        self.p = np.c_[r * np.cos(f), r * np.sin(f)]
        e = np.diff(self.p, axis=0)
        # an edge along the line of sight is not a wall: what lies behind is hidden
        long = np.hypot(*e.T)
        self.n = np.c_[-e[:, 1], e[:, 0]] / np.maximum(long, 1e-15)[:, None]   # inwards
        mid = 0.5 * (self.p[1:] + self.p[:-1])
        self.seen = -np.sum(self.n * mid, axis=1) > 0.05 * np.hypot(*mid.T)

    def before(self, source, direction):
        """Which rays were emitted before they pass the plane."""
        return ((source - self.origin) @ self.es) * (direction @ self.es) < 0

    def distance(self, point, direction):
        """Distance of rays from the wall where they pass the plane [m] (inf: they do
        not, or the wall there is hidden), and by how much it falls per length."""
        gap, slope = np.full(len(point), np.inf), np.zeros(len(point))
        along = direction @ self.es
        q = point - self.origin
        q = q - (q @ self.es / along)[:, None] * direction
        u = np.c_[q @ self.ex, q @ self.ey]
        k = (np.arctan2(u[:, 1], u[:, 0]) % (2 * np.pi) / self.step).astype(int) % self.N
        g = np.sum((u - self.p[k]) * self.n[k], axis=1)
        ok = self.seen[k] & np.isfinite(g) & (g > -1e-3)
        gap[ok] = g[ok]
        v = np.c_[direction @ self.ex, direction @ self.ey] / np.abs(along)[:, None]
        slope[ok] = -np.sum(v * self.n[k], axis=1)[ok]
        return gap, slope


def _strongest(q: JointLight):
    return -q.power, -q.flush, q.s


def _evaluate(j: Joint, at, hits, heights, width, sgn, smooth, table) -> JointLight:
    s, x, y, p, tan, el, gap = hits.T
    far = np.isfinite(gap)
    n = max(1, int(np.ceil(j.tolerance / 2e-3)))
    places = at + (np.linspace(-j.tolerance, j.tolerance, 2 * n + 1) if j.tolerance else [0.0])
    best = None
    for a in places:
        near = np.abs(s - a) <= max(smooth, width) / 2
        line = p[near].sum() / max(smooth, width)
        flush = line * width
        # distance behind the edge that faces the light
        d = sgn * (s - a) + width / 2
        powers, caught = {}, near
        for h in heights:
            # the flush part, and what lands in the shadow of the gasket
            shade = np.where(far, gap - sgn * (a - at) * tan < h,
                             (d > width) & ((d - width) * tan < h))
            front = (d >= 0) & (d <= width) if h > 0 else near
            powers[h] = float(flush + p[shade].sum()) if h > 0 else float(flush)
            caught = shade | front if h > 0 else near
        if best is None or powers[heights[-1]] > best[1][heights[-1]]:
            best = (a, powers, line, flush, caught if caught.any() else near)
    a, powers, line, flush, m = best
    w = p[m]
    if w.sum() <= 0:
        return JointLight(at, j.name, 0.0, 0.0, 0.0, float("nan"), "", float("nan"),
                          float("nan"), float("nan"), "", 0.0, at, j.tolerance, j.note, powers)
    mx, my = np.average(x[m], weights=w), np.average(y[m], weights=w)
    side = ("+x" if mx > 0 else "-x") if abs(mx) >= abs(my) else ("+y" if my > 0 else "-y")
    across = y[m] if side[1] == "x" else x[m]
    rms = np.sqrt(np.average((across - np.average(across, weights=w)) ** 2, weights=w))
    e, inv = np.unique(el[m].astype(int), return_inverse=True)
    pe = np.bincount(inv, weights=w)
    return JointLight(float(at), j.name, powers[heights[-1]], float(flush), float(line),
                      float(np.arctan(np.average(tan[m], weights=w))), side, float(mx),
                      float(my), float(rms), table.name[e[np.argmax(pe)]],
                      float(pe.max() / pe.sum()), float(a), j.tolerance, j.note, powers)


def joint_report(found, n=30, min_power=0.0) -> str:
    """Text table of the joints with light, in the order given."""
    lit = [q for q in found if q.power > min_power]
    out = [f"{len(found)} joints, {len(lit)} with more than {min_power:g} W of direct light"]
    if not lit:
        return out[0]
    hs = sorted(lit[0].powers)
    head = "".join(f"{'flush' if h == 0 else f'{1e3 * h:g} mm':>9}" for h in hs)
    out.append(f"{'':>4} {'s [m]':>10} {head} {'W/m':>8} {'mrad':>6} {'side':>4} {'tol[mm]':>8}"
               f"  {'name':<34} from")
    for i, q in enumerate(lit[:n], 1):
        p = "".join(f"{q.powers[h]:9.3g}" for h in hs)
        out.append(f"{i:4d} {q.s:10.3f} {p} {q.line_power:8.3g} {1e3 * q.angle:6.1f} {q.side:>4} "
                   f"{1e3 * q.tolerance:8.1f}  {q.name[:34]:<34} {q.source}"
                   f" ({100 * q.source_fraction:.0f}%)" + (f"  [{q.note}]" if q.note else ""))
    if len(lit) > n:
        out.append(f"... and {len(lit) - n} more")
    return "\n".join(out)


def write_joint_lights(path, found):
    """All results as CSV, one column of power for each height."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        hs = sorted(found[0].powers) if found else []
        w.writerow(["rank", "s", "name"] + [f"W at {1e3 * h:g} mm" for h in hs]
                   + ["W/m", "angle_mrad", "side", "x_mm", "y_mm", "height_rms_mm", "source",
                      "source_fraction", "s_worst", "tolerance_mm", "note"])
        for i, q in enumerate(found, 1):
            w.writerow([i, f"{q.s:.4f}", q.name] + [f"{q.powers[h]:.5g}" for h in hs]
                       + [f"{v:.5g}" if isinstance(v, float) else v for v in
                          (q.line_power, 1e3 * q.angle, q.side, 1e3 * q.x, 1e3 * q.y,
                           1e3 * q.height_rms, q.source, q.source_fraction)]
                       + [f"{q.s_worst:.4f}", f"{1e3 * q.tolerance:.5g}", q.note])


def main(argv=None) -> int:
    """The command ``shinku-joints``."""
    from ..sad.export import export_lattice
    from ..sad.runner import SadError
    from .beam import beam_sigma
    from .sources import build_sources

    ap = argparse.ArgumentParser(
        prog="shinku-joints", description="Direct synchrotron light on the joints between "
        "flanges of a ring, strongest first. Needs SAD (SHINKU_SAD).")
    ap.add_argument("lattice", help="SAD lattice file")
    ap.add_argument("wall", help="wall file (.wall3d)")
    ap.add_argument("joints", nargs="?", help="CSV file with s [m], name, tolerance [m], note; "
                    "default: the '! joint' comments of the wall file, or its sections "
                    "that match --names")
    ap.add_argument("--use", help="name of the beam line in the lattice file")
    ap.add_argument("--current", type=float, default=1.0, help="beam current [A] (default 1)")
    ap.add_argument("--reverse", action="store_true", help="the beam runs towards -s")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.1, 0.3, 0.5],
                    help="how far a gasket may stand out [mm] (default 0.1 0.3 0.5)")
    ap.add_argument("--width", type=float, default=1.0, help="of a gasket along s [mm]")
    ap.add_argument("--names", default=r"(?i)flange|flg|joint|gasket",
                    help="regular expression for section names in the wall file")
    ap.add_argument("--no-beam-size", action="store_true", help="light from the orbit only")
    ap.add_argument("--range", type=float, nargs=2, metavar=("S0", "S1"),
                    help="only joints in this range [m]")
    ap.add_argument("-n", type=int, default=30, help="rows to print (default 30)")
    ap.add_argument("-o", "--output", help="write all results to this CSV file")
    a = ap.parse_args(argv)
    wall = Wall3D.read(a.wall)
    joints = read_joints(a.joints) if a.joints else \
        [Joint(s, n) for s, n in wall.joints] or joints_from_sections(wall, a.names)
    if a.range:
        joints = [j for j in joints if a.range[0] <= j.s <= a.range[1]]
    if not joints:
        print("no joints: a wall file only holds the shape of the chamber. Give a CSV file, "
              "'! joint = s, \"name\"' lines in the wall file, or --names", file=sys.stderr)
        return 2
    text = Path(a.lattice).read_text()
    try:
        table = export_lattice(text, use=a.use)
    except SadError as e:
        print(f"shinku-joints: {e}", file=sys.stderr)
        return 2
    src, _ = build_sources(table)
    beam = None if a.no_beam_size else beam_sigma(text, src, table, use=a.use)
    found = scan_joints(src, table, wall.to_scene(table, n_theta=120, tol=3e-5, tol_shape=1e-3), joints,
                        [1e-3 * h for h in a.heights], 1e-3 * a.width, a.current, a.reverse, beam,
                        progress=lambda i, n: print(f"\r{i + 1}/{n}", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(joint_report(found, a.n))
    if a.output:
        write_joint_lights(a.output, found)
    return 0
