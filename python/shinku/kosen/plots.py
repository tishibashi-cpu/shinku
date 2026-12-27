"""Figures of the results of ``shinku.kosen`` with matplotlib.

Every function draws on ``ax`` (or makes a new figure), returns the axes and
takes data from ``shinku.kosen.post``. Coordinates are those of the lattice,
drawn with "up" at the top: pass ``up="-y"`` (as in ``Wall3D.up``) for the usual
SAD lattice with +y pointing down. ``z`` in most functions maps s to the
horizontal axis, for example ``z=lambda s: s - 12.0`` or, for a beam that runs
towards -s, ``z=lambda s: -s``. For a figure of your own in the same look: ``ax = new_axes()``,
``ax.plot(..., color=SERIES[0])``, ``style(ax, "x [mm]", "y [mm]")``.
"""

from __future__ import annotations

import numpy as np

from .post import Deposits, Origin, Spectrum, aperture, cell_areas
from .wall3d import Wall3D

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
except ImportError as err:           # pragma: no cover
    raise ImportError("the figures need matplotlib: pip install 'shinku-sim[plot]'") from err

# hues in fixed order, distinguishable with color vision deficiencies when used in
# this order; more than eight series do not belong in one figure
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
OTHER = "#a5a5a5"
DIRECT, REFLECTED = SERIES[0], SERIES[1]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list(
    "shinku_blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SIDES = ("+x", "-x", "+y", "-y")


def new_axes(ax=None, size=(8.0, 3.6)):
    """``ax``, or the axes of a new figure of this size [inch]."""
    if ax is None:
        _, ax = plt.subplots(figsize=size, layout="constrained")
    return ax


def style(ax, x=None, y=None, title=None, grid="y"):
    """The look of all figures here, for your own ones: labels x and y, a title on the left, light
    grid lines ("x", "y", "both" or None). Returns the axes."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if x:
        ax.set_xlabel(x, color=INK)
    if y:
        ax.set_ylabel(y, color=INK)
    if title:
        ax.set_title(title, loc="left", color=INK)
    return ax


def _z(z):
    return (lambda s: np.asarray(s, dtype=float)) if z is None else z


def _zlabel(z, label):
    return label or ("s [m]" if z is None else "z [m]")


def _up(up):
    if up not in (None, "+y", "-y"):
        raise ValueError(f"up must be '+y', '-y' or None, not {up!r}")
    return -1.0 if up == "-y" else 1.0


def _unit(values):
    """Prefix for the largest value: (factor, prefix)."""
    top = np.nanmax(np.abs(values)) if np.size(values) else 0.0
    for f, p in ((1e-6, "M"), (1e-3, "k"), (1.0, ""), (1e3, "m"), (1e6, "µ")):
        if top * f >= 1.0:
            return f, p
    return 1.0, ""


def _band(ax, value, error, edges, color):
    """The statistical errors of a histogram."""
    if np.any(error > 0):
        lo, q = _ordered(np.maximum(value - error, 0), edges)
        hi, _ = _ordered(value + error, edges)
        ax.stairs(hi, q, baseline=lo, fill=True, color=color, alpha=0.25, lw=0)


def mark_bends(ax, table, s_range=None, z=None, min_angle=0.0):
    """Shade the bends of the lattice in a figure along s. min_angle: leave out weaker bends, such as
    correctors [rad]. s_range: where (default: what the axes show); may start below 0 in a
    ring. Returns the rows of the table with the shaded bends."""
    zf = _z(z)
    if s_range is None:
        if z is not None:
            raise ValueError("give s_range together with z")
        s_range = ax.get_xlim()
    lo, hi = s_range
    rows = []
    for i in np.nonzero([k == "BEND" for k in table.type])[0]:
        if abs(table.param["ANGLE"][i]) <= min_angle:
            continue
        for turn in (0.0, table.s[-1]) if lo < 0 else (0.0,):
            a, b = table.s[i] - turn, table.s[i] + table.param["L"][i] - turn
            if b > lo and a < hi:
                ax.axvspan(*zf(np.clip([a, b], lo, hi)), color="#e9ebee", lw=0, zorder=0)
                rows.append(int(i))
    ax.set_xlim(*sorted(zf(np.asarray(s_range, dtype=float))))
    return rows


def plot_profile(cases, edges, ax=None, log=False, z=None, xlabel=None, title=None,
                 floor=1e-4, weight="power"):
    """Power (or weight="photons") per length along the chamber. cases: {label: Deposits}, or one
    ``Deposits``. Bands: statistical errors. floor: smallest value shown on
    a logarithmic axis, relative to the largest."""
    ax = new_axes(ax)
    cases = {"": cases} if isinstance(cases, Deposits) else cases
    if len(cases) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} cases in one figure")
    zf, top = _z(z), 0.0
    ze = zf(np.asarray(edges, dtype=float))
    for color, (name, d) in zip(SERIES, cases.items()):
        _, p, e = d.profile(edges, weight)
        top = max(top, p.max(initial=0.0))
        ax.stairs(*_ordered(p, ze), color=color, lw=1.6, label=name)
        _band(ax, p, e, ze, color)
    if log and top > 0:
        ax.set_yscale("log")
        ax.set_ylim(top * floor, top * 2)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlim(min(ze), max(ze))
    if len(cases) > 1:
        ax.legend(frameon=False)
    return style(ax, _zlabel(z, xlabel), "Power [W/m]" if weight == "power" else "Photons [1/s/m]",
                  title)


def _ordered(values, edges):
    """Bins in increasing order also if z runs against s."""
    return (values, edges) if edges[-1] > edges[0] else (values[::-1], edges[::-1])


def plot_radii(scene, table, s, ax=None, z=None, up=None, xlabel=None, center=(0.0, 0.0),
               title=None):
    """Distance from the reference orbit to the wall on the four sides."""
    ax = new_axes(ax, (8.0, 2.4))
    s = np.asarray(s, dtype=float)
    r = aperture(scene, table, s, [0, 180, 90, 270], center) * 1e3
    top, bottom = ("+y", "-y") if _up(up) > 0 else ("-y", "+y")
    names = {"+x": "+x", "-x": "-x", top: "top" if up else top, bottom: "bottom" if up else bottom}
    for j, (side, color) in enumerate(zip(SIDES, SERIES)):
        ax.plot(_z(z)(s), np.where(np.isfinite(r[:, j]), r[:, j], np.nan), color=color, lw=1.6,
                label=names[side], ls="-" if j % 2 == 0 else "--")
    top = np.nanmax(np.where(np.isfinite(r), r, np.nan))
    ax.set_ylim(0, 1.25 * top)              # room for the legend
    ax.legend(frameon=False, ncols=4, loc="upper left")
    return style(ax, _zlabel(z, xlabel), "Wall distance [mm]", title)


def plot_outline(scene, table, s_range, ax=None, z=None, vertical=False, up=None, beam=None,
                 title=None):
    """The inside of the chamber cut in the plane of the reference orbit: seen from above, or from
    the side with vertical=True. Dashed: the reference orbit. beam: "+s" or "-s" draws an arrow
    along the beam."""
    if beam not in (None, "+s", "-s"):
        raise ValueError('beam is "+s", "-s" or None')
    ax = new_axes(ax, (9.0, 2.2))
    zf, sg = _z(z), _up(up) if vertical else 1.0
    s = np.linspace(*s_range, 2401)[:-1]
    r = aperture(scene, table, s + 1e-9, [90, 270] if vertical else [0, 180]) * 1e3
    r = np.where(np.isfinite(r), r, np.nan)
    a, b = sg * r[:, 0], -sg * r[:, 1]
    ax.fill_between(zf(s), a, b, color="#cfe0f5", lw=0)
    for q in (a, b):
        ax.plot(zf(s), q, color="#3d4854", lw=1.1)
    ax.axhline(0, color=SERIES[1], lw=0.9, ls="--")
    ends = zf(np.asarray(s_range, dtype=float))
    if beam:
        mid, half = ends.mean(), (ends[1] - ends[0]) / 12 * (1 if beam == "+s" else -1)
        ax.annotate("", (mid + half, 0), (mid - half, 0),
                    arrowprops={"arrowstyle": "->", "color": SERIES[1], "lw": 1.6})
    ax.set_xlim(*sorted(ends))
    y = ("y [mm]" if up is None else "height [mm]") if vertical else "x [mm]"
    return style(ax, _zlabel(z, None), y, title, grid=None)


def plot_unrolled(d: Deposits, s_edges, angle_edges_deg=None, scene=None, ax=None, z=None,
                  up=None, xlabel=None, title=None, decades=4, vmax=None, weight="power"):
    """Map of the wall, unrolled around the beam: s across, angle up. With
    the scene the color is the power density [W/m^2], from the area of the
    wall in each cell; otherwise the power per length and angle [W/m/deg].
    weight="photons": the photon rate instead [1/s/m^2] or [1/s/m/deg]."""
    ax = new_axes(ax, (8.0, 3.8))
    a = np.linspace(-180, 180, 181) if angle_edges_deg is None else np.asarray(angle_edges_deg)
    s_edges = np.asarray(s_edges, dtype=float)
    p = d.unrolled(s_edges, a, weight)
    if scene is None:
        p = p / np.diff(s_edges)[:, None] / np.diff(a)[None, :]
        unit = "/m/deg"
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            p = p / cell_areas(scene, d.table, s_edges, a)
        unit = "/m²"
    p = np.where(np.isfinite(p) & (p > 0), p, np.nan)
    top = np.nanmax(p) if vmax is None and np.any(np.isfinite(p)) else (vmax or 1.0)
    f, pre = _unit(top) if weight == "power" else (1.0, "")
    name, unit = ("Power", pre + "W" + unit) if weight == "power" else ("Photon", "1/s" + unit)
    im = ax.pcolormesh(_z(z)(s_edges), a, np.ma.masked_invalid(p.T * f), cmap=BLUES,
                       norm=LogNorm(top * f * 10.0**-decades, top * f), rasterized=True)
    cb = ax.figure.colorbar(im, ax=ax, pad=0.01)
    cb.set_label(f"{name} {'density ' if scene is not None else ''}[{unit}]", color=INK)
    cb.outline.set_visible(False)
    ax.set_yticks([-180, -90, 0, 90, 180], _angle_names(up))
    if _up(up) < 0:
        ax.invert_yaxis()
    ze = _z(z)(s_edges)
    ax.set_xlim(min(ze), max(ze))
    return style(ax, _zlabel(z, xlabel), None, title, grid=None)


def _angle_names(up):
    if up is None:
        return ["-x", "-y", "+x", "+y", "-x"]
    a, b = ("bottom", "top") if _up(up) > 0 else ("top", "bottom")
    return ["-x", a, "+x", b, "-x"]


def plot_around(cases, edges_deg=None, ax=None, up=None, center=(0.0, 0.0), title=None):
    """Power per angle around the chamber, for example on the face of a step
    (choose it with a mask). cases: {label: Deposits} or one."""
    ax = new_axes(ax)
    cases = {"": cases} if isinstance(cases, Deposits) else cases
    e = np.linspace(-180, 180, 73) if edges_deg is None else np.asarray(edges_deg, dtype=float)
    for color, (name, d) in zip(SERIES, cases.items()):
        _, p, err = d.around(e, center)
        ax.stairs(p, e, color=color, lw=1.6, label=name)
        if np.any(err > 0):
            ax.stairs(p + err, e, baseline=np.maximum(p - err, 0), fill=True, color=color,
                      alpha=0.25, lw=0)
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(bottom=0)
    if e[-1] - e[0] >= 359:
        ax.set_xticks([-180, -90, 0, 90, 180], _angle_names(up))
    if len(cases) > 1:
        ax.legend(frameon=False)
    return style(ax, None if e[-1] - e[0] >= 359 else "Angle [deg]", "Power [W/deg]", title)


def plot_spectrum(spectra, ax=None, quantity="power", title=None, decades=6):
    """Energy spectra; spectra: {label: Spectrum} or one. quantity: "power"
    [W per decade], "photons" [1/s per decade] or "bandwidth" [1/s per
    0.1% bandwidth]. Bands: statistical errors of the reflected light."""
    ax = new_axes(ax, (7.0, 4.2))
    spectra = {"": spectra} if isinstance(spectra, Spectrum) else spectra
    get = {"power": lambda q: q.per_decade[0], "photons": lambda q: q.per_decade[1],
           "bandwidth": lambda q: q.per_bandwidth}
    width = {"power": lambda e: np.diff(np.log10(e)), "photons": lambda e: np.diff(np.log10(e)),
             "bandwidth": lambda e: 1e3 * np.diff(np.log(e))}
    if quantity not in get:
        raise ValueError(f"quantity must be one of {', '.join(get)}")
    top = 0.0
    for color, (name, q) in zip(SERIES, spectra.items()):
        v = get[quantity](q)
        top = max(top, v.max(initial=0.0))
        ax.stairs(np.where(v > 0, v, np.nan), q.edges, color=color, lw=1.8, label=name)
        _band(ax, v, (q.power_error if quantity == "power" else q.photons_error)
              / width[quantity](q.edges), q.edges, color)
    ax.set_xscale("log")
    if quantity == "power":
        ax.set_ylim(bottom=0)
    elif top > 0:
        ax.set_yscale("log")
        ax.set_ylim(top * 10.0**-decades, top * 3)
    if len(spectra) > 1:
        ax.legend(frameon=False)
    label = {"power": "Power [W per decade]", "photons": "Photons [1/s per decade]",
             "bandwidth": "Photons [1/s per 0.1% bandwidth]"}[quantity]
    return style(ax, "Photon energy [eV]", label, title)


def plot_origins(rows: list[Origin], ax=None, n=15, title=None, photons=False):
    """Bars of the power (or photon rate) by the place of emission, from
    ``Deposits.by_element``; the smallest ones are added up in "other"."""
    rows = sorted(rows, key=lambda r: -(r.photons if photons else r.power))
    get = (lambda r: r.photons) if photons else (lambda r: r.power)
    names, v = [r.name for r in rows[:n]], [get(r) for r in rows[:n]]
    err = [0.0 if photons else r.error for r in rows[:n]]
    rest = sum(get(r) for r in rows[n:])
    color = [DIRECT] * len(names)
    if rest > 0:
        names.append(f"other ({len(rows) - n})")
        v.append(rest)
        err.append(0.0)
        color.append(OTHER)
    ax = new_axes(ax, (7.0, 0.8 + 0.3 * len(names)))
    f, pre = (1.0, "") if photons else _unit(v)
    v, err = np.array(v) * f, np.array(err) * f
    y = np.arange(len(names))
    ax.barh(y, v, height=0.7, color=color, xerr=err if np.any(err > 0) else None,
            error_kw=dict(ecolor=MUTED, lw=1))
    total = v.sum()
    for i, q in enumerate(v):
        ax.annotate(f"{q:.3g} ({100 * q / total:.0f}%)" if total else "0", (q + err[i], i),
                    xytext=(4, 0), textcoords="offset points", va="center", color=INK,
                    fontsize="small")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, v.max(initial=0.0) * 1.18 or 1.0)
    return style(ax, "Photons [1/s]" if photons else f"Power [{pre}W]", None, title, grid="x")


def plot_source_map(d: Deposits, s_edges, source_edges, ax=None, z=None, title=None, decades=4,
                    labels=True, xlabel=None, ylabel=None):
    """Where the light lands (across) against where it was emitted (up):
    power per bin, with the names of the strongest elements at the right."""
    ax = new_axes(ax, (8.0, 4.6))
    se = np.asarray(source_edges, dtype=float)
    p = np.histogram2d(d.s, d.emitted_at, bins=(s_edges, se), weights=d.power)[0]
    top = p.max() or 1.0
    f, pre = _unit(top)
    im = ax.pcolormesh(_z(z)(np.asarray(s_edges, dtype=float)), _z(z)(se),
                       np.ma.masked_less_equal(p.T * f, 0), cmap=BLUES, rasterized=True,
                       norm=LogNorm(top * f * 10.0**-decades, top * f))
    cb = ax.figure.colorbar(im, ax=ax, pad=0.12 if labels else 0.01)
    cb.set_label(f"Power per bin [{pre}W]", color=INK)
    cb.outline.set_visible(False)
    if labels:
        rows = [r for r in d[(d.emitted_at >= se.min()) & (d.emitted_at < se.max())
                             & (d.s >= min(s_edges)) & (d.s < max(s_edges))].by_element("element")]
        used, span = [], abs(se[-1] - se[0]) / 22
        for r in rows[:30]:
            at = 0.5 * (r.s_min + r.s_max)
            if all(abs(at - u) > span for u in used) and len(used) < 14:
                used.append(at)
                ax.annotate(r.name, (1.0, _z(z)(at)), xycoords=("axes fraction", "data"),
                            xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize="x-small", color=INK, annotation_clip=False)
    return style(ax, xlabel or ("Lands at " + _zlabel(z, None)),
                  ylabel or ("Emitted at " + _zlabel(z, None)), title, grid=None)


def plot_plan(sources, table, scene, s_range, ax=None, rays=None, n_rays=60, z=None,
              title=None, vertical=False, names=True, up=None):
    """Orbit, wall and bends in the coordinates of the lattice (x against s,
    or y with vertical=True), with some of the rays that reach the wall.

    rays: ``Deposits`` whose light is drawn, the strongest elements in their own
    colors. In these coordinates the reference orbit is straight, so that
    light paths are curved lines in bends."""
    from .post import locate

    ax = new_axes(ax, (9.0, 4.2))
    zf, sg = _z(z), _up(up) if vertical else 1.0
    s = np.linspace(*s_range, 1200)
    r = aperture(scene, table, s, [90, 270] if vertical else [0, 180]) * 1e3
    r = np.where(np.isfinite(r), r, np.nan)
    ax.plot(zf(s), sg * r[:, 0], color=INK, lw=1.2, label="wall")
    ax.plot(zf(s), -sg * r[:, 1], color=INK, lw=1.2)
    m = (sources.s >= s_range[0]) & (sources.s <= s_range[1])
    q = sources.y if vertical else sources.x
    for i, L, t in zip(range(len(table)), table.param["L"], table.type):
        a, b = table.s[i], table.s[i] + L
        if t == "BEND" and table.param["ANGLE"][i] != 0 and b > s_range[0] and a < s_range[1]:
            ax.axvspan(*zf(np.clip([a, b], *s_range)), color="#efefef", lw=0, zorder=0)
            if names and (b - a) > 0.03 * (s_range[1] - s_range[0]):
                ax.annotate(table.name[i], (zf(0.5 * (max(a, s_range[0]) + min(b, s_range[1]))), 1),
                            xycoords=("data", "axes fraction"), xytext=(0, 2), fontsize="x-small",
                            textcoords="offset points", ha="center", color=MUTED)
    if rays is not None and len(rays):
        top = [o.name for o in rays.by_element("element")]
        lab = rays.labels("element")
        w = np.cumsum(rays.power)
        pick = np.unique(np.searchsorted(w, (np.arange(n_rays) + 0.5) / n_rays * w[-1]))
        start = _source_points(sources, table, rays.source[pick])
        end, k = rays.point[pick], np.linspace(0, 1, 60)
        used = set()
        for a, b, name, near in zip(start, end, lab[pick], rays.emitted_at[pick]):
            pts = a + k[:, None] * (b - a)
            c = locate(pts, table, np.full(len(pts), near))
            j = top.index(name)
            color = SERIES[1 + j] if j < 4 else OTHER
            label = f"light from {name}" if j < 4 else "light from others"
            ax.plot(zf(c[:, 0]), sg * c[:, 2 if vertical else 1] * 1e3, color=color, lw=0.7,
                    alpha=0.8, label=None if label in used else label)
            used.add(label)
    ax.plot(zf(sources.s[m]), sg * q[m] * 1e3, color=DIRECT, lw=1.8, label="closed orbit")
    ax.set_xlim(*sorted(zf(np.asarray(s_range, dtype=float))))
    ax.legend(frameon=False, fontsize="small", loc="center left", bbox_to_anchor=(1.0, 0.5))
    y = ("y [mm]" if up is None else "height [mm]") if vertical else "x [mm]"
    if title and names:
        ax.set_title(title, loc="left", pad=16)
        title = None
    return style(ax, _zlabel(z, None), y, title)


def _source_points(sources, table, index):
    from .sources import global_sources

    u, inv = np.unique(index, return_inverse=True)
    return global_sources(sources, table, index=u)[0][inv]


def plot_reflectivity(reflectivity, angles, energies=None, ax=None, title=None):
    """How much a surface reflects against the photon energy, a line for each grazing angle [rad].
    reflectivity: function of energy [eV] and angle, such as ``optics.Reflectivity``."""
    ax = new_axes(ax, (6.5, 3.6))
    e = np.geomspace(30, 3e4, 400) if energies is None else np.asarray(energies, dtype=float)
    for color, a in zip(SERIES, np.atleast_1d(angles)):
        ax.plot(e, reflectivity(e, np.full(len(e), a)), color=color, lw=1.8,
                label=f"{1e3 * a:g} mrad")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    return style(ax, "Photon energy [eV]", "Reflectivity", title)


def plot_across(d, edges, by="element", axis="y", n=4, ax=None, up=None, title=None,
                center=0.0, length=None):
    """Power across the beam, W/mm against y (axis="y") or x, for the
    strongest sources (``by`` as in ``source_labels``) and the rest. edges in m.
    d: ``Deposits``, or {label: Deposits} to compare the totals of several cases. length:
    of the piece of wall that d covers [m]; gives the mean power density [W/mm^2]."""
    ax = new_axes(ax, (6.0, 4.0))
    edges = np.asarray(edges, dtype=float)
    sg = _up(up) if axis == "y" else 1.0
    if isinstance(d, Deposits):
        lab, names = d.labels(by), [r.name for r in d.by_element(by)]
        parts = [(q, d[lab == q], c) for q, c in zip(names[:n], SERIES)]
        if len(names) > n:
            parts.append(("others", d[~np.isin(lab, names[:n])], OTHER))
    else:
        parts = [(name, q, c) for (name, q), c in zip(d.items(), SERIES)]
    per = 1e-3 if length is None else 1e-6 / length
    for name, d, color in parts:
        p, error = d.histogram(d.y if axis == "y" else d.x, edges)
        w, place = per / np.diff(edges), sg * (edges - center) * 1e3
        ax.stairs(*_ordered(p * w, place), color=color, lw=1.6, label=name)
        _band(ax, p * w, error * w, place, color)
    if len(parts) > 1:
        ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    return style(ax, "height [mm]" if axis == "y" and up else f"{axis} [mm]",
                 "Power [W/mm]" if length is None else "Power density [W/mm$^2$]", title)


def plot_face(d: Deposits, x_edges, y_edges, ax=None, up=None, title=None, outline=None):
    """Power density on a surface across the beam (a step, a mask, a gasket),
    seen along the beam. outline: (n, 2) line x, y [m] to draw on top."""
    ax = new_axes(ax, (5.2, 4.4))
    xe, ye = np.asarray(x_edges, dtype=float), np.asarray(y_edges, dtype=float)
    p = np.histogram2d(d.x, d.y, bins=(xe, ye), weights=d.power)[0]
    p = p / np.diff(xe)[:, None] / np.diff(ye)[None, :] * 1e-6
    im = ax.pcolormesh(xe * 1e3, _up(up) * ye * 1e3, np.ma.masked_less_equal(p.T, 0), cmap=BLUES,
                       rasterized=True, vmin=0)
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Power density [W/mm²]", color=INK)
    cb.outline.set_visible(False)
    if outline is not None:
        q = np.asarray(outline) * 1e3
        ax.plot(q[:, 0], _up(up) * q[:, 1], color=INK, lw=1.2)
    ax.set_xlim(*(xe[[0, -1]] * 1e3))
    ax.set_ylim(*sorted(_up(up) * ye[[0, -1]] * 1e3))
    return style(ax, "x [mm]", "height [mm]" if up else "y [mm]", title, grid=None)


def plot_3d(scene, table, s_range, deposits=None, ax=None, z=None, up=None, n=4000, seed=1,
            title=None, squeeze=None, size=30.0, rings=40, view=(16, -72)):
    """The chamber as lines, with samples of the light on it: points chosen with a probability
    proportional to the power (direct light blue, light after a reflection red). Dark lines: the
    wall at the top, the bottom and both sides. rings: cross sections drawn, their number or
    their places s [m], or a ``Wall3D``: the cross sections of its file. squeeze: how much shorter
    s is drawn than x and y (default: a box of 3.4 : 1 : 1). view: height and
    direction of the eye [deg]; directions below 0 look from x < 0."""
    if ax is None:
        fig = plt.figure(figsize=(9, 4.6))
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), projection="3d", computed_zorder=False)
    zf, sg = _z(z), _up(up)

    def lines(s, a):
        r = aperture(scene, table, s + 1e-9, a) * 1e3
        r = np.where(np.isfinite(r), r, np.nan)
        return (np.broadcast_to(zf(s)[:, None], r.shape), r * np.cos(np.radians(a)),
                sg * r * np.sin(np.radians(a)))

    if isinstance(rings, Wall3D):
        # those of the file, but not closer than the eye can tell apart
        places = np.unique([q.s for q in rings.unrolled().sections])
        step = (s_range[1] - s_range[0]) / 330
        places = places[np.r_[True, np.diff(np.floor(places / step)) > 0]]
    elif np.ndim(rings) == 0:
        places = np.linspace(*s_range, rings)
    else:
        places = np.asarray(rings, dtype=float)
    places = places[(places >= s_range[0]) & (places < s_range[1])]
    Z, X, Y = lines(places, np.linspace(0, 360, 73))
    for q in zip(Z, X, Y):
        ax.plot(*q, color="#8f979f", lw=0.4, alpha=0.6)
    if deposits is not None:
        d = deposits[(deposits.s >= s_range[0]) & (deposits.s <= s_range[1])]
        rng = np.random.default_rng(seed)
        c = np.cumsum(d.power)
        i = np.searchsorted(c, rng.random(n) * c[-1])
        for m, color, name, part in (
                (d.order[i] > 0, SERIES[7], "after reflection", d.power[d.order > 0].sum()),
                (d.order[i] == 0, DIRECT, "direct", d.power[d.order == 0].sum())):
            k = i[m]
            if len(k):
                ax.scatter(zf(d.s[k]), d.x[k] * 1e3, sg * d.y[k] * 1e3, s=size / 10, color=color,
                           lw=0, label=f"{name}, {part:.3g} W", alpha=0.7)
        ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.97, 0.95), markerscale=3)
    Z, X, Y = lines(np.linspace(*s_range, 1201)[:-1], np.array([0.0, 90.0, 180.0, 270.0]))
    for q in zip(Z.T, X.T, Y.T):
        ax.plot(*q, color="#3d4854", lw=1.0)
    ax.set_xlim(*sorted(zf(np.asarray(s_range, dtype=float))))
    if squeeze is None:
        ax.set_box_aspect((3.4, 1, 1), zoom=1.25)
    else:
        ax.set_box_aspect((abs(s_range[1] - s_range[0]) * 1e3 / squeeze, np.nanmax(X) - np.nanmin(X),
                           np.nanmax(Y) - np.nanmin(Y)))
    ax.view_init(*view)
    ax.locator_params(axis="y", nbins=3)
    ax.locator_params(axis="z", nbins=5)
    for side in (ax.xaxis, ax.yaxis, ax.zaxis):
        side.set_pane_color((0.965, 0.965, 0.97, 1.0))
        side._axinfo["grid"].update(color="#d5d9de", linewidth=0.6)
    ax.set_xlabel(_zlabel(z, None), labelpad=14)
    ax.set_ylabel("x [mm]", labelpad=8)
    ax.set_zlabel("height [mm]" if up else "y [mm]")
    if title:
        ax.set_title(title, loc="left", x=0.05, y=0.93)
    return ax


def plot_temperature(result, axis, at, ax=None, title=None, names=("a", "b", "c"),
                     factor=1e3, unit="mm", contours=6):
    """Temperature of a ``HeatResult`` in the plane axis = at (rise above the
    water in K if this is at 0). names: names of the three axes."""
    ax = new_axes(ax, (6.4, 4.0))
    e = result.edges
    k = int(np.clip(np.searchsorted(e[axis], at, side="right") - 1, 0, len(e[axis]) - 2))
    i, j = (q for q in range(3) if q != axis)
    t = np.ma.masked_invalid(np.take(result.T, k, axis=axis))
    im = ax.pcolormesh(e[i] * factor, e[j] * factor, t.T, cmap=BLUES, rasterized=True)
    if contours and t.count() and t.max() > t.min():
        c = result.centers
        q = ax.contour(c[i] * factor, c[j] * factor, t.T, contours, colors=INK, linewidths=0.6)
        ax.clabel(q, fontsize="x-small")
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Temperature rise [K]", color=INK)
    cb.outline.set_visible(False)
    return style(ax, f"{names[i]} [{unit}]", f"{names[j]} [{unit}]", title, grid=None)


def plot_temperature_lines(result, axis, lines, ax=None, title=None, name="position",
                           factor=1e3, unit="mm"):
    """Temperature along an axis of a ``HeatResult``; lines: {label: (p, q)},
    the positions on the two other axes, for example depths below the
    surface."""
    ax = new_axes(ax, (7.0, 3.8))
    c = result.centers[axis]
    for color, (label, (p, q)) in zip(SERIES, lines.items()):
        x = np.empty((len(c), 3))
        i, j = (k for k in range(3) if k != axis)
        x[:, axis], x[:, i], x[:, j] = c, p, q
        ax.plot(c * factor, result.at(x), color=color, lw=1.8, label=label)
    if len(lines) > 1:
        ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    return style(ax, f"{name} [{unit}]", "Temperature rise [K]", title)


def plot_joints(found, n=15, ax=None, z=None, title=None, xlabel=None, floor=1e-3):
    """Result of ``joints.scan_joints``: power on every joint along the ring, from a
    flush gasket to the largest height, and the names of the n strongest."""
    ax = new_axes(ax, (9.0, 4.2))
    lit = [q for q in found if q.power > floor]
    if lit:
        x = _z(z)([q.s for q in lit])
        hs = sorted(lit[0].powers)
        ax.vlines(x, [max(q.flush, floor) for q in lit], [q.power for q in lit], color=OTHER,
                  lw=0.8)
        ax.plot(x, [max(q.flush, floor) for q in lit], "o", ms=3.5, color=SERIES[1], label="flush")
        ax.plot(x, [q.power for q in lit], "o", ms=4, color=DIRECT,
                label=f"stands out {1e3 * hs[-1]:g} mm")
        for i, (xi, q) in enumerate(sorted(zip(x, lit), key=lambda r: -r[1].power)[:n], 1):
            ax.annotate(str(i), (xi, q.power), (0, 5), textcoords="offset points", ha="center",
                        fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_ylim(floor, 4 * max(q.power for q in lit))
        ax.legend(frameon=False, ncols=2, loc="lower right")
    style(ax, _zlabel(z, xlabel), "Power on the gasket [W]", title)
    return ax
