"""Figures of pressures with matplotlib, in the style of ``shinku.kosen.plots``.

Every function draws on ``ax`` (or makes a new figure) and returns the axes.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm, Normalize

from ..kosen.plots import BLUES, INK, SERIES, new_axes, plt, style
from .units import convert

UNITS = {u: convert(1.0, "Pa", u) for u in ("Pa", "mbar", "Torr")}


def plot_pressure(profiles, ax=None, unit="Pa", log=True, title=None, xlabel="position [m]",
                  measured=None):
    """Pressure along a line. profiles: a ``Profile``, a result of ``Result.along``, or
    {name: (s, p [Pa])} for anything else (gases, cases, a ``Line``). measured: (s, p) points."""
    ax = new_axes(ax)
    if hasattr(profiles, "as_dict"):
        profiles = profiles.as_dict()
    if "s" in profiles:
        s = profiles["s"]
        profiles = {k: (s, v) for k, v in profiles.items() if k != "s"}
    names = [k for k in profiles if k != "total"]
    if len(names) == 1:
        profiles = {names[0]: profiles[names[0]]}
    if len(names) > len(SERIES):
        raise ValueError(f"more than {len(SERIES)} curves in one figure")
    f = UNITS[unit]
    if "total" in profiles:
        ax.plot(profiles["total"][0], f * np.asarray(profiles["total"][1]), color=INK, lw=2.2,
                label="total")
    for c, k in zip(SERIES, names):
        ax.plot(profiles[k][0], f * np.asarray(profiles[k][1]), color=c, lw=1.8, label=k)
    if measured is not None:
        ax.plot(measured[0], f * np.asarray(measured[1]), "o", mfc="white", mec=INK, label="measured")
    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, None)
    style(ax, xlabel, f"pressure [{unit}]", title)
    if len(ax.get_lines()) > 1:
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return ax


def plot_wall(result, gas=None, ax=None, unit="Pa", log=None, view=(25, -60), title=None,
              inside=True):
    """The chamber in 3D, coloured by the pressure on the wall (default: all gases).
    inside: leave out the walls between the viewer and the volume. log: default when
    the pressures differ by more than a factor of 10."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if ax is None:
        ax = plt.figure(figsize=(8, 5.5), layout="constrained").add_subplot(projection="3d")
    c, cell = result.triangles()
    p = UNITS[unit] * result.wall(gas)[cell]
    if inside:
        el, az = np.radians(view)
        eye = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        keep = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) @ eye > 0
        c, p = c[keep], p[keep]
    if log is None:
        log = p.max() > 10 * p.min() > 0
    norm = (LogNorm if log else Normalize)(p.min(), p.max())
    ax.add_collection3d(Poly3DCollection(c, facecolors=BLUES(norm(p)), linewidths=0,
                                         antialiased=False))
    lo, hi = c.min(axis=(0, 1)), c.max(axis=(0, 1))
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]), xlabel="x [m]",
           ylabel="y [m]", zlabel="z [m]")
    ax.set_box_aspect(np.maximum(hi - lo, 1e-9))
    ax.view_init(*view)
    for k, axis in enumerate((ax.xaxis, ax.yaxis, ax.zaxis)):
        axis.set_major_locator(plt.MaxNLocator(max(1, round(6 * (hi - lo)[k] / (hi - lo).max()))))
    ax.set_title(title or f"wall pressure, {gas or 'all gases'}", loc="left", color=INK)
    ax.figure.colorbar(plt.cm.ScalarMappable(norm, BLUES), ax=ax, shrink=0.7,
                       label=f"pressure [{unit}]")
    return ax


def plot_wall_map(patches, pressure, ax=None, unit="Pa", chamber=0, title=None):
    """A long chamber (``Patches``) unrolled: the wall pressure [Pa] by s and angle around
    the chamber, 0 = +x, 90 = +y of the wall; averaged over the faces of a cell."""
    ax = new_axes(ax)
    n, e = patches.n_angle, patches.s_edges
    k = patches.chamber[patches.patch_object] == chamber
    turn = np.round(patches.patch_angle[k] / (2 * np.pi / n)).astype(int) % n
    at = patches.cell[k] * n + turn
    a = np.bincount(at, patches.area[k], (len(e) - 1) * n)
    q = np.bincount(at, (patches.area * pressure)[k], (len(e) - 1) * n)
    q = UNITS[unit] * np.divide(q, a, out=np.full(len(a), np.nan), where=a > 0).reshape(-1, n)
    good = q[np.isfinite(q) & (q > 0)]
    log = good.max() > 10 * good.min()
    im = ax.pcolormesh(e, (np.arange(n + 1) - 0.5) * 360 / n, np.ma.masked_invalid(q.T), cmap=BLUES,
                       norm=(LogNorm if log else Normalize)(good.min(), good.max()), rasterized=True)
    ax.figure.colorbar(im, ax=ax, pad=0.01, label=f"pressure [{unit}]")
    ax.set_yticks([0, 90, 180, 270])
    return style(ax, "s [m]", "angle [deg]", title, grid=None)


def plot_history(history, ax=None, unit="Pa", title=None):
    """Mean pressure on the wall against time, total and by gas, of a ``pumpdown.History``."""
    ax, f = new_axes(ax), UNITS[unit]
    p, t = history.mean(), history.time
    if len(p) > 2:
        ax.plot(t, f * p["total"], color=INK, lw=2.2, label="total")
    for color, g in zip(SERIES, history.leaving):
        ax.plot(t, f * p[g], color=color, lw=1.5, label=g)
    ax.set_xscale("log")
    ax.set_yscale("log")
    top = f * p["total"].max()
    ax.set_ylim(max(ax.get_ylim()[0], 1e-12 * top), None)
    ax.legend(frameon=False)
    return style(ax, "time [s]", f"mean pressure on the wall [{unit}]", title)


def plot_balance(result, ax=None, title=None):
    """Where each gas goes: the share of every pump."""
    rows = [r for r in result.balance() if r[1] == "pump"]
    names = list(dict.fromkeys(r[2] for r in rows))
    if len(names) > len(SERIES):
        raise ValueError(f"more than {len(SERIES)} pumps: use Result.balance")
    gases = list(result.gases)
    ax = new_axes(ax, (8.0, 0.8 + 0.5 * len(gases)))
    left = np.zeros(len(gases))
    for c, n in zip(SERIES, names):
        v = np.array([next((100 * r[4] for r in rows if r[0] == g and r[2] == n), 0.0)
                      for g in gases])
        ax.barh(gases, v, left=left, color=c, height=0.62, edgecolor="white", label=n)
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return style(ax, "share of the gas pumped [%]", None, title, grid="x")


def plot_speeds(cases, ax=None, title=None, ylabel="effective speed [m$^3$/s]"):
    """Speeds or conductances by gas for some cases: {name: PortSpeed, Conductance or
    {gas: m^3/s}}."""
    ax = new_axes(ax)
    data = {n: getattr(q, "speed", getattr(q, "value", q)) for n, q in cases.items()}
    gases = list(dict.fromkeys(g for q in data.values() for g in q))
    width = 0.8 / len(data)
    for k, (c, (n, q)) in enumerate(zip(SERIES, data.items())):
        x = np.arange(len(gases)) + (k - (len(data) - 1) / 2) * width
        e = getattr(cases[n], "error", None)
        ax.bar(x, [q.get(g, 0.0) for g in gases], width * 0.92, color=c, label=n,
               yerr=None if e is None else [e.get(g, 0.0) for g in gases],
               error_kw={"ecolor": INK, "lw": 1})
    ax.set_xticks(range(len(gases)), gases)
    if len(data) > 1:
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return style(ax, None, ylabel, title)


def plot_unusual(readings, found, ax=None, n=6, unit="Pa", title=None):
    """Pressure against time of the gauges of ``gauges.unusual``, with the middle of all gauges;
    medians over 6 h with a steady beam near its usual top current. Bars: 10 to 90 % of the
    readings in the 6 h."""
    ax = new_axes(ax, (8.0, 3.8))
    r = readings
    m = r.steady() & (r.current > 0.8 * np.nanpercentile(
        np.where(r.current > 0.1, r.current, np.nan), 90))
    k = np.nonzero(m)[0]
    block = (r.time[k] - r.time[0]) // np.timedelta64(6, "h")
    b = [k[block == q] for q in np.unique(block)]
    t = [r.time[q[len(q) // 2]] for q in b]
    f = UNITS[unit]
    every = np.nanmedian(np.array([np.nanmedian(r.pressure[q], axis=0) for q in b]), axis=1)
    ax.plot(t, f * every, color=INK, lw=2.0, label="median of all")
    names = list(dict.fromkeys(q.name for q in found))[:min(n, len(SERIES))]
    for c, name in zip(SERIES, names):
        i = r.names.index(name)
        lo, mid, hi = f * np.array([np.nanpercentile(r.pressure[q, i], (10, 50, 90)) for q in b]).T
        ax.errorbar(t, mid, (mid - lo, hi - mid), fmt=".", ms=4, lw=0.8, color=c, label=name)
    ax.set_yscale("log")
    ax.figure.autofmt_xdate()
    style(ax, None, f"pressure [{unit}]", title)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return ax


def plot_scrubbing(history, without=(), ax=None, unit="Pa", title=None):
    """dP/dI against beam dose of ``scrubbing.history``: mean of all gauges, median, and the mean
    without the gauges named. Bars: standard error of the mean, from the spread of the gauges."""
    h, f = history, UNITS[unit]

    def mean(names, **options):
        y = f * h.mean(names)
        k = ~np.isin(h.names, list(names))
        error = [f * np.nanstd(q[k], ddof=1) / np.sqrt(np.isfinite(q[k]).sum())
                 if np.isfinite(q[k]).sum() > 1 else 0.0 for q in h.rise]
        low = np.minimum(error, 0.9 * np.abs(y))       # a logarithmic axis does not reach zero
        ax.errorbar(h.dose, y, (low, error), fmt="o-", lw=2.0, elinewidth=1.0, capsize=2, ms=5,
                    **options)

    ax = new_axes(ax, (6.4, 4.0))
    mean((), color=INK, label="mean of all")
    if len(without):
        mean(without, color=SERIES[0], label=f"without {len(without)} gauges")
    ax.plot(h.dose, f * h.median(), "s--", color=SERIES[1], lw=1.2, ms=4, label="median")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "beam dose [A h]", f"dP/dI [{unit}/A]", title)
    ax.legend(frameon=False)
    return ax


def plot_comparison(comparison, ax=None, title=None, names=5):
    """Measured against calculated and scaled, one point a gauge, with lines at a factor 2; the
    farthest gauges are named."""
    c = comparison
    ax = new_axes(ax, (5.2, 4.8))
    x = c.scale * c.calculated
    ends = np.array([min(x.min(), c.measured.min()) / 1.5, max(x.max(), c.measured.max()) * 1.5])
    ax.plot(ends, ends, color=INK, lw=1.2)
    for f in (0.5, 2.0):
        ax.plot(ends, f * ends, color=INK, lw=0.8, ls="--")
    ax.plot(x, c.measured, "o", ms=4, color=SERIES[0], alpha=0.7)
    for i in np.argsort(-np.abs(np.log(c.ratio)))[:names]:
        ax.annotate(c.names[i], (x[i], c.measured[i]), xytext=(4, 3), textcoords="offset points",
                    fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ends)
    ax.set_ylim(ends)
    return style(ax, f"calculated x {c.scale:.3g}", "measured", title)


def plot_factor(result, unit="Pa"):
    """The pressure on the beam as the gauges would read it, the gauges, and the range of the
    factors (``factor.Result``). Returns the figure."""
    m, c = result.model, result.case
    varied = bool(result.values)
    fig, ax = plt.subplots(1, 2 if varied else 1, figsize=(12 if varied else 8.5, 4), squeeze=False,
                           gridspec_kw={"width_ratios": [2.2, 1]} if varied else None)
    a = ax[0, 0]
    y = sum(w * c.pressure[g] for g, w in m.weights()["reading"].items())
    f = np.ones(len(m.s)) if result.fit is None else result.fit.along(m.s)
    a.semilogy(m.s, y * f * UNITS[unit], lw=0.9, color="#1f5fad", label="on the beam, as N$_2$")
    if result.fit is None:
        at, v, name = m.gauge_s, c.reading, "gauges, calculated"
    else:
        at, v, name = result.fit.s, result.fit.measured, "gauges, measured"
    a.semilogy(at, np.asarray(v) * UNITS[unit], "o", ms=4, color="#d1702a", label=name)
    a.set_xlabel("s [m]")
    a.set_ylabel(f"pressure [{unit}]" + ("" if result.fit else ", level not fixed"))
    a.set_xlim(0, m.length)
    a.grid(alpha=0.25)
    a.legend(fontsize=9)
    if varied:
        b = ax[0, 1]
        data = result.varied_fit or result.varied
        for k, color in zip(data, ("#1f5fad", "#8a8a8a", "#d1702a")):
            b.hist(np.log10(data[k]), bins=25, histtype="step", lw=1.6, color=color,
                   label=f"{k}: {np.median(data[k]):.2g}")
        t = [v for v in (0.2, 0.5, 1, 2, 5, 10, 20, 50) if min(map(np.min, data.values())) / 1.3 < v
             < 1.3 * max(map(np.max, data.values()))]
        b.set_xticks(np.log10(t), [f"{v:g}" for v in t])
        b.set_xlabel("mean on the beam / mean of the gauges")
        b.set_ylabel("variants")
        b.legend(fontsize=9)
    fig.tight_layout()
    return fig
