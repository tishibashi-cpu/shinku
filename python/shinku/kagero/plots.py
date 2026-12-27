"""Figures of a lifetime calculation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..result import save

NEAR = 150          # pieces of the ring in the loss map
COLORS = ("#2a6fbb", "#d1702a", "#3b9b6d", "#8a5fb0", "#8c8c8c", "#b5475d", "#5b8f9c")


def _bins(r, n=600):
    """Means over pieces of the ring: (s, f(y))."""
    o = r.ring.optics
    k = np.minimum((o.s / o.circumference * n).astype(int), n - 1)
    w = np.bincount(k, r.weight, n)
    ok = w > 0
    return (np.arange(n)[ok] + 0.5) * o.circumference / n, \
        lambda y: np.bincount(k, r.weight * y, n)[ok] / w[ok]


def along(r, axes):
    """beta, pressure and accumulated losses along the ring."""
    o = r.ring.optics
    s, mean = _bins(r)
    a = axes[0]
    for k, name in enumerate(("x", "y")):
        a.plot(s, mean(o.beta[:, k]), color=COLORS[k], lw=1, label=rf"$\beta_{name}$")
    a.set_yscale("log")
    a.set_ylabel("beta [m]")
    a.legend(loc="upper right", ncol=2, fontsize=8)
    a = axes[1]
    for i, g in enumerate(r.gases):
        y = mean(sum(e.gases.get(g, 0) * np.ones(len(o.s)) for e in r.entries))
        a.plot(s, np.where(y > 0, y, np.nan), color=COLORS[i % len(COLORS)], lw=1, label=g)
    a.set_yscale("log")
    a.set_ylabel("partial pressure [Pa]")
    a.legend(loc="upper right", ncol=4, fontsize=8)
    a = axes[2]
    y = np.cumsum(r.local.sum((0, 1, 2)) * r.weight) / r.rate * 100
    a.plot(o.s, y, color=COLORS[0], lw=1.5)
    a.set_ylabel("losses from s = 0 on [%]")
    a.set_ylim(0, 100)
    a.set_xlabel("s [m]")
    for a in axes:
        a.set_xlim(0, o.circumference)
        a.grid(alpha=0.25)


def shares(r, ax):
    """Bars: the share of each section in the losses by the residual gas."""
    q = r.by("section")
    y = np.arange(len(q))[::-1]
    v = 100 * np.array(list(q.values())) / r.rate
    ax.barh(y, v, color=COLORS[0], height=0.6)
    for a, b in zip(y, v):
        ax.text(b + 0.01 * v.max(), a, f"{b:.1f} %", va="center", fontsize=9)
    ax.set_yticks(y, list(q))
    ax.set_xlim(0, 1.15 * v.max())
    ax.set_xlabel("share of the losses from the residual gas [%]")


def losses(r, ax):
    """Share of the losses in pieces of the ring, coloured by section."""
    o = r.ring.optics
    m = r.map(o.circumference / NEAR)
    y = r.local.sum((0, 1, 2)) * r.weight / r.rate * 100
    k = np.minimum((o.s / o.circumference * NEAR).astype(int), NEAR - 1)
    low = np.zeros(NEAR)
    for i, (name, mask) in enumerate(r._masks().items()):
        h = np.bincount(k, y * mask, NEAR)
        grey = name == "rest" or i >= len(COLORS)
        ax.bar(m[:, 0], h, m[:, 1] - m[:, 0], bottom=low, align="edge",
               color="0.75" if grey else COLORS[i], label=f"{name}  {h.sum():.1f} %")
        low += h
    ax.set_xlim(0, o.circumference)
    ax.set_xlabel("s [m]")
    ax.set_ylabel(f"share of the gas losses in {m[0, 1]:.3g} m [%]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")


def momentum(r, ax):
    """Local momentum acceptance from tracking."""
    t = r.ring.touschek
    for k, (y, name) in enumerate(((t.high, "tracking"), (-t.low, None))):
        ax.plot(t.s, 100 * y, "o-", color=COLORS[0], ms=3, lw=1, label=name)
        ax.plot(t.s, 100 * t.linear * (1 - 2 * k), "--", color=COLORS[1], lw=1,
                label=None if k else "linear motion")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("s [m]")
    ax.set_ylabel("momentum change that survives [%]")
    ax.set_xlim(0, r.ring.optics.circumference)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)


def dynamic(r, ax):
    """Dynamic aperture and linear aperture in the plane of the two amplitudes."""
    a, d = r.ring.aperture, r.ring.dynamic
    t = np.linspace(0, 0.5 * np.pi, 100)
    rad = np.interp(t, a.t, a.radius)
    ax.plot(1e3 * a.a[0] * rad * np.cos(t), 1e3 * a.a[1] * rad * np.sin(t), "--", color=COLORS[1],
            label="linear motion")
    ax.plot(*(1e3 * d.a.T), "o-", color=COLORS[0], ms=4, label="tracking")
    ax.set_xlabel(r"$\sqrt{2 J_1}$ [$10^{-3}$ m$^{1/2}$]")
    ax.set_ylabel(r"$\sqrt{2 J_2}$ [$10^{-3}$ m$^{1/2}$]")
    ax.set_xlim(0)
    ax.set_ylim(0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)


def ranges(r, ax):
    """Lifetimes for inputs drawn from their ranges."""
    t = r.sample() / 60
    ax.hist(t, np.geomspace(t.min(), t.max(), 50), color=COLORS[0])
    ax.set_xscale("log")
    for q in np.percentile(t, [2.5, 50, 97.5]):
        ax.axvline(q, color="0.3", lw=1, ls="--")
    ax.set_xlabel("lifetime from the residual gas [min]")
    ax.set_ylabel("samples")


def drawings(r) -> dict:
    """The figures by name, each as a function of the axes; "ring" takes and returns three."""
    def one(draw, size, rows=1):
        def f(ax=None):
            if ax is None:
                import matplotlib.pyplot as plt
                _, ax = plt.subplots(rows, 1, figsize=size, sharex=True, constrained_layout=True)
            draw(r, ax)
            return ax
        return f

    out = {"ring": one(along, (9, 8), 3), "shares": one(shares, (7, 1 + 0.45 * len(r.by("section")))),
           "map": one(losses, (9, 4))}
    if r._inputs():
        out["range"] = one(ranges, (6, 4))
    if r.ring.touschek and r.ring.touschek.s is not None:
        out["momentum"] = one(momentum, (9, 4))
    if r.ring.dynamic:
        out["dynamic"] = one(dynamic, (5.5, 4.5))
    return out


def figures(r, out):
    """All figures of a ``Lifetime`` as PNG files into the folder ``out``."""
    save(drawings(r), Path(out), dpi=150)
