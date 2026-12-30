"""What a temperature depends on: the heat in every cell, the water and its heat transfer
(docs/research.md)."""

from typing import NamedTuple

import numpy as np

from ..kosen.heat import HeatResult, _linear, _Solver


class TemperatureSensitivity(NamedTuple):
    """Result of ``temperature_sensitivity``. The value is a weighted sum of the temperatures of the
    cells; the derivatives are those of this sum."""

    value: float              # [°C]
    power: np.ndarray         # per heat in every cell [K/W], 0 outside the material
    water: dict               # per temperature of each cooling [K/K]
    film: dict                # per heat transfer coefficient of each cooling [K / (W/m²K)]
    result: HeatResult


def temperature_sensitivity(model, at, tol=1e-10) -> TemperatureSensitivity:
    """How one temperature of a ``shinku.kosen.heat.HeatModel`` depends on everything, from one more
    solution. at: a point of the model, for the temperature of the cell that contains it; or weights,
    an array with the shape of the cells or a function that takes the HeatResult and returns one.

    The model is linear: with the water at 0 °C, the temperature for any other heat is ``(power *
    heat).sum()``. With a mirror plane, the heat is that of the whole body and falls on both sides
    alike. The value is that inside a cell; a heated surface is hotter
    (``HeatResult.peak(surface=True)``)."""
    solver = _Solver(model, 1.0)
    result = solver.solve(tol)
    a, t, links, film, share = solver.system
    if callable(at):
        w = np.asarray(at(result), float)
    elif np.shape(at) == (3,):
        inside = [e[0] <= x <= e[-1] for e, x in zip(result.edges, at)]
        cell = tuple(np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
                     for e, x in zip(result.edges, at))
        w = np.zeros(result.T.shape)
        w[cell] = 1.0
        if not all(inside) or not solver.solid[cell]:
            raise ValueError(f"there is no material at {tuple(at)}")
    else:
        w = np.asarray(at, float)
    if w.shape != result.T.shape or not np.isfinite(w).all() or np.any(w[~solver.solid]):
        raise ValueError("weights: one finite number per cell, 0 outside the material")
    y = _linear(a, w[solver.solid], tol)                    # the matrix is symmetric
    power = np.zeros(result.T.shape)
    power[solver.solid] = share * y
    water, by_h = {}, {}
    for (link, i, g), dg in zip(links, film):
        water[link.name] = water.get(link.name, 0.0) + float(y[i] @ g)
        by_h[link.name] = by_h.get(link.name, 0.0) + float(
            (y[i] * (link.temperature - t[i])) @ dg)
    return TemperatureSensitivity(float(w[solver.solid] @ t), power, water, by_h, result)
