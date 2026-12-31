"""Along a ``shinku.kiryu.line.Line``: gas loads and pumping speeds from readings, how the beam loss
depends on each pump, and where more pumps and gauges help most (docs/research.md)."""

from copy import copy
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from ..kagero.scatter import rate
from ..kiryu.gas import mean_speed
from ..kiryu.line import Line


def _array(x, shape=None, positive=False):
    a = np.asarray(x, dtype=float)
    if shape is not None:
        a = np.broadcast_to(a, shape)
    if not np.isfinite(a).all() or np.any(a <= 0 if positive else a < 0):
        raise ValueError("expected finite physical data in range")
    return a


def _matrix(line):
    _array(line.speed)
    _array(line.gas)
    _array(line.duct, positive=True)
    _array(line.length, positive=True)
    return line.matrix()


def loss_weights(line, sigma, temperature=293.15, circumference=None):
    """Loss rate of the beam per pressure [1/s/Pa] for each cell: weights @ pressure is the
    loss rate from the gas. sigma: cross sections of ``shinku.kagero.scatter`` [m²], one or one per
    cell. temperature: of the gas [K]. circumference [m]: needed when the line is only a part of the
    ring; the rest then adds nothing."""
    if circumference is None:
        if not line.ring:
            raise ValueError("the line is not a whole ring: give the circumference")
        circumference = line.length.sum()
    return rate(_array(sigma, line.s.shape), 1.0, _array(temperature, line.s.shape, True)) * (
        line.length / float(_array(circumference, positive=True))
    )


@dataclass
class Gas:
    """One gas at one operating point. The gas and the speeds of ``line`` are the known part; the
    unknown parameters x add source @ x and pump @ x to them."""

    line: Line
    source: np.ndarray        # (cells, parameters) [Pa m³/s]
    pump: np.ndarray          # (cells, parameters) [m³/s]
    response: np.ndarray      # (readings, cells): from the pressures to gauges, RGA or loss rates


@dataclass
class Observation:
    """Readings at one operating point: the sum of what all gases give. Take off first what the gas
    does not cause, such as the Touschek part of a loss rate."""

    gases: list[Gas]
    data: np.ndarray          # the readings
    error: np.ndarray         # their standard deviations, independent of each other


class _Errors(NamedTuple):
    std: np.ndarray             # of the parameters, linear approximation; inf: not determined
    covariance: np.ndarray      # nan unless all are determined
    rank: int
    singular: np.ndarray        # one for each parameter, largest first


def _errors(jacobian):
    """From one decomposition of the jacobian. Its normal matrix has the square of the condition
    number, and its inverse is lost when two readings are nearly proportional."""
    _, s, v = np.linalg.svd(jacobian, full_matrices=True)
    s = np.r_[s, np.zeros(len(v) - len(s))]
    known = s > s.max() * max(jacobian.shape) * np.finfo(float).eps
    b = v[known].T / s[known]
    std = np.sqrt(np.sum(b**2, axis=1))
    std[np.any(np.abs(v[~known]) > 1e-8, axis=0)] = np.inf
    cov = b @ b.T if known.all() else np.full((len(v), len(v)), np.nan)
    return _Errors(std, cov, int(known.sum()), s)


def reconstruct(observations, start, *, prior=None, prior_error=None):
    """Parameters x >= 0, shared by all observations, by weighted least squares.

    start: where the search begins; it should not change the result, so try several. prior,
    prior_error: what is known about x without the readings, as mean and standard deviation
    (inf: nothing). Returns the OptimizeResult of SciPy with, in addition,

    ``std``  standard deviations of x from the readings and the prior; linear approximation, not
        valid for a parameter that ends at 0
    ``data_std``  the same from the readings alone; inf: they do not determine this parameter
    ``covariance``  of x, as for ``std``: the error of a ratio or a sum of parameters needs it; nan
        when some parameter is not determined
    ``pressures``  [observation][gas], per cell [Pa]
    ``predictions``  the readings that belong to x, per observation
    ``data_jacobian``  d(reading)/dx divided by the error of the reading, all observations in a row
    ``singular_values``  of data_jacobian, one for each parameter, largest first: 1 / value is the
        error of one combination of parameters
    ``data_condition``  the largest over the smallest of them; inf: some combination is not determined
    ``data_rank``  the rank of data_jacobian: how many combinations the readings determine
    ``rank``  the same for the readings and the prior together
    ``identifiable``  whether the rank is full. This is a local statement and does not say that the
        errors are small: look at ``data_std``
    """
    x0 = _array(start, positive=True)
    if x0.ndim != 1 or not x0.size or not observations:
        raise ValueError("need parameters and observations")
    if (prior is None) != (prior_error is None):
        raise ValueError("give prior and prior_error together")
    if prior is not None:
        prior = _array(prior, x0.shape)
        sd = np.broadcast_to(np.asarray(prior_error, float), x0.shape)
        if not np.all(sd > 0):
            raise ValueError("prior_error must be above 0")
    blocks = []
    for obs in observations:
        data = np.asarray(obs.data, float)
        if data.ndim != 1 or not data.size or not np.isfinite(data).all() or not obs.gases:
            raise ValueError("invalid observations")
        gases = []
        for g in obs.gases:
            n = len(g.line.s)
            q, s, h = map(_array, (g.source, g.pump, g.response))
            if q.shape != (n, x0.size) or s.shape != q.shape or h.shape != (data.size, n):
                raise ValueError("inconsistent basis or observation dimensions")
            if not np.any(g.line.speed > 0) and s.any():
                # every pump is unknown: the matrix of the known part has no inverse, and needs none
                some = copy(g.line)
                some.speed = np.ones(n)
                gases.append((_matrix(some) - diags(some.speed), g.line.gas, q, s, h))
            else:
                gases.append((_matrix(g.line), g.line.gas, q, s, h))
        blocks.append((gases, data, _array(obs.error, data.shape, True)))

    def evaluate(x):
        residual, jac, pressures, predictions = [], [], [], []
        for gases, data, err in blocks:
            pred = np.zeros_like(data)
            derivative = np.zeros((len(data), len(x)))
            group = []
            for a, background, q, s, h in gases:
                lu = splu((a + diags(s @ x)).tocsc())
                p = lu.solve(background + q @ x)
                group.append(p)
                pred += h @ p
                derivative += h @ lu.solve(q - s * p[:, None])
            predictions.append(pred)
            pressures.append(group)
            residual.append((pred - data) / err)
            jac.append(derivative / err[:, None])
        j = np.vstack(jac)
        if prior is not None:
            residual.append((x - prior) / sd)
            jac.append(np.diag(1 / sd))
        return np.concatenate(residual), np.vstack(jac), j, pressures, predictions

    result = least_squares(
        lambda x: evaluate(x)[0], x0, jac=lambda x: evaluate(x)[1], bounds=(0, np.inf)
    )
    if not result.success:
        raise RuntimeError(result.message)
    _, every, j, result.pressures, result.predictions = evaluate(result.x)
    result.data_jacobian = j
    result.std, result.covariance, result.rank, _ = _errors(every)
    result.data_std, _, result.data_rank, s = _errors(j)
    result.singular_values = s
    result.data_condition = s[0] / s[-1] if result.data_rank == len(x0) else np.inf
    result.identifiable = result.data_rank == len(x0)
    return result


class Sensitivity(NamedTuple):
    """Result of ``sensitivity``."""

    pressure: np.ndarray      # per cell [Pa]
    loss: float               # weights @ pressure
    by_gas: np.ndarray        # d(loss)/d(gas load) per cell
    by_speed: np.ndarray      # d(loss)/d(pumping speed) per cell, never above 0


def sensitivity(line, weights, added=0.0) -> Sensitivity:
    """How a weighted sum of the pressures (``loss_weights``, or 1 / number of cells for the mean)
    depends on the gas load and the pumping speed of every cell, from one more solution with the
    transposed matrix. added: more speed per cell [m³/s]. Light, yields and optics stay fixed."""
    a = _matrix(line) + diags(_array(added, line.s.shape))
    lu = splu(a.tocsc())
    p = lu.solve(line.gas)
    w = _array(weights, line.s.shape)
    adj = lu.solve(w, trans="T")
    return Sensitivity(p, float(w @ p), adj, -adj * p)


class ChamberSensitivity(NamedTuple):
    """Result of ``chamber_sensitivity``. First axis: the points of the view."""

    pressure: np.ndarray      # [Pa]
    by_gas: np.ndarray        # per molecule/s from each patch [Pa s]
    by_sticking: dict         # per sticking of each pump [Pa], never above 0
    by_speed: dict            # per speed of each pump at its surface [Pa / (m³/s)]


def chamber_sensitivity(model, source, view, gas="CO") -> ChamberSensitivity:
    """``sensitivity`` in three dimensions: how the pressures at the points of a ``view`` depend on
    the gas from every patch and on every pump of a ``shinku.kiryu.solve.Kiryu``, from one more
    solution for each point. source: molecules/s from each patch.

    A pump that keeps more molecules acts like a patch that gives off less. These are slopes for
    small changes: a pump with twice the speed gives less than twice the effect."""
    state = model.solve(source, gas)
    by_gas = np.atleast_2d(model.response(view, gas))
    area = model.exchange.area
    arriving = area * state.rate
    sticking, speed = {}, {}
    for pump in model.pumps:
        strips = model.strip_area[pump.strips]
        part = np.bincount(model.patches.strip_patch[pump.strips], weights=strips, minlength=len(area))
        part = part / np.where(area > 0, area, 1.0)
        sticking[pump.name] = -by_gas @ (arriving * part)
        speed[pump.name] = sticking[pump.name] * 4 / (
            strips.sum() * mean_speed(gas, model.temperature))
    return ChamberSensitivity(np.atleast_1d(state.pressure_at(view)), by_gas, sticking, speed)


def allocate(line, weights, budget, candidates=None, limit=np.inf):
    """Speed to add to each cell [m³/s] so that weights @ pressure is smallest at a fixed total.

    budget: the total [m³/s], for one gas, at the beam pipe. candidates: indices of the cells where
    a pump can go (default: all). limit: largest added speed [m³/s] of a candidate, one or one for each,
    e.g. the conductance of its port. The problem is convex, so there is no better solution."""
    budget = float(_array(budget, positive=True))
    ids = np.arange(len(line.s)) if candidates is None else np.asarray(candidates)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) == 0
        or len(np.unique(ids)) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= len(line.s))
    ):
        raise ValueError("invalid candidate cells")
    cap = np.asarray(limit, float)
    if np.isnan(cap).any() or np.any(cap <= 0):
        raise ValueError("limit must be above 0")
    cap = np.minimum(np.broadcast_to(cap, ids.shape) / budget, 1.0)
    if cap.sum() < 1 - 1e-9:
        raise ValueError("the limits of the candidates add up to less than the budget")
    scale = sensitivity(line, weights).loss
    if scale <= 0:
        raise ValueError("need nonzero loss")

    def expand(x):
        a = np.zeros_like(line.speed)
        a[ids] = budget * x
        return a

    def cost(x):
        _, value, _, grad = sensitivity(line, weights, expand(x))
        return value / scale, grad[ids] * budget / scale

    result = minimize(
        cost,
        cap / cap.sum(),
        jac=True,
        method="SLSQP",
        bounds=[(0, c) for c in cap],
        constraints={"type": "eq", "fun": lambda x: x.sum() - 1, "jac": lambda x: np.ones_like(x)},
        options={"ftol": 1e-11, "maxiter": 300},
    )
    if not result.success or abs(result.x.sum() - 1) > 1e-7:
        raise RuntimeError(result.message)
    return expand(result.x)


def select_gauges(jacobian, count, prior_error, existing=None):
    """The ``count`` readings that together say most about the parameters, chosen one after the other,
    each the one with the largest gain of information given those before (greedy D-optimal design).

    jacobian: a row for each possible reading, as in ``reconstruct(...).data_jacobian``: derivatives
    divided by the error of the reading. prior_error: standard deviations of the parameters before.
    existing: rows of the readings that are there already. Returns (indices of the rows in
    the order of choice, standard deviations of the parameters with them); linear approximation."""
    h = np.asarray(jacobian, float)
    if (
        h.ndim != 2
        or not h.size
        or not np.isfinite(h).all()
        or not isinstance(count, int)
        or not 1 <= count <= len(h)
    ):
        raise ValueError("invalid sensitivities or gauge count")
    info = np.diag(_array(prior_error, (h.shape[1],), True) ** -2)
    if existing is not None:
        fixed = np.asarray(existing, float)
        if fixed.ndim != 2 or fixed.shape[1] != h.shape[1] or not np.isfinite(fixed).all():
            raise ValueError("invalid fixed measurements")
        info += fixed.T @ fixed
    chosen = []
    for _ in range(count):
        gain = np.sum(h * np.linalg.solve(info, h.T).T, axis=1)
        gain[chosen] = -np.inf
        i = int(gain.argmax())
        chosen.append(i)
        info += np.outer(h[i], h[i])
    return chosen, np.sqrt(np.diag(np.linalg.inv(info)))
