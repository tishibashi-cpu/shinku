"""Touschek lifetime: what it depends on, when the tracking is fine enough, and where the particles
are lost (docs/research.md)."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from .._check import array as _array
from ..kagero import touschek as ts


class Elasticity(NamedTuple):
    """Result of ``lifetime_elasticity``: percent of lifetime per percent of each quantity."""

    lifetime: float           # [s]
    low: np.ndarray           # of the largest energy loss that survives, per place of the optics
    high: np.ndarray          # and of the largest gain
    beam: dict                # of e1, e2, sigma_z, sigma_delta at the same acceptance


def lifetime_elasticity(optics, particles, low, high, *, e1, e2, sigma_z, sigma_delta,
                        step=1e-3) -> Elasticity:
    """d log(lifetime) / d log(quantity) of the Touschek lifetime.

    low, high: momentum acceptance at the places of the optics (numbers or arrays, both > 0). The
    sum over the places is what a change of the acceptance of the whole ring does. Optics and
    acceptance stay as they are when the beam changes."""
    given = dict(e1=e1, e2=e2, sigma_z=sigma_z, sigma_delta=sigma_delta)
    for v in given.values():
        _array(v, positive=True)
    w = 0.5 * optics.weights() / optics.circumference
    limits = [_array(np.broadcast_to(v, w.shape), positive=True) for v in (low, high)]
    n = float(_array(particles, positive=True))
    up, down = np.exp(step), np.exp(-step)

    def total(**change):
        b = ts.beam(optics, **{**given, **change})
        return sum(w @ ts.loss_rate(b, d, n) for d in limits)

    b = ts.beam(optics, **given)
    rate = total()
    place = [w * (ts.loss_rate(b, d * down, n) - ts.loss_rate(b, d * up, n)) / (2 * step * rate)
             for d in limits]
    beam = {k: float(np.log(total(**{k: v * down}) / total(**{k: v * up})) / (2 * step))
            for k, v in given.items()}
    return Elasticity(float(1 / rate), *place, beam)


def converge(track, beam, particles, highest, levels=((30, 500), (60, 1000), (120, 2000), (240, 4000)),
             tolerance=0.02, stable=2):
    """(converged, history): the lifetime with more and more (places, turns), until ``stable``
    changes in a row are below the tolerance. highest: as for ``shinku.kagero.touschek.tracked``; a level
    where a particle with this change of momentum survives does not count. history: dicts with places,
    turns, lifetime [s], error [s] from the number of places, change, limited, and the ``Touschek``.

    Places and turns grow together, so a change does not tell which of them matters, and a small
    change is no proof."""
    if not 0 < tolerance < 1 or stable < 1:
        raise ValueError("tolerance must be from 0 to 1, stable at least 1")
    if any(b[0] < a[0] or b[1] < a[1] or tuple(a) == tuple(b) for a, b in zip(levels, levels[1:])):
        raise ValueError("every level must have more places or turns than the one before")
    history, good = [], 0
    for places, turns in levels:
        r, _ = ts.tracked(replace(track, turns=turns), track.optics, track.aperture, beam, particles,
                          places, highest)
        limited = bool(np.any(np.r_[r.low, r.high] > 0.999 * highest))
        last = history[-1] if history else None
        change = r.lifetime / last["lifetime"] - 1 if last else np.nan
        ok = last and not limited and not last["limited"] and abs(change) < tolerance
        good = good + 1 if ok else 0
        history.append(dict(places=places, turns=turns, lifetime=r.lifetime,
                            error=r.error * r.lifetime**2, change=change, limited=limited, touschek=r))
        if good >= stable:
            break
    return good >= stable, history


def with_tracked_acceptance(ring, touschek=None):
    """The ``shinku.kagero.lifetime.Ring`` with the energy loss that survives the tracking, between
    the places tracked, also for bremsstrahlung on the gas. By default Kagero takes the linear
    acceptance there. touschek: default that of the ring. The places tracked are those that matter
    for the Touschek effect: look whether they are close enough together where the pressure is
    high."""
    t = ring.touschek if touschek is None else touschek
    if t is None or t.s is None:
        raise ValueError("nothing was tracked")
    if t.highest and np.any(t.low > 0.999 * t.highest):
        raise ValueError("the largest energy loss tried survives: raise highest")
    k = np.argsort(t.s)
    o = ring.optics
    return replace(ring, acceptance=np.interp(o.s, t.s[k], t.low[k], period=o.circumference),
                   touschek=t)


@dataclass
class LossMap:
    """Result of ``loss_map``. Rates per particle of the bunch and second; the sum is 1 / lifetime."""

    s: np.ndarray             # places of the collisions [m]
    kicks: np.ndarray         # changes of momentum tried, negative ones first
    weight: np.ndarray        # (places, kicks): rate of such collisions
    row: np.ndarray           # (places, kicks): where they are lost, row of the element table, -1: not
    turn: np.ndarray          # and in which turn
    table: object             # the element table

    @property
    def rate(self) -> float:
        """All losses [1/s]."""
        return float(self.weight[self.row >= 0].sum())

    @property
    def lifetime(self) -> float:
        """[s]"""
        return 1 / self.rate

    def by_element(self) -> np.ndarray:
        """Rate for every row of the element table [1/s]."""
        lost = self.row >= 0
        return np.bincount(self.row[lost], self.weight[lost], len(self.table.s))

    def largest(self, n=10) -> list:
        """(name of the element at whose entrance they are lost, s [m], share) of the n places
        with most losses."""
        y = self.by_element() / self.rate
        k = [i for i in np.argsort(-y)[:n] if y[i] > 0]
        return [(self.table.name[i], float(self.table.s[i]), float(y[i])) for i in k]

    def first_turns(self, n=1) -> float:
        """Share of the losses within n turns."""
        lost = (self.row >= 0) & (self.turn <= n)
        return float(self.weight[lost].sum() / self.rate)


def loss_map(track, beam, particles, places=30, kicks=20, lowest=0.002, highest=None) -> LossMap:
    """Where the particles of Touschek collisions are lost. track: a ``shinku.kagero.touschek.Tracking``.

    From each place, chosen as in ``tracked``, start particles with changes of momentum in
    equal steps of the logarithm from lowest to highest, both signs. Each stands for the
    collisions up to the next one, the last for all above. Collisions below ``lowest`` are not
    counted: ValueError if some of that size are lost. The particles start on the closed orbit."""
    if highest is None:
        highest = 1.1 * track.optics.ring.get("bucket_height", 0.03)
    if not 0 < lowest < highest or kicks < 2:
        raise ValueError("need 0 < lowest < highest and at least 2 kicks")
    o = track.optics
    at, total = ts.choose(beam, o, particles, places)
    one, count = np.unique(at, return_counts=True)
    near = np.array([np.argmin(np.abs(o.s - z)) for z in o.table.s[one]])
    # edges of the steps; the particle is in the middle of its step
    edge = np.geomspace(lowest, highest, kicks)
    d = np.r_[np.sqrt(edge[1:] * edge[:-1]), highest]
    above = np.stack([ts.loss_rate(beam, e, particles, near) for e in edge], axis=1)
    y = -np.diff(above, axis=1, append=0.0) / ts.loss_rate(beam, 0.01, particles, near)[:, None]
    y = 0.5 * total * y * count[:, None] / places
    delta = np.r_[-d[::-1], d]
    kick = np.zeros((len(one), len(delta), 6))
    kick[:, :, 5] = delta
    row, turn = track.first_loss(one, kick)
    if np.any(row[:, [kicks - 1, kicks]] >= 0):
        raise ValueError(
            f"particles with a change of momentum of {d[0]:.2g} are lost: use a smaller lowest")
    return LossMap(o.table.s[one], delta, np.c_[y[:, ::-1], y], row, turn, o.table)
