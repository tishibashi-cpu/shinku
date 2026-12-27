"""A cooled chamber on the other side of a flange joint, such as a bellows chamber.

Near a flange the temperature of a beam pipe depends on what is bolted to it: heat
crosses the gasket and goes to the cooling water of the next chamber. A model that
ends at the flange face with no heat flow gives a temperature that is too high.

    bellows = CooledChamber(flange=30e-3, flange_size=(150e-3, 60e-3), neck=6e-3,
                            body=(50e-3, 75e-3), body_size=(130e-3, 70e-3),
                            channel=(55e-3, 70e-3), ring=Ring(60e-3, 50e-3, 60e-3),
                            k_flange=330, k_body=390, k_gasket=390)
    bellows.attach(model, "pipe", at=0.0, direction=-1, aperture=(100e-3, 7e-3),
                   x_min=0.0, contact=3e4, h=4000)            # own water circuit
    r = model.solve()
    q = bellows.heat(r)                                       # [W] to its water

If its water comes from the pipe itself, in series, ``water_in_series`` finds the
temperature of that water. Lengths are in m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .cooling import Section, heat_capacity_rate
from .heat import HeatModel, HeatResult


@dataclass(frozen=True)
class Ring:
    """A channel around the aperture: two half circles of the radii inner and outer
    around x = -center and x = center, joined by straight parts."""
    center: float
    inner: float
    outer: float

    def __post_init__(self):
        if self.center < 0 or not 0 < self.inner < self.outer:
            raise ValueError("a ring needs center >= 0 and 0 < inner < outer")

    @property
    def length(self) -> float:
        """Once around, in the middle of the channel."""
        return 4 * self.center + math.pi * (self.inner + self.outer)


@dataclass(frozen=True)
class CooledChamber:
    """The first part of a chamber behind a joint, up to and including its cooling channel.

    All positions along the beam count from the face of its flange. flange: thickness;
    flange_size and body_size: outer half width and half height; neck: wall thickness of
    the pipe between flange and body; body, channel: (start, end) along the beam; ring:
    the channel in the cross section. gasket: thickness and width of the ring around
    the aperture in which the flanges touch. k_flange, k_body, k_gasket: conductivities [W/m/K]."""
    flange: float
    flange_size: tuple
    neck: float
    body: tuple
    body_size: tuple
    channel: tuple
    ring: Ring
    k_flange: float
    k_body: float
    k_gasket: float
    gasket: tuple = (1e-3, 10e-3)
    name: str = "bellows"

    def __post_init__(self):
        z = (0, self.flange, self.body[0], self.channel[0], self.channel[1], self.body[1])
        if not (z[0] < z[1] <= z[2] < z[3] < z[4] < z[5]):
            raise ValueError("flange, body and channel are not in order along the beam")
        x, y = self.body_size
        if self.ring.outer >= y or self.ring.center + self.ring.outer >= x:
            raise ValueError("the channel is not inside the body")

    @property
    def section(self) -> Section:
        """Cross section of the channel, for ``section_film`` and ``Piece``."""
        return Section.rectangle(self.ring.outer - self.ring.inner,
                                 self.channel[1] - self.channel[0])

    def attach(self, model: HeatModel, part: str, at: float, direction: int, aperture,
               contact: float, h: float, temperature: float = 0.0, x_min: float = 0.0,
               steps: int = 8) -> HeatModel:
        """Add the chamber to a box model with x sideways, y up and z along the beam.

        part: the name of the pipe flange, whose face is at z = at; the chamber is on the
        side of larger (direction = 1) or smaller (-1) z. aperture: half width and half
        height of the opening, a slot with its end at x = +half width; the wider part
        for the beam is not cut out. x_min: where the model is cut. contact: heat transfer
        coefficient [W/m^2/K] on each of the two sides of the gasket. h, temperature: of
        the water. steps: number of steps that follow the round part of the channel. The
        wetted area of the steps is larger than that of the arc; h is lowered for it.

        Outside the gasket no heat crosses between the flanges, and nothing is lost to the
        air or through the bolts. With mirror = 1 only the half y > 0 is added."""
        if model.kind != "box" or model.mirror not in (None, 1):
            raise ValueError("a box model without mirror plane or with mirror = 1 is needed")
        if direction not in (1, -1):
            raise ValueError("direction must be 1 or -1")
        xa, ya = (float(v) for v in aperture)
        r = self.ring
        t, w = self.gasket
        for what, x, y in (("gasket", xa + w, ya + w), ("neck", xa + self.neck, ya + self.neck)):
            if x > self.flange_size[0] or y > self.flange_size[1]:
                raise ValueError(f"the {what} is wider than the flange")
        # corners of the slot must be inside the ring
        if ya >= r.inner or math.hypot(max(xa - r.center, 0.0), ya) >= r.inner:
            raise ValueError("the channel cuts the aperture")
        if not x_min < min(xa, r.center):
            raise ValueError("x_min must be on the inner side of the lit end")
        for sign in (1,) if model.mirror == 1 else (1, -1):
            self._half(model, at, direction, sign, xa, ya, h, temperature, x_min, steps)
        return (model.contact(self._gasket, part, contact)
                .contact(self._gasket, self.name, contact))

    @property
    def _gasket(self):
        return f"{self.name} gasket"

    def _half(self, model, at, direction, sign, xa, ya, h, temperature, x0, steps):
        def z(a, b):
            q = at + direction * (self.gasket[0] + a), at + direction * (self.gasket[0] + b)
            return min(q), max(q)

        def y(a, b):
            return (a, b) if sign > 0 else (-b, -a)

        def frame(name, k, x1, y1, zz):              # material around the slot
            model.add(name, k, (x0, x1), y(ya, y1), zz)
            model.add(name, k, (xa, x1), y(0.0, y1), zz)

        t, w = self.gasket
        frame(self._gasket, self.k_gasket, xa + w, ya + w, z(-t, 0))
        frame(self.name, self.k_flange, *self.flange_size, z(0, self.flange))
        if self.body[0] > self.flange:
            frame(self.name, self.k_body, xa + self.neck, ya + self.neck,
                  z(self.flange, self.body[0]))
        frame(self.name, self.k_body, *self.body_size, z(*self.body))
        r, zz = self.ring, z(*self.channel)
        rows = np.r_[np.linspace(0, r.inner, steps + 1), np.linspace(r.inner, r.outer, 4)[1:]]
        # exact and stepped wetted area of this quarter, for the correction of h
        ends = 2 * (math.pi / 4 * (r.outer**2 - r.inner**2) + (r.center - x0) * (r.outer - r.inner))
        depth, straight = self.channel[1] - self.channel[0], 2 * (r.center - x0)
        exact = (0.5 * math.pi * (r.inner + r.outer) + straight) * depth + ends
        n = 0.0
        boxes = []
        for a, b in zip(rows, rows[1:]):
            m = 0.5 * (a + b)
            xi = r.center + math.sqrt(r.inner**2 - m * m) if b <= r.inner * (1 + 1e-9) else x0
            boxes.append((xi, r.center + math.sqrt(r.outer**2 - m * m), a, b))
            n += 2 * (boxes[-1][1] - xi) * (b - a)
        first = boxes[0]
        walls = (r.inner + r.outer) + (first[1] - x0) + (first[0] - x0)      # y and x extents
        for i, (xi, xo, a, b) in enumerate(boxes):
            model.channel(h * exact / (walls * depth + n), (xi, xo), y(a, b), zz,
                          name=f"{self.name} water {i}{'' if sign > 0 else ' -'}",
                          temperature=temperature)

    def heat(self, result: HeatResult) -> float:
        """Heat [W] that goes to the water of this chamber."""
        return sum(q for n, q in result.heat_out.items() if n.startswith(f"{self.name} water "))


def water_in_series(solve: Callable[[float], HeatResult], chamber: CooledChamber,
                    inlet: float, flow_lpm: float) -> tuple[float, HeatResult]:
    """Mean temperature of the water in a chamber that is fed with water of the
    temperature inlet, for example the ``outlet`` of a ``WaterLine`` of the pipe before it,
    and the solution with it. solve(t): the result of the model with the chamber's
    water at t. The water is taken as uniform, at the mean of its inlet and outlet."""
    c = 2 * heat_capacity_rate(flow_lpm)
    q0, q1 = (chamber.heat(solve(t)) for t in (inlet, inlet + 1.0))
    t = inlet + q0 / (c + q0 - q1)                   # the heat is linear in t
    return t, solve(t)
