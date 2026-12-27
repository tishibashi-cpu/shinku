# 6. Temperature of a chamber

How hot the wall gets where the light lands. The numbers and figures come from `part6_temperature.py` in
[`examples/tutorial`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/tutorial).

## The heat

From [part 2](light.md): 1562 W/m land in the bend on a line with an rms height of 0.21 mm. This part needs
the light with the size of the beam and with many photon energies and heights (`n_power=200`); a
coarse grid of rays would show up as hot lines. Reflections are left out: they take a
tenth of the power away from the line and bring about as much from elsewhere, spread widely.

```python
light = ring.light("wall.wall3d", (21, 21.4), current=0.5, upstream=1.8, size={"emit_y": 1.2e-9},
                   n_power=200, n_number=8, h_res=0.01)
load = light.deposits                   # where the light is absorbed, and its power
```

## The wall and its water

We take a slice of the outer wall: 5 mm of copper, behind it a water channel 8 mm × 12 mm, and 5 litres
of water per minute.

```python
from shinku.kosen.heat import CONDUCTIVITY, HeatModel
from shinku.kosen.water import water_film

film = water_film(5.0, 8e-3, 12e-3)                         # L/min, width, height
m = HeatModel("box", cell=1e-3)
m.add("wall", CONDUCTIVITY["copper"], (0, 0.016), (-0.012, 0.012), (0, 0.005))
m.channel(film.h, (0.005, 0.013), (-0.006, 0.006), (0, 0.005))
m.refine(0, 0.0, 5e-5)                                      # small cells at the lit surface
m.refine(1, 0.0, 5e-5)                                      # and at the line of light
m.heat(points, power)
print(m.solve())
```

The axes are x (outwards, 0 at the lit surface), y (height) and z (along the beam). `water_film`
gives the velocity, 0.87 m/s, the Reynolds number, 10 400 (turbulent), and the **heat transfer
coefficient** h = 5200 W/m²/K: how much heat passes from the metal to the water per area and
kelvin.

![Temperature rise above the water in the section of the wall](img/temperature.png)

The line of light is **14.2 K** warmer than the water.

## By hand

Three steps lie between the light and the inlet of the water:

- **The film at the channel.** P'/(h × length of the edge) is 7.5 K if the whole edge of the channel
  (40 mm) takes heat evenly, and 25 K if only the near side (12 mm) does. The truth is between: copper
  conducts well enough to bring heat to the other sides.
- **The copper around the line of light.** The heat spreads as a half cylinder, from about the height of the
  light, 0.2 mm, to the depth of the channel, 5 mm:
  ΔT = P'/(π k) ln(5 / 0.2) = 4.1 K.
- **The water itself** gets warmer on its way: 5 L/min take 7.8 kW per cell, so after half a cell the
  water is 11.3 K warmer than at the inlet. The calculation above counts from the water at that place,
  so this has to be added.

The thickness of the light enters only through a logarithm. Twice the height lowers the temperature by
P'/(π k) ln 2 = 0.9 K. In copper, the film matters more.

## What makes such a calculation wrong

**The flow.** Usually it is the least known number and the most important one:

| | Highest rise above the water |
|---|---|
| 5 L/min (as above) | 14.2 K |
| 2.5 L/min | 26.1 K |
| 10 L/min | 10.8 K |

The warming of the water also doubles when the flow is halved. At 2.5 L/min the flow is no longer fully turbulent
(Re = 5200), and the rise is less certain.

**The material**, at 5 L/min:

| | Highest rise above the water |
|---|---|
| copper | 14.2 K |
| aluminium 6063 | 20.2 K |
| stainless steel | 151 K |

In steel the heat stays at the line of light. This is why pipes for synchrotron radiation are made of copper
or aluminium, and why the steel flanges have to be in the shadow. In such a case the material's
conductivity also changes with the temperature, which this model does not include.

**The cells.** They must resolve the height of the light:

| Cells at the line of light | Highest rise |
|---|---|
| 0.4 mm | 13.0 K |
| 0.2 mm | 13.7 K |
| 0.1 mm | 14.0 K |
| 0.05 mm | 14.2 K |

`m.solve()` compares with cells twice as large by itself, and prints the change.

**Contacts.** Parts that are pressed together conduct badly in vacuum. `m.contact(one, other, h)` puts a
resistance between them. Its value depends on pressure and surface, and is worth a measurement.

**The place of the thermometer.** A thermometer on the outside of the pipe does not see 14.2 K.
Behind the channel, for example, the rise is 6.1 K. `result.at(points)` gives the temperature at its
place: compare that with the reading, not the highest one.

## A gasket that stands out

In part 2 a gasket 0.5 mm out of line caught 12 W without a mask. That is little beside 1.6 kW/m, but it lands
on one thin edge, far from the water. Such a calculation is in
[heat and temperature](../heat.md), with the contacts between gasket and flanges; for a pipe with a
cooling channel, see also
[`examples/heat/beam_pipe.py`](https://github.com/tishibashi-cpu/shinku/blob/main/examples/heat/beam_pipe.py).

## Try it

- Move the channel to 10 mm behind the surface. Does the peak rise by as much as you expect?
- How much does a second channel help, and where would you put it?

This was the last part. [One input file](../run.md) and [Python](../python.md) are good places to go on;
the [theory](../theory/index.md) has the background of the formulas used here.
