# 2. Light on the wall

Where the light of the bends lands in the vacuum chamber, and how much of it. First by hand, then with
Kosen, the part of Shinku for synchrotron radiation. The numbers and figures of this page come from
`part2_light.py` in
[`examples/tutorial`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/tutorial); the
ring is that of [part 1](ring.md), with a beam of 0.5 A.

## A chamber

`make_wall.py` writes the chamber:

```python
from shinku.kosen.builder import WallBuilder, cut, racetrack

w = WallBuilder("-y").pipe(0, 216, racetrack(0.045, 0.025))
for k in range(48):
    s = k * 4.5
    w.modify(s + 4.05, s + 4.10, lambda q: cut(q, x_max=0.035), ramp=(0.30, 0.05))
    w.joint(s + 4.20, f"F{k + 1}")
w.build().write("wall.wall3d")
```

It is a pipe 90 mm wide and 50 mm high. Behind each bend there is a **mask**: over 0.3 m the outer wall
comes in by 10 mm, and behind that it goes back within 0.05 m. The mask is there for its shadow, which
protects a flange (`joint`) and, in [part 4](pressure.md), the port of a pump. `"-y"` says that −y is
up. `plain.wall3d` is the same pipe without masks. Walls from measured or
drawn cross sections are described in [geometry](../geometry.md).

## By hand

With γ = 3 GeV / 0.511 MeV = 5871 and ρ = 19.1 m
(the formulas are derived in [synchrotron radiation](../theory/radiation.md)):

| | Formula | Here |
|---|---|---|
| opening angle of the light | about 1/γ | 170 µrad |
| critical energy | $E_c = \tfrac32\hbar c\,\gamma^3/\rho$ | 3.14 keV |
| power of the ring | $P = U_0 I / e$ | 187.6 kW |
| power along the wall | $P/(2\pi\rho)$ | 1563 W/m |
| photons along the wall | $\tfrac{5}{2\sqrt3}\,\alpha\,\gamma/\rho \cdot I/e$ | 1.01 × 10¹⁹ /s/m |
| distance from the source to the wall | $\sqrt{2\rho a}$, a = 45 mm | 1.31 m |
| angle at which the light meets the wall | $\sqrt{2a/\rho}$ | 69 mrad |

The light leaves along a tangent of the orbit and the pipe bends away under it, so it meets
the outer wall 1.3 m further on. At that distance the opening angle has become a height of only
0.18 mm (rms). That is the difficulty with synchrotron radiation in a chamber: not 1.6 kW per metre, but
1.6 kW per metre on a line a few tenths of a millimetre high.

The mask is hit by light that would have landed behind it. Its shadow is about as long as its depth
divided by the angle of the light. That angle is only about 47 mrad there: the light comes from the
end of the bend, and the pipe behind it is straight. So 10 mm / 0.047 ≈ 0.21 m.

## With Kosen

```python
import shinku

ring = shinku.Lattice("ring.sad", "RING")
light = ring.light("wall.wall3d", (18, 27), current=0.5, upstream=18, size="none")
print(light.report())
```

```
light on the wall from s = 18 to 27 m at 0.5 A
  power                     7813 W
  photons                   5.05e+19 1/s
  largest power per length  2223 W/m at s = 21.77 m
  from B 100 %
```

This is the third cell of the ring, from 18 to 27 m. A cell gets light from the bends in the cells
before it, so `upstream` includes the 18 m before. `size="none"` lets all the light start on the
closed orbit; the size of the beam comes below.

`light.deposits` holds every ray that landed, with its place s, x, y, its power and its photons.
`light.deposits.between(21, 21.6).total()` is the power on a part of the wall.

| | By hand | Kosen |
|---|---|---|
| energy loss per turn | 375.2 keV | 375.2 keV |
| power on one cell (1/24 of the ring) | 7816 W | 7813 W |
| power along the wall in the bend | 1563 W/m | 1563 W/m |
| photons along the wall in the bend | 1.01 × 10¹⁹ /s/m | 1.01 × 10¹⁹ /s/m |
| rms height of the light in the bend | 0.177 mm | 0.177 mm |

## Along the chamber

![Rays from the orbit to the wall in the first half of the cell, seen from above](img/light_plan.png)

The picture follows the bent pipe, so that the pipe is straight and the rays curve. The bend, the element `B` of the lattice, is grey.
The rays that start in the bend reach the wall from 1.3 m behind its entrance. Those that start near its
end pass into the straight part, where they meet the wall at smaller and smaller angles, some as
far as in the next bend. The mask takes the rays that would land right behind it.

![Power per length along the wall of one cell, with and without the masks](img/light_profile.png)

- In the bend: the flat part at 1563 W/m, as calculated by hand.
- On the slope of the mask: more, up to 2.2 kW/m, because the slope stands more across the light.
- Behind the mask: nothing. From s = 22.11 to 22.30 m the wall gets 0.00001 W of direct light, and 190 W
  without the mask.
- The ripple of 3 % between 25.5 and 26 m is not real. The rays are 2 mm apart and are counted in
  steps of 50 mm; `h_res` makes them denser.
- All the direct light here comes from the bends. `light.deposits.by_element()` lists the sources, and shows
  milliwatts from the quadrupoles. That changes where a beam is off axis in strong quadrupoles.

`light.plot("power")` draws such a picture, `light.plot("map")` the light on the unrolled wall, and
`light.deposits.around()` gives the power around the chamber; see [results](../post.md).

## The size of the beam

So far the light started on the orbit. The particles of a beam have positions and angles, and at the
wall these add to the opening angle of the light:

```python
light = ring.light("wall.wall3d", (18, 27), current=0.5, upstream=18, size={"emit_y": 1.2e-9})
```

The horizontal emittance is that of SAD. The vertical one is given, 1 % of it, because this ring without
errors has none. Every ray is now spread over the beam, which takes several times longer.

![Power on the wall against the height, with and without the size of the beam](img/light_height.png)

The rms height grows from 0.177 to 0.213 mm, and the highest power density falls from 4.4 to
3.3 W/mm². For the total power this does not matter; for the
[temperature](temperature.md) at the line of light it does. It matters most where the opening
angle is small (high energy) or the emittance large.

## A gasket that stands out

Two flanges never fit perfectly, and a gasket that stands out into the pipe by a fraction of a
millimetre presents a face to the light. `joints()` puts steps of several heights at each joint of
the wall file:

```python
from shinku.kosen.joints import joint_report

print(joint_report(light.joints()))
```

Without masks:

```
          s [m]     flush   0.1 mm   0.3 mm   0.5 mm      W/m   mrad side  tol[mm]  name       from
   1     26.700     0.979     3.17      7.3     11.7      979   47.1   +x      0.0  F6         B (100%)
   2     22.200     0.959     3.18     7.58     11.7      959   47.0   +x      0.0  F5         B (100%)
```

The columns are the watts on the gasket if it is flush, or stands out by 0.1, 0.3 or 0.5 mm. A step
catches the light of the length step / angle: 0.5 mm / 0.047 = 11 mm, and with its own thickness of 1 mm the gasket takes the light of
12 mm: at 1 kW/m, 12 W. With
the masks both flanges get nothing. [Results](../post.md) says what the other columns mean and
how to do this for a whole ring.

## Try it

- Make the mask 5 mm deep. How long is the shadow, and is the flange still in it?
- Move the wall out to 60 mm. The angle of the light grows; what happens to its height and to the power
  density?

Next: [reflections](reflections.md), which bring light into the shadow after all.
