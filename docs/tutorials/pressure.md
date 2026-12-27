# 4. Gas and pressure

Photons free gas from the wall, the pumps take it away, and in between it is in the way of the beam. This
part goes from the light to the pressure with one input file. The numbers and figures come from
`pressure.toml` and `part4_pressure.py` in
[`examples/tutorial`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/tutorial).

## Photon-stimulated desorption

A photon that is absorbed in a metal frees electrons, and these free molecules from the surface, mainly
H₂ and CO. The **yield** η is the number of molecules per photon. It falls as the wall is cleaned by the
light, about as a power of the **dose** D, the number of photons that each metre has received:

$$\eta(D) = \eta_0\,(D/D_0)^{-\alpha}.$$

Shinku has yields of copper, aluminium and gold, read from published measurements. For copper and H₂,
η₀ = 3.9 × 10⁻³ at D₀ = 10²⁰ photons/m and α = 0.65. Real chambers differ from such curves by a factor of
two and more.

Doses are given in ampere hours, the beam current times the time. Photons of a few eV free nothing, so
only those above 10 eV are counted here.

## The input file

```toml
[lattice]
file = "ring.sad"
line = "RING"

[beam]
current = 0.5
size = "none"

[wall]
file = "wall.wall3d"
range = [20.1, 29.1]            # one cell: from the middle between two pumps to the next one
upstream = 18                   # bends up to 18 m before it also give light

[parts]
port1 = { s = [22.30, 22.40], angle = [50, 130] }      # below; +y points down
port2 = { s = [26.80, 26.90], angle = [50, 130] }

[light]
photons = 200_000
e_min = 10                      # [eV]

[[surface]]
material = "Cu"
roughness = 0.4e-6
correlation = 20e-6

[dose]
ampere_hours = [10, 100, 1000]

[[desorption]]
yields = "copper"

[[gas]]                         # without beam
name = "outgassing"
rate = { H2 = 1e-9, CO = 1e-10 }

[[pump]]
name = "pump 1"
part = "port1"
speed = { H2 = 0.10, CO = 0.06 }        # [m^3/s], at the wall of the chamber
gauge = { name = "G1", ratio = { H2 = 0.6, CO = 0.6 } }

[pressure]
cell = 0.05
```

(The second pump and a few settings for speed are left out.) Run it with

```bash
shinku run pressure.toml --check        # reads the input and draws the wall
shinku run pressure.toml -o out
```

or in Python with `shinku.load("pressure.toml").run()`. The entries are explained in
[one input file](../run.md).

Two choices deserve a word:

- **The range.** Shinku closes the ends of the range, and no gas passes there. That is right where
  the pressure is symmetric, in the middle between two pumps, and that is where this range starts and
  ends.
- **The speed of a pump** is the one that acts at the wall of the chamber, after the losses in the
  port and behind a screen. It can be much smaller than the number in the catalogue. Kiryu computes
  it from the shape of the port ([ports](../kiryu.md)). A getter on the wall is given by its
  sticking probability instead (`sticking`).

## The result

```
pressure after 100 A h
  mean on the beam [Pa]           H2         CO      total
  range                     4.47e-06   4.44e-07   4.91e-06
  gauge G1 at s = 22.35 m reads 1.21e-06 Pa; at the beam there 4.02e-06 Pa, 1.99e-06 Pa as N2
  gas [Pa m^3/s]                  H2         CO
  outgassing                2.13e-09   2.13e-10
  light on the wall         7.36e-07   3.59e-08
  pumped [Pa m^3/s]               H2         CO
  pump 1                    3.76e-07   1.83e-08
  pump 2                    3.63e-07   1.78e-08
```

![Pressure along the beam by gas, after 100 A h](img/pressure_gases.png)

- Nearly all the gas comes from the light. Without a beam the pressure would be some 300 times lower.
- The pumps take what the wall gives. This balance is a check of the calculation.
- **The gauge does not read the pressure at the beam.** It stands in the port, where the pressure is lower
  (`ratio`, here 0.6), and it counts H₂ as N₂, to which it is about twice as sensitive. It reads
  1.2 × 10⁻⁶ Pa while the beam sees 4.0 × 10⁻⁶ Pa at the same s, and more between the pumps. For
  measured pressures, see [gauge factor](../factor.md).

![Pressure along the beam after three doses](img/pressure_dose.png)

Each factor of ten in the dose lowers the H₂ by 10^0.65 = 4.5: from 2.3 × 10⁻⁵ Pa after 10 A h to
1.1 × 10⁻⁶ Pa after 1000 A h.

## By hand

**The gas.** The range absorbs 4.15 × 10¹⁹ photons/s over 9 m. 100 A h at 0.5 A are 200 h, so the dose is
3.3 × 10²⁴ photons/m, and for H₂ η = 3.9 × 10⁻³ × (3.3 × 10⁴)^−0.65 = 4.5 × 10⁻⁶. One molecule is
kT = 4.05 × 10⁻²¹ Pa m³, so

$$Q = \eta\,\dot N\,kT = 7.5\times10^{-7}\ \mathrm{Pa\,m^3/s}.$$

Kiryu gives 7.4 × 10⁻⁷, a little less because the light is not spread evenly.

**The pressure.** Let the gas be spread evenly, q per metre, with pumps of speed S at the distance
L = 4.5 m. A pump takes qL, so the pressure at it is qL/S. Towards the middle it rises as a parabola,
the more the narrower the pipe. The mean is

$$\bar p = qL\left(\frac1S + \frac{L}{12\,c}\right),$$

where c is the conductance of the pipe times its length. For the pipe of 90 × 50 mm,
`shinku.kiryu.conductance.duct` gives c = 0.161 m⁴/s for H₂ and 0.043 m⁴/s for CO.

| | qL/S | + rise between pumps | = mean by hand | Kiryu |
|---|---|---|---|---|
| H₂ | 3.69 × 10⁻⁶ Pa | 0.86 × 10⁻⁶ Pa | 4.55 × 10⁻⁶ Pa | 4.47 × 10⁻⁶ Pa |
| CO | 3.01 × 10⁻⁷ Pa | 1.57 × 10⁻⁷ Pa | 4.58 × 10⁻⁷ Pa | 4.44 × 10⁻⁷ Pa |

The estimate also shows what would help. For H₂ the pumps are the limit; for CO, which is slower,
the pipe counts as well, so more pumps would help more than larger ones.

Kiryu itself does not use this formula. It follows how molecules fly from each piece of the wall to the
others ([gas flow](../theory/flow.md)), and so also handles short pipes, steps, ports, and gas that comes
from one spot.

## How long the cells may be

The report ends with a note:

```
note: cells of 0.05 m are longer than half the height of the chamber (0.025 m at s = 20.2957 m): the
pressure between the pumps comes out too low; compare with shorter cells, or
set [pressure] check = true
```

In a cell, all gas counts as spread over the whole cell. Molecules that enter at one end thus leave
partly from the other, and the pipe seems wider than it is. So we compare:

| Length of the cells | H₂ | CO |
|---|---|---|
| 200 mm | 4.07 × 10⁻⁶ Pa | 3.70 × 10⁻⁷ Pa |
| 100 mm | 4.28 × 10⁻⁶ Pa | 4.08 × 10⁻⁷ Pa |
| 50 mm | 4.46 × 10⁻⁶ Pa | 4.43 × 10⁻⁷ Pa |
| 25 mm | 4.55 × 10⁻⁶ Pa | 4.59 × 10⁻⁷ Pa |

`[pressure] check = true` does such a comparison by itself: it computes the pressure once more with cells
twice as long and prints the change. For the input above this is

```
  mean on the beam [Pa]           H2         CO      total
  range                     4.46e-06   4.43e-07   4.91e-06
  cells twice as long           -4.2 %     -7.8 %     -4.5 %
```

What is still missing with the cells of the input is at most about as much, and here half of it.

With 25 mm the result agrees with the estimate by hand. The error of 50 mm, 2 to 4 %, is small against
the factor of two in the yields, so we go on with it. In a longer or narrower pipe it would be larger.

## Try it

- Turn one pump off: `case.changed(pump=[...])`. How much does the pressure rise, and where?
- After how many ampere hours is the mean pressure below 10⁻⁷ Pa? What sets the lower limit?

Next: [the lifetime of the beam](lifetime.md) in this pressure.
