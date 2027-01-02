# 3. Reflections

The mask of [part 2](light.md) keeps the direct light away from the flange and the pump. A part of the
light is not absorbed where it lands, though, but goes on. This part follows it. The numbers and figures
come from `part3_reflections.py` in
[`examples/tutorial`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/tutorial).

## How much copper reflects

```python
from shinku.kosen.optics import Layer, Reflectivity

copper = Reflectivity.from_layers(Layer("Cu", 8.96))        # density in g/cm^3
copper(energy, angle)                                       # eV and rad, from the surface
```

The scattering factors of the elements (Henke et al., CXRO, LBNL) come with the package `periodictable`, which is installed with Shinku.

![Reflectivity of smooth copper against the photon energy at four angles](img/reflectivity.png)

| Photon energy | at 5 mrad | at 20 mrad | at 69 mrad |
|---|---|---|---|
| 30 eV | 0.98 | 0.94 | 0.79 |
| 100 eV | 0.97 | 0.89 | 0.68 |
| 300 eV | 0.97 | 0.90 | 0.67 |
| 1 keV | 0.87 | 0.54 | 0.03 |
| 3.1 keV (critical energy) | 0.94 | 0.20 | 0.000 |

At grazing angles a metal is a mirror, up to an energy that falls as the angle grows. The dip near
930 eV is an absorption edge of copper. Our direct light meets the wall at up to 69 mrad, so photons of
a few hundred eV are reflected, and those of a few keV absorbed. Half of the power of synchrotron
radiation is above the critical energy, but most of the photons are below it. **Reflections therefore move
many photons and little power**: they matter for the gas ([part 4](pressure.md)) more than for the
temperature.

## A smooth wall and a rough one

A real wall is rough. Light that meets it is partly scattered around the direction of the mirror.
Shinku has two models:

- `kirchhoff` (the default): the wall is a random surface with an rms height `sigma` and a correlation
  length `corr`, and the light is a wave on it. Good while the slopes, about sigma/corr, are smaller than
  the angle of the light.
- `facet`: the wall consists of small mirrors with random slopes, some of which hide others. It keeps its
  meaning at angles smaller than the slopes.

[Reflection and roughness](../theory/reflection.md) has the formulas. We take a height of 0.4 µm and a
length of 20 µm, thus slopes of about 28 mrad (√2 sigma/corr).

```python
from shinku.kosen.reflect import Surface

surface = Surface(copper, sigma=0.4e-6, corr=20e-6)         # model="facet" for the other
light = ring.light("wall.wall3d", (18, 32), current=0.5, upstream=12, size="none")
d = light.reflected(surface, n_photons=50_000).deposits
```

`d` contains what is absorbed, after any number of reflections; `d.order` is that number. The direct
light is computed once and used for all surfaces.

## Light in the shadow

![Photons absorbed along one cell, all of them and those above 10 eV: direct light, and with reflections from three surfaces](img/reflections_profile.png)

The blue line is the direct light, before any reflection. The upper plot has all photons, the lower one only those
[above 10 eV](#only-the-photons-that-count). The table is for one cell, and for the
0.19 m of shadow behind the mask:

| Wall | Absorbed after a reflection: power | photons | In the shadow: power | photons |
|---|---|---|---|---|
| smooth | 10.0 % | 51 % | 2.9 ± 0.1 W | (2.2 ± 0.1) × 10¹⁷ /s |
| rough, `kirchhoff` | 10.1 % | 52 % | 20.7 ± 0.9 W | (7.0 ± 0.2) × 10¹⁷ /s |
| rough, `facet` | 7.6 % | 47 % | 9.8 ± 0.5 W | (4.8 ± 0.2) × 10¹⁷ /s |

- Half of the photons are absorbed somewhere else than where they first land, but only a tenth of the
  power.
- The shadow is not dark. With a rough wall it absorbs about a third of the photons that the same length
  of wall absorbs from the direct light in the bend (1.9 × 10¹⁸ /s).
- Even the blue line of the upper plot is not zero there: 1.5 × 10¹⁶ photons/s, but only 16 µW. These are photons of far
  below 1 eV (0.007 eV on average). The lower the energy, the wider the light spreads, and these leave the
  plane of the orbit by 7 to 54 mrad instead of 1/γ = 0.17 mrad. They land 10 to 25 mm above and below the
  middle: on the top and the bottom, which the mask does not cover, and on the round side, where its shadow
  is shorter. They carry too little energy to heat the wall or to release gas. In the
  lower plot, without them, the blue line is zero in the shadow.
- Roughness matters most there. A smooth pipe reflects the light at its small angle further along
  the pipe, over the short shadow; a rough one scatters some of it into the shadow.
- The two models differ by about a factor of two in the power in the shadow. The roughness of a
  chamber is seldom known well. Take the difference between the models as a part of the uncertainty.

For the rough wall (`kirchhoff`), of the photons absorbed in the shadow, 52 % were reflected once, 18 %
twice, 9 % three times, and 3 % ten times or more.

## Only the photons that count

Photons of a few eV or less release next to no gas, and 10 eV is a limit in common use. Two options leave out what is below:

```python
direct = light.on_wall(e_min=10)                                        # the direct light: count above 10 eV
above = light.reflected(surface, n_photons=50_000, e_min=10)            # do not even follow the others
above.on_wall(e_min=10)
```

The lower plot is made this way. In the shadow:

| Wall | all photons | above 10 eV | share |
|---|---|---|---|
| direct light only | 1.5 × 10¹⁶ /s | 0 | 0 |
| smooth | (2.2 ± 0.1) × 10¹⁷ /s | (1.40 ± 0.04) × 10¹⁷ /s | 65 % |
| rough, `kirchhoff` | (7.0 ± 0.2) × 10¹⁷ /s | (5.4 ± 0.2) × 10¹⁷ /s | 78 % |
| rough, `facet` | (4.8 ± 0.2) × 10¹⁷ /s | (4.0 ± 0.1) × 10¹⁷ /s | 83 % |

So the direct light in the shadow was all soft, but most of the photons that come by reflection are not: they remain, and count
for the gas. With the limit in `reflected`, all macro-photons go to the photons that count
([details](../reflection.md#an-energy-limit)). The heat on the wall needs all photons, so leave the limit out for the power.

## How many macro-photons

The direct light is computed on a regular grid. The reflections are followed at random, with *macro-photons*
that each stand for many photons, so the results scatter. `d.total()` returns the value and its
statistical error. For the photons in the shadow, with two different seeds:

| Macro-photons | Seed 1 | Seed 2 |
|---|---|---|
| 500 | 7.8 × 10¹⁷ ± 29 % | 3.0 × 10¹⁷ ± 35 % |
| 5 000 | 7.7 × 10¹⁷ ± 9 % | 7.1 × 10¹⁷ ± 10 % |
| 50 000 | 7.0 × 10¹⁷ ± 3 % | 6.7 × 10¹⁷ ± 3 % |

The error falls as one over the square root of the number: ten times more photons, three times less
error. How many are needed depends on the place you ask about. The power on the whole cell is known to
better than 0.1 % when that on a small shaded spot is still a guess.

The statistical error says nothing about the reflectivity, the roughness or the shape of the wall.
Those are usually the larger errors.

## Try it

- Add 3 nm of oxide: `Reflectivity.from_layers([Layer("Cu2O", 6.0, 3e-9), Layer("Cu", 8.96)])`.
  Which photons notice it?
- Make the outer wall of the mask rougher than the rest, with a dictionary of surfaces.

Next: [gas and pressure](pressure.md).
