# 5. Beam lifetime

What the pressure means for the beam. The numbers and figures come from `part5_lifetime.py` in
[`examples/tutorial`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/tutorial).

## How particles are lost

A stored electron runs around this ring 1.4 million times per second, always through the residual gas. Three things can happen
when it meets a molecule:

- **Scattering on a nucleus** (Coulomb scattering) changes its direction. It then oscillates around the
  orbit, and is lost if it reaches the wall somewhere.
- **Bremsstrahlung**: it radiates a photon in the field of a nucleus and loses energy. It is lost if
  the cavity cannot hold it any more.
- **Scattering on the electrons** of the molecule does both, but less.

All of them are proportional to the pressure, and grow about as Z², so CO counts far more than H₂.

Without any gas there is still the **Touschek effect**: two electrons of the same bunch collide, one
gains and the other loses energy, and both are lost. It grows with the density of the bunch.

Losses add up, so the inverse lifetimes do: 1/τ = 1/τ_gas + 1/τ_Touschek.

## The calculation

The pressure of [part 4](pressure.md) is for one cell. All cells of this ring are alike, so
`period` repeats it all around the ring:

```python
import shinku

run = shinku.load("pressure.toml").run()
r = shinku.load({
    "lattice": {"file": "ring.sad", "line": "RING"},
    "aperture": {"wall": "wall.wall3d"},
    "beam": {"current": 0.5},
    "touschek": {"bunches": 240, "emittance_y": 1.2e-9},
    "pressure": [{"name": "ring", "file": run.cases[1].orbit, "period": 9.0}],
}, folder=".").run()
print(r.report())
```

The same as a file for `shinku-kagero` is described in [beam lifetime](../kagero.md).

```
lifetime from the residual gas   7.64 h
Touschek lifetime                78.1 h
all together                     6.96 h

process                          share   lifetime from it alone
  nuclei                           4.5 %  172 h
  electrons                        1.3 %  602 h
  bremsstrahlung                  94.3 %  8.11 h

gas                              share   lifetime from it alone
  H2                              29.8 %  25.6 h
  CO                              70.2 %  10.9 h
```

CO is 9 % of the gas and makes 70 % of the losses. To improve the lifetime, look at CO first. A gauge, which
reads mostly H₂, would not tell.

## What the beam has room for

```
aperture: 2 Jx 0.000103 m, 2 Jy 3.74e-05 m (modes 1 and 2 alone)
momentum acceptance: 0.7 to 0.7 %, mean 0.7 %
```

- **Aperture.** A particle with the amplitude 2J swings out to √(2J β). The narrowest place is therefore
  where the wall is close *and* β is large. Vertically that is every `QD`: 25 mm, β_y = 16.7 m, thus
  2J_y = 0.025² / 16.7 = 3.7 × 10⁻⁵ m. Horizontally it is the masks, 35 mm from the axis.
- **Momentum acceptance.** ±0.70 % is the bucket height of [part 1](ring.md). The dispersion of up to
  1.46 m moves such a particle by 10 mm only, so here the cavity sets the limit and not the wall.

## By hand

For a gas with n molecules per m³ and the cross section σ of a loss, 1/τ = σ n c. For CO alone, after
100 A h: n = p / kT = 4.4 × 10⁻⁷ / 4.05 × 10⁻²¹ = 1.1 × 10¹⁴ /m³.

$$\sigma_\mathrm{brems} = \frac{A}{N_A X_0}\left(\frac43\ln\frac1\delta - \frac56\right), \qquad
\sigma_\mathrm{nuclei} = \frac{2\pi r_e^2}{\gamma^2}\,\sum Z^2\,\frac{\bar\beta_y}{2J_y}$$

with the radiation length X₀ of the gas and the acceptance δ = 0.0070.

| CO alone | By hand | Kagero |
|---|---|---|
| bremsstrahlung | 11.8 h | 11.6 h |
| scattering on nuclei | 232 h | 206 h |

The second formula counts only particles that reach the wall vertically. Kagero counts both planes, so
its lifetime is shorter. [Beam lifetime](../theory/lifetime.md) derives the formulas.

## With the dose

| Dose | Mean pressure | Gas | Touschek | Together |
|---|---|---|---|---|
| 10 A h | 2.27 × 10⁻⁵ Pa | 1.3 h | 78 h | 1.3 h |
| 100 A h | 4.91 × 10⁻⁶ Pa | 7.6 h | 78 h | 7.0 h |
| 1000 A h | 1.08 × 10⁻⁶ Pa | 42 h | 78 h | 27 h |

In a new ring the gas decides. As the wall gets clean, the Touschek effect takes over, and better
pumps no longer help. In rings with dense bunches this happens much earlier.

## Where the particles are lost

![Beta functions, partial pressures, and the losses summed along the ring](img/lifetime_ring.png)

The lower panel sums the losses along the ring, by the place of the *collision*. It is a straight line,
since all cells are alike. In a real ring its steps show which region is worth new pumps.

The particles do not hit the wall where they collided, but at the narrowest places, over many turns. A
collimator makes such a place on purpose. A vertical one at s = 24 m, after 100 A h:

| Half gap | 2J_y | Gas | Together |
|---|---|---|---|
| none | 3.7 × 10⁻⁵ m | 7.6 h | 7.0 h |
| 10 mm | 8.4 × 10⁻⁶ m | 6.5 h | 6.0 h |
| 5 mm | 2.1 × 10⁻⁶ m | 4.1 h | 3.9 h |
| 3 mm | 7.6 × 10⁻⁷ m | 2.2 h | 2.1 h |

The loss on the nuclei grows as one over the square of the gap. Nearly nothing with the wide pipe, it is the
largest loss at 3 mm.

## Comparing with a measured lifetime

If the decay of the beam current gives a lifetime of 5 h, enter it:
`case["beam"]["measured_lifetime"] = 5 * 3600`.

```
measured lifetime                5 h: the losses are 1.39 times the calculated ones
  pressure raised alone to explain it: all x 1.43, ring x 1.43
```

The pressure would have to be 1.43 times higher (more than 1.39, because the Touschek part does not
change). For yields known to a factor of two this is good agreement. Before blaming the pressure,
check what else shortens a lifetime: the aperture and the acceptance of the real machine are smaller
than those of the ideal lattice, and the vertical size of the beam decides the Touschek part.
[Comparing with a measurement](../kagero.md) goes through this.

## Try it

- Raise `VOLT` in `ring.sad` to 6 MV. Which lifetime changes most, and why?
- What does the lifetime become if all CO is replaced by H₂ at the same pressure?

Next: [the temperature of the chamber](temperature.md).
