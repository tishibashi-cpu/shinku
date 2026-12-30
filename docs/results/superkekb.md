---
myst:
  html_meta:
    description: "Explore applications of Shinku vacuum system simulations to the SuperKEKB electron-positron particle accelerator."
---

# SuperKEKB

An example at full size: the two 3 km rings of SuperKEKB, 4 GeV positrons (LER) and 7 GeV electrons (HER).
The lattices, the walls and the scripts are in
[`examples/superkekb`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/superkekb); the
numbers and figures up to the light around the interaction point come from them.

These are calculations for one lattice of each ring and a model of the chambers. The later sections,
on pressure, lifetime and temperature, use or compare with measurements. The real machine runs with other optics, orbits and currents.

## The lattices and the walls

```python
import shinku

ler = shinku.Lattice("sler_1802_60_1.sad", "ASC", bend_ramps=True)
her = shinku.Lattice("sher_5781_60_1.sad", "ASCE", bend_ramps=True)
print(ler.report())
```

| | LER | HER |
|---|---|---|
| energy | 4.00 GeV | 7.01 GeV |
| circumference | 3016.31 m | 3016.31 m |
| tunes | 44.532, 46.593 | 45.532, 43.581 |
| horizontal emittance | 3.92 nm | 4.46 nm |
| energy loss per turn | 1.52 MeV | 2.43 MeV |

- The lattice files hold what SAD wrote for the rings, without the comments and the commands at the end.
- `bend_ramps`: the files give the length of the fringe field of the bends, but leave it off in some of
  them. This option uses it for the light.
- The HER is written against its beam. `direction="-s"` lets the electrons run the right way.

The wall files have thousands of cross sections: the antechambers of the LER, masks, collimators,
cavities, and the chambers around the interaction point. `shinku-wallview sler_1802_60_1.wall3d` shows them.

## The whole ring

`ring.py` follows two million macro-photons in each ring, without reflections, at 1 A.

![Power along both rings](img/superkekb_ring.png)

| | LER | HER |
|---|---|---|
| power on the wall | 1.519 ± 0.001 MW | 2.434 ± 0.001 MW |
| energy loss per turn × current | 1.519 MW | 2.434 MW |
| photons per second | 7.0 × 10²¹ | 6.5 × 10²¹ |
| triangles | 15 million | 5 million |
| time, 4 threads | 2 minutes | 1.5 minutes |

The memory stays below 5 GB.

- **All the light that SAD's energy loss asks for lands on the wall.** This tests the
  wall too: a gap in it would let light out. `light.report()` gives the comparison for every whole ring.
- In the LER the wigglers give most of the power (around 800 and 2350 m), in the HER the bends of the arcs.
- `method="montecarlo"` sends the macro-photons where the power is. The usual rays treat every magnet
  alike and would need far more time and memory for a whole ring. For a small region, or for a density of
  power on a narrow strip, they are the better choice.

## One arc cell

`arc.toml` is an input file for `shinku run`: one cell of the LER at 3.6 A, 76 m long. The conditions are those
of Y. Suetsugu, "NEG Pumps for SuperKEKB New Beam Pipes", J. Vac. Soc. Jpn. 59 (2016) 100
([doi:10.3131/jvsj2.59.100](https://doi.org/10.3131/jvsj2.59.100)), Fig. 1:

- 10⁻⁶ molecules per photon, for photons of any energy, taken here as CO
- a pumping speed of 0.12 m³/s for each metre, spread evenly along one side of the chamber
- direct light only

![Photons and pressure in one arc cell](img/superkekb_arc.png)

| | Shinku | paper |
|---|---|---|
| photons, mean | 5.5 × 10¹⁸ /(s m) | about 5 × 10¹⁸ /(s m) |
| pressure, mean | 1.9 × 10⁻⁷ Pa | about 2.3 × 10⁻⁷ Pa (read from the figure) |

- Most of the light lands in the few metres behind each bend, and there the pressure is ten times higher than
  between them. A narrow beam pipe carries little gas away, so the pressure follows the light.
- The spikes of the light in the straight parts are small steps of the wall at the ends of the ducts.
- Shinku gives a mean pressure about 20 % below the paper. The paper does not say everything a 3D
  calculation needs, for example how the pumps are divided between the ducts, so the difference cannot be
  assigned to one cause.

Real pressures need the yields for the dose so far, the pumps as built, and reflected light: see the
[tutorial](../tutorials/pressure.md).

## Around the interaction point

`ir.py` computes the light within 6 m of the interaction point, at 1 A, with the size of the beam (vertical
emittance 1 % of the horizontal one). The walls are taken as copper with a roughness of 0.67 µm and a
correlation length of 9.5 µm. Magnets up to 60 m upstream give light.

![Power around the interaction point](img/superkekb_ir.png)

For each ring, the figure shows the inside of the beam pipe in the plane of the beam (arrow: direction
of the beam) and the power on it. The drawing is not to scale: it is 12 m
long and 0.15 m high. The bands around the lines are statistical errors. Grey: the beam pipes of the two rings
cross and form one chamber, from −0.2 to 0.2 m.

Where the light lands in 3D. Each point stands for the same power: blue where direct light is absorbed, red for
light after a reflection. The dark lines are the wall at the top, the bottom and both sides. Height and x are drawn much
larger than s.

![Light on the beam pipe of the LER in 3D](img/superkekb_ir_ler.png)

![Light on the beam pipe of the HER in 3D](img/superkekb_ir_her.png)

The direct light lands on a narrow strip on one side, on the ridges of the taper just upstream of the crossing. The
ridges and the narrow neck behind them shade the crossing itself. The reflected light spreads around the beam pipe.

Power on the beam pipe around the interaction point, from −0.65 to 0.65 m, which is longer than the grey part:

| | LER | HER |
|---|---|---|
| direct light only | 30.3 ± 0.4 W | 43.7 ± 0.4 W |
| with reflections | 33.3 ± 0.5 W | 45.6 ± 0.4 W |

- The light comes from the last bends in front of the interaction point, and nearly all of it lands
  upstream. Masks there, the sharp peaks, shade the beam pipe at the interaction point.
- Behind the interaction point only scattered light arrives, a thousand times less and below.
- The errors are statistical. The roughness of the walls is an assumption; another one changes the scattered part
  ([reflection](../reflection.md)).
- synrad3d gives the same power on this beam pipe within 1 to 2 % for the same walls.

## Pressure around the interaction point

The gas that the light of the section before releases from the walls, for 1.6 A in the LER and 1.2 A in the HER, both
beams at the same time. The light has the same walls and roughness as above and includes reflections. Kiryu gives the
pressure on both beams ([pressure](../kiryu.md)). It is the part that grows with the currents; the pressure without beam is
not included.

![Pressure on both beams around the interaction point](img/superkekb_ir_pressure.png)

Triangles: places of the vacuum gauges (cold cathode gauges, CCG) used in the fit. Filled: the reading was fitted; open: the reading
gives only an upper limit.

How much gas a photon releases is not known in advance. One million combinations of the unknowns (yields of the beam
pipes of each ring and of the chamber at the crossing, their decrease with the dose, gas composition, speed of the pumps) were weighted by how
well they give the readings of the gauges in the first half of 2026. The band holds 95 % of the weight. It is
a range from assumptions, not an error of a measurement.

| Pressure on the beam | median | 95 % range |
|---|---|---|
| interaction point | 3.0 × 10⁻⁶ Pa | 1.0 to 8.7 × 10⁻⁶ Pa |
| LER, 3 m upstream (s = −3 m) | 5.8 × 10⁻⁶ Pa | 1.7 to 16 × 10⁻⁶ Pa |
| LER, 3 m downstream (s = 3 m) | 1.0 × 10⁻⁷ Pa | 0.4 to 2.4 × 10⁻⁷ Pa |
| HER, 3 m upstream (s = 3 m) | 4.5 × 10⁻⁷ Pa | 1.8 to 12 × 10⁻⁷ Pa |
| HER, 3 m downstream (s = −3 m) | 2.2 × 10⁻⁷ Pa | 0.8 to 6.1 × 10⁻⁷ Pa |

- In the LER the pressure is highest just upstream of the interaction point. The light lands there on the taper, and the
  beam pipe is narrow and has no pump nearby. In the median, 73 % of the pressure at the interaction point comes from gas of the LER
  beam pipe, 15 % from the chamber at the crossing.
- No gauge sits at the interaction point. The nearest one is 4.6 m away, and it gives only an upper limit.
- **The roughness of the walls matters, and the band does not contain it.** The dashed line is the same fit for smoother walls,
  with a correlation length of 167.5 µm instead of 9.5 µm. Light then reflects further along the beam pipe: the pressure at the interaction
  point is 1.4 times lower, that at s = −3 m in the LER 2.9 times lower, and at some places beyond 7 m the two differ
  by up to ten times. The roughness of these walls has not been measured.

The gauges in the fit, as readings of a gauge calibrated for nitrogen:

| Gauge | ring, s | measured | calculated, median and 95 % range |
|---|---|---|---|
| D02_L25 | LER, −12.0 m | 2.0 × 10⁻⁷ Pa/A | 1.6 (0.8 to 3.0) × 10⁻⁷ Pa/A |
| D02_H23 | HER, −11.0 m | 4.0 × 10⁻⁸ Pa/A | 3.5 (2.0 to 6.5) × 10⁻⁸ Pa/A |
| D02_H24 | HER, −6.5 m | below 3.6 × 10⁻⁸ Pa with both beams | 0.8 (0.3 to 2.2) × 10⁻⁸ Pa |
| D01_H2 | HER, 4.6 m | below 1.8 × 10⁻⁸ Pa with both beams | 1.3 (0.6 to 2.6) × 10⁻⁸ Pa |

The yields were fitted to these gauges, so the agreement is no independent test.

## Gauges along the rings, measured and calculated

The pressure at the gauges of both rings in the first half of 2026, per ampere of beam current. The calculation: direct light in the whole
ring, then the pressure in one dimension along the beam pipe with its pumps, and the reading of a gauge behind its
port. One number per ring, the yield, is fitted to the gauges. So the comparison tests how the pressure
is distributed, not how high it is. The spread of the readings in time is not shown. The region within 30 m of the interaction point is left out.

![Measured and calculated pressure at the gauges of both rings](img/superkekb_gauges.png)

| | LER | HER |
|---|---|---|
| gauges compared | 277 | 99 |
| calculated within a factor of 2 of the measured value | 82 % | 75 % |
| the same if one value is taken for the whole ring | 66 % | 81 % |
| correlation of the logarithms | 0.64 | 0.17 |
| measured more than 5 times the calculated value | 9 | 3 |

- **LER.** The calculation follows the higher pressure in the two sections with wigglers (around 750 and 2300 m) and the level
  of the arcs. Single gauges are far off, most of them on the high side. The reasons have not been looked into one by one.
- **HER.** The level is similar everywhere, and the calculation does not predict which gauges read high. It does no better than one value for the whole ring.
  Most gauges of the HER read their lower limit and could not be compared.

Median over the gauges of each section, LER, in 10⁻⁸ Pa/A:

| Section | s from the interaction point | gauges | measured | calculated | within a factor of 2 |
|---|---|---|---|---|---|
| D01 | 35 to 242 m | 20 | 1.8 | 1.7 | 18 |
| D12 | 258 to 438 m | 20 | 1.1 | 1.4 | 18 |
| D11 | 503 to 745 m | 26 | 1.5 | 1.6 | 23 |
| D10 | 764 to 1006 m | 25 | 1.6 | 1.6 | 22 |
| D09 | 1013 to 1250 m | 26 | 1.3 | 1.3 | 24 |
| D08 | 1258 to 1426 m | 18 | 1.0 | 1.4 | 15 |
| D07 | 1525 to 1761 m | 23 | 2.6 | 1.4 | 15 |
| D06 | 1768 to 2004 m | 25 | 1.6 | 1.3 | 15 |
| D05 | 2011 to 2260 m | 24 | 1.6 | 1.5 | 17 |
| D04 | 2272 to 2514 m | 25 | 1.6 | 1.5 | 22 |
| D03 | 2521 to 2757 m | 23 | 1.7 | 1.4 | 18 |
| D02 | 2764 to 2983 m | 22 | 1.9 | 1.4 | 20 |

## Where the gas costs beam in the LER

Beam particles that scatter on the gas are lost at the collimators or at a narrow part of the beam pipe. Kagero
([lifetime](../kagero.md)) gives how much each place of the ring adds to this loss: the pressure there, times the chance that a particle
scattered there is lost. That chance is high where the beta function is large.

The figure is for 1.4 A with the collimators as they stood in March 2026. The pressure comes from the gauges, times 1.7 for the difference between gauge and
beam (assumed range 0.8 to 4.3). Within 18 m of the interaction point it is the calculation above, and in the RF cavities, where no gauge was used, 3 × 10⁻⁷ Pa is assumed.

![Loss by scattering on the gas along the LER, with the pressure and the vertical beta function](img/superkekb_loss.png)

| Part of the LER | share of the length | mean pressure | share of the loss (95 % range) | the same, smoother walls |
|---|---|---|---|---|
| interaction region, within 18 m | 1 % | 1.7 × 10⁻⁶ Pa | 29 % (9 to 61) | 16 % (4 to 41) |
| nonlinear collimation (Oho), 73 m | 2 % | 2.3 × 10⁻⁷ Pa | 20 % (10 to 27) | 24 % (15 to 28) |
| local chromaticity correction, 18 to 160 m on both sides | 9 % | 0.8 × 10⁻⁷ Pa | 11 % (6 to 15) | 13 % (9 to 16) |
| wigglers (Nikko and Oho) | 11 % | 2.2 × 10⁻⁷ Pa | 12 % | 13 % |
| RF cavities | 4 % | 3 × 10⁻⁷ Pa (assumed) | 7 % (2 to 20) | 8 % (2 to 24) |
| arcs and the rest | 72 % | 0.6 × 10⁻⁷ Pa | 21 % (11 to 29) | 26 % (16 to 31) |

- Two short places, less than 4 % of the ring, make about half of the loss: the interaction region and the nonlinear collimation
  section. Both have a large vertical beta function and a high pressure. In this calculation, better vacuum there helps most per metre.
- The arcs are three quarters of the ring but add only about a fifth.
- How much the interaction region adds is the least certain number, because the pressure there is
  calculated. With smoother walls the nonlinear collimation section comes first.
- The ranges come from the assumed ranges of the pressures and the aperture. The shares have not been checked by a measurement. Only
  scattering on the gas is counted, not the loss by scattering inside a bunch (Touschek).

## Temperature of beam pipes, measured and calculated

Two comparisons with thermometers on the outside of beam pipes, in the runs of the first half of 2026. The
calculation: light on the wall, heat conduction in 3D, and cooling water ([heat](../heat.md)). The rise is
counted from the temperature without beam.

- LER: one beam pipe (B2P.62), at its end in an arc.
- HER: 16 places on eight beam pipes behind the wigglers, on both sides of each, at copper masks that catch
  the light of the wigglers.

![Measured and calculated temperature rise](img/superkekb_temperature.png)

| | calculated | measured | calculated / measured |
|---|---|---|---|
| LER, one place | 3.8 K/A | 3.9 K/A | 0.98 |
| HER, 14 of the 16 places | 10.5 to 23.8 K/A | 7.4 to 19.0 K/A | 1.32 ± 0.10 (standard deviation between the places) |

The bars of the measurements hold 10 to 90 % of the readings with a steady beam. They do not contain the
error of the thermometers.

**LER.** The flow of the water was not measured at this place: 3.7 L/min is an estimate from the pressure drop of the
channels. The band shows how much that matters: 0 to 30 bends in the hoses, and one or two
cooling rings in the bellows, instead of the estimated ones, give 3.3 to 4.3 K/A.

**HER.** The calculation is about 30 % too high, by a similar factor at all 14 places (1.2 to 1.5), while the rise itself
changes by a factor of 2.5 from place to place (correlation 0.98).

- So the distribution of the light over the masks agrees, and something common to them does not. The flow is
  the first candidate: 5.1 L/min on each side was taken for all masks from the meter of one of them, and that meter is
  doubtful. With 1.4 times this flow the ratio would be 0.97, but no other measurement of the flow confirms that.
  The bars of the calculation show ± 20 % of the flow.
- Two places on one beam pipe, the two measured points at 24 K/A, are left out of the ratio. They are hotter than
  their neighbours with the same heat, and the difference grew during the run. The reason is not known. With them the
  ratio is 1.26.

In both, the cooling of the neighbouring bellows and the contact between the flanges are assumptions as well. These
are a few places, not a test of the whole ring.

The calculations of the last four sections use drawings, positions of pumps and settings that are not public, so their scripts are not among the
examples.
