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

- `ASC` and `ASCE` are the names of the beam lines (`LINE`) in the two files, as in `USE ASC` of SAD. A file can define
  several lines, so Shinku has to be told which one is the ring.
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

## Where the gas costs beam in the HER

The same for the HER: 1.2 A, the collimators of March 2026. The gauges are taken times 1.2 (assumed range 0.6 to 2.6). Within 18 m of the
interaction point the pressure is the calculation above. In the cavities no gauge was used: 3 × 10⁻⁷ Pa is assumed in the
normal conducting ones and 1 × 10⁻⁷ Pa in the superconducting ones.

![Loss by scattering on the gas along the HER, with the pressure and the vertical beta function](img/superkekb_loss_her.png)

| Part of the HER | share of the length | mean pressure | share of the loss (95 % range) | the same, smoother walls |
|---|---|---|---|---|
| interaction region, within 18 m | 1 % | 3.2 × 10⁻⁷ Pa | 49 % (19 to 76) | 47 % (18 to 75) |
| local chromaticity correction, 18 to 160 m on both sides | 9 % | 1.9 × 10⁻⁸ Pa | 13 % (5 to 22) | 14 % (5 to 23) |
| Fuji straight section | 8 % | 5.3 × 10⁻⁸ Pa | 8 % (3 to 14) | 9 % (3 to 14) |
| normal conducting cavities (Oho) | 1 % | 3 × 10⁻⁷ Pa (assumed) | 5 % (1 to 16) | 5 % (1 to 16) |
| superconducting cavities (Nikko) | 2 % | 1 × 10⁻⁷ Pa (assumed) | 4 % (0 to 29) | 4 % (0 to 30) |
| rest of the Oho and Nikko straight sections | 12 % | 1.9 × 10⁻⁸ Pa | 5 % | 5 % |
| arcs and the rest | 67 % | 1.8 × 10⁻⁸ Pa | 15 % (6 to 25) | 16 % (6 to 26) |

- The interaction region alone makes about half of the loss. No other place stands out as the nonlinear collimation
  section does in the LER.
- 183 of the 293 gauges read their lower limit, about 1 × 10⁻⁸ Pa, so the pressure in the arcs is more an upper limit. With
  0.3 times the limit at those gauges (grey line), the interaction region makes 55 % (22 to 80) and the arcs 12 %.
- The ranges have the same meaning as for the LER, and these shares have not been checked by a measurement either.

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
| HER, 14 of the 16 places | 10.9 to 24.6 K/A | 7.4 to 19.0 K/A | 1.33 ± 0.10 (standard deviation between the places) |

The bars of the measurements hold 10 to 90 % of the readings with a steady beam. They do not contain the
error of the thermometers.

**LER.** The flow of the water was not measured at this place: 3.7 L/min is an estimate from the pressure drop of the
channels. The band shows how much that matters: 0 to 30 bends in the hoses, and one or two
cooling rings in the bellows, instead of the estimated ones, give 3.3 to 4.3 K/A.

**HER.** The calculation is about 30 % too high, by a similar factor at all 14 places (1.2 to 1.5), while the rise itself
changes by a factor of 2.5 from place to place (correlation 0.98).

- So the distribution of the light over the masks agrees, and something common to them does not. The flow is
  the first candidate: 5.1 L/min on each side was taken for all masks from the meter of one of them, and that meter is
  doubtful. With 1.4 times this flow the ratio would be 0.98, but no other measurement of the flow confirms that.
  The bars of the calculation show ± 20 % of the flow.
- Two places on one beam pipe, the two measured points at 24 K/A, are left out of the ratio. They are hotter than
  their neighbours with the same heat, and the difference grew during the run. The reason is not known. With them the
  ratio is 1.27.

In both, the cooling of the neighbouring bellows and the contact between the flanges are assumptions as well. These
are a few places, not a test of the whole ring.

The calculations from the pressure around the interaction point to here use drawings, positions of pumps and settings that
are not public, so their scripts are not among the examples. Those of the next two sections are, with the measured values.

## Power lost to the resistance of the walls

`examples/superkekb/impedance.py` puts the files of the walls into [Hamon](../hamon.md) (about a minute, with SAD for the lattices). The beam is
that of the luminosity record of 30 June 2026 ([status page](https://www-linac.kek.jp/skekb/status/web/status_plan.md.html)),
in 1990 equal bunches.

| | LER | HER |
|---|---|---|
| Current | 1.599 A | 1.198 A |
| Bunch length (rms) | 5.3 mm | 5.7 mm |
| Evaluated length | 2674 m (89 %) | 2854 m (95 %) |
| Loss factor of it | 3.39 V/pC | 3.93 V/pC |
| **Power of it** | **44 kW** | **28 kW** |
| In the pipes of the arcs | 17.5 W/m | 10.9 W/m |
| Not evaluated: tapers and steps | 276 m | 110 m |
| Not evaluated: material not known (cavities, chambers at the collision point, gate valves of the LER) | 62 m | 50 m |
| Not evaluated: jaws of collimators | 5 m | 2 m |

This is **not the loss of the ring**. Bellows, gaps of flanges, pumping ports, collimators, tapers and cavities are not in it, and
together they can take more than the walls. There are about 1000 bellows in each ring.

- Assumed: HER copper (5.8 × 10⁷ S/m). LER aluminium alloy (3.1 × 10⁷ S/m, 2072 m) or copper (602 m), as in
  `examples/superkekb/ler_materials.csv`; its coating of TiN is left out. The power goes with 1/√conductivity, so 10 % in the conductivity are 5 % in the power.
- The materials of the LER come from the types of the bellows in [SKEKB_Layout](https://github.com/tishibashi-cpu/SKEKB_Layout): `Al` between pipes of
  aluminium alloy, `Cu` between pipes of copper, `Al_Cu` where one changes to the other. The arcs are of alloy, but also much of the
  straight sections at the collision point and opposite to it. Where the type says nothing (231 m next to the cavities and around them), copper is assumed.
- The beam is on the closed orbit of SAD. In the chicane that corrects the circumference of the LER (658 to 672 m) orbit and pipe are up to 135 mm beside
  the reference orbit.
- The cross sections count as they are, with their side chambers: the LER pipe of 90 mm height takes as much as a round one of 88 mm, the HER pipe
  of 104 × 50 mm as much as a round one of 52 mm.
- Each bunch is alone here. With the fields of the others, in even distances, the power changes by 0.1 %.
- All of the power comes from frequencies at which the formula for a wall holds (`frequency_range`).

## New surfaces after a shutdown

Before the run 2025c (November and December 2025) some places of the LER were opened: a collimator was moved from D06V2 to
D03V4, two collimators got new heads (D02V1, and D05V1 with titanium on top and tantalum at the bottom), and beam pipes
were cleaned near the gauges D01_L10 and D01_L15. New surfaces give off much gas until light has cleaned them. How well does
a fit to the first weeks foretell the rest?

`conditioning.py` takes eight gauges at or near these places, up to about 13 m away. The reading per ampere is that of the
old walls, as at the end of 2024, plus gas from the new surface with a yield $(1 + D/D_0)^{-\alpha}$, whose dose $D$ starts from 0 at the shutdown. Size and $\alpha$ are fitted to 2025c
(600 A h). [`forecast`](../research.md#after-chambers-were-replaced) then goes on through January to June 2026 (4000 A h), which the fit has not seen.

![Readings of eight gauges against the beam dose, with the fit and the forecast](img/superkekb_conditioning.png)

Dots: medians of days with 0.9 to 1.5 A. Grey: 95 % range when the days of the fit are drawn at random. It holds only the scatter of
the fit, not what changes later.

| Gauge | Work | before | first day | end of 2025c | June 2026 | α (95 % range) | measured / forecast at 700, 2000, 4000 A h |
|---|---|---|---|---|---|---|---|
| | | 10⁻⁸ Pa/A | 10⁻⁸ Pa/A | 10⁻⁸ Pa/A | 10⁻⁸ Pa/A | | |
| D03_L03 | D03V4, collimator moved to here | 1.8 | 103 | 16.5 | 4.6 | 0.68 (0.54 to 0.76) | 0.79, 0.79, 1.00 |
| D03_L04 | D03V4, collimator moved to here | 1.3 | 190 | 28.1 | 6.1 | 0.64 (0.50 to 0.74) | 0.78, 0.74, 0.84 |
| D06_L24 | D06V2, collimator taken out | 2.9 | 59 | 10.8 | 5.2 | 0.72 (0.60 to 0.83) | 0.81, 0.97, 1.31 |
| D06_L25 | D06V2, collimator taken out | 1.8 | 55 | 14.7 | 6.9 | 0.52 (0.37 to 0.62) | 0.76, 1.08, 1.51 |
| D02_L17 | D02V1, new heads | 20.2 | 487 | 28.3 | 14.7 | 1.86 (1.36 to 2.34) | 0.68, 0.77, 0.78 |
| D05_L23 | D05V1, new heads | 12.6 | 65 | 12.9 | 5.1 | 2.14 (1.18 to 3.00) | 0.64, 0.44, 0.41 |
| D01_L10 | flange opened, cleaned | 1.4 | 37 | 7.4 | 2.4 | 0.64 (0.60 to 0.68) | 0.65, 0.62, 0.91 |
| D01_L15 | flange opened, cleaned | 0.8 | 7.9 | 1.6 | 1.5 | 0.96 (0.90 to 1.10) | 1.44, 1.15, 1.58 |

- **At seven of the eight gauges the forecast is right within a factor of 1.6.** Over all days and gauges, measured / forecast is
  0.84, with 95 % between 0.4 and 1.7. A calculation with one dose for the whole ring expects nothing new at these places: it would be
  up to 145 times too low in 2025c, and still up to 15 times in 2026.
- Where the collimator was put in or taken out, and at D01_L10, α is 0.5 to 0.7, at or a little below the 0.6 to 0.9 measured
  for the yields of copper.
- At D02_L17 and D05_L23 the old walls were not clean before either, and the model keeps them as they were. Both fell below that
  level in 2026. A fitted α near 2 is no property of the surface but a sign that this model does not fit there.
- At seven gauges (all but D01_L15) the readings are 20 to 40 % below the forecast right after the winter stop, during which
  all getters of the ring were activated anew, section by section between 14 and 20 January 2026. The model knows only the dose, not
  this gain in pumping speed. Between the last six days of 2025c and five days at 1.4 A in February the readings per ampere of the five gauges with α from 0.5 to 0.7 fell to 0.52 to 0.66
  times; the dose alone would give 0.8. Fresh getters fit this. Whether they are the only reason has not been shown.
  D01_L15 reads close to its lower limit and could not show such a step.
- One yield stands for all gases, and the gauges at 10⁻⁸ Pa (D03_L04 and D01 before the shutdown) are at their lower limit:
  the walls there may have been cleaner than assumed.

### A bellows replaced in the winter stop

Between 2025c and 2026ab a bellows was replaced near the gauge D11_L21, the beam pipes there were inspected and cleaned, and all
getters of the ring were activated. In the mean of the gauges of this section the pressure rose to 10⁻⁴ Pa and fell again on
24 and 25 December, after the work, and once more on 15 January, with the rest of the ring. The same script fits the first 600 A h
after the stop and leaves the other 3400 A h to [`forecast`](../research.md#getters-that-fill-and-are-activated-again).

![Readings of the gauge D11_L21 next to a replaced bellows against the beam dose, with three fits and forecasts](img/superkekb_bellows.png)

The reading was 13.6 × 10⁻⁸ Pa/A before the stop, 1683 on the first day after it, 25.3 at 600 A h and 5.5 in June 2026.

| Model | α | measured / forecast after 600 A h (95 % within) |
|---|---|---|
| new surface, old walls as before the stop | 1.14 | 0.39 (0.34 to 0.74) |
| new surface alone | 1.02 | 0.95 (0.74 to 1.35) |
| new surface alone, and getters that fill | 0.95 | 1.06 (0.94 to 1.28) |

- **The old level is the wrong start after such a stop.** The reading fell below it, as at D02_L17 and D05_L23 above.
- **The two steps are activations of the getters.** On 16 February and 18 March 2026 (378 and 1156 A h, grey lines), without beam in
  either ring, the reading rose within hours to about 5 × 10⁻⁴ Pa and fell again, as it does when getters are heated. Per ampere it
  was then 0.41 and 0.77 times that before (20 to 80 A h after, relative to the 60 A h before). D05_L23 above rose in the same way on
  both days, which is part of the reason why its forecast is too high.
- **Getters that fill explain the steps.** Their speed falls with the gas they took up, and they are fresh after each activation. The fit
  contains only the first activation; the second step is foretold. The last row leaves out 100 A h after each activation, when gas of
  the heating is still there.
- This is the clearest case. Over the other gauges whose getters were activated, the model with getters was in general no better than
  the dose alone, so it is not yet a method for forecasts. The speed and capacity of the getters are also determined poorly.

## Gas from the walls, from a residual gas analyser

In spring 2019 a residual gas analyser (RGA) in the straight section D02 of the LER recorded partial pressures. `rga.py` takes how
they rise with the current on 50 days, and asks [`reconstruct`](../research.md#what-the-gauges-determine) what the walls gave off.
The beam pipe is a plain 40 m of copper with getter strips and ion pumps of assumed speeds, each known within 50 %. The errors
of the pressures are taken as 10 %.

| Relative to H₂ | in the pressures, median (middle 68 % of the days) | from the walls |
|---|---|---|
| CO (mass 28) | 0.21 (0.17 to 0.25) | 0.13 ± 0.02 |
| CO₂ | 0.025 (0.020 to 0.030) | 0.013 ± 0.002 |
| CH₄ (mass 16) | 0.023 (0.020 to 0.030) | 0.0005 ± 0.0003 |

- The readings alone determine none of the six unknowns, four gas loads and two speeds: more gas and faster pumps look the same.
  The amounts are therefore known only as well as the pumps, to 50 %. The *ratios* of H₂, CO and CO₂ are known better,
  because the same strips pump all three.
- Methane is different. Getters do not pump it, so its small share of the gas makes a pressure like that of CO₂, and
  its error is that of the ion pumps.
- As a check, a vacuum gauge would show 5.1 × 10⁻⁸ Pa/A for these partial pressures. The RGA is near the gauges D02_L22 and D02_L23. When the beam was lost in the
  same months, D02_L22 showed 4.9 × 10⁻⁸ Pa/A, and D02_L23 2.7 times more.
- The errors contain no change of the relative speeds of the strips for the gases. Mass 28 may contain some nitrogen, and mass 16 fragments of
  other gases.
