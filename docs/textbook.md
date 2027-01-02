---
myst:
  html_meta:
    description: "Textbook problems of vacuum technology calculated with Shinku: orifice conductance, conductances in series, elbow, test dome for pumping speed, sticking of a cavity, pump-down, bakeout."
---

# Textbook problems of vacuum technology

Small examples without an accelerator and without SAD, each about a question that a textbook answers with a formula or a
rule. The programs are in `examples/chamber/`; each prints its numbers and writes one figure:

```bash
python3 examples/chamber/orifice.py figures
python3 examples/chamber/series.py figures
python3 examples/chamber/test_dome.py figures
python3 examples/chamber/cavity.py figures
python3 examples/chamber/beaming.py figures
python3 examples/chamber/transpiration.py figures
python3 examples/chamber/pump_down.py figures
python3 examples/chamber/bakeout.py figures
```

All are for free molecular flow, with molecules that leave the wall with the cosine distribution. How a chamber is described
is in [chambers.md](chambers.md).

## An orifice, and why its edge is thin

An orifice of known conductance measures a gas flow or a pumping speed from the pressures on its two
sides. `examples/chamber/orifice.py` (no SAD, about a minute) calculates such holes by following molecules and compares
them with theory. All molecules that arrive at a hole in a wall without thickness get through, so

$$ C = A\,\frac{v}{4} $$

with the area $A$ and the mean speed $v$: 9.24 l/s for N2 and a hole of 10 mm at 20 °C. A real wall has a thickness, and part
of the molecules hit the side of the hole and come back.

![Conductance of a straight hole against its thickness, and of six shapes of the edge in a plate of 10 mm](img/orifice.png)

*Left: straight hole; the statistical errors are smaller than the points. Right: hole of 10 mm in a plate of 10 mm, cut
through the axis. The angle of the cone is measured from the axis; the land is the straight part of the hole. The
statistical errors are below 0.001.*

- **Straight hole.** The calculation agrees with the formula of Berman within 0.0013, at most 1.6 standard errors. For a thin
  wall about the part (thickness / diameter) is lost: 1% at 0.01, 9% at 0.1. In a plate as thick as the hole is wide only
  half of the conductance is left.
- **Only the edge has to be thin.** The plate itself stays thick, to be flat and stiff. With a land of 0.1 mm and a cone of
  45° behind it the plate of 10 mm has 0.967 of $A\,v/4$, with 60° 0.986. With 60° and no land at all it is 0.995. A
  steep cone of 30° (0.910) or a land of 1 mm (0.907) costs about 9%. A wide flat recess serves as well (0.974).
- **A correction alone is not as good.** The loss can be calculated, but the formula needs the thickness, and it assumes that
  molecules leave the wall with the cosine distribution. If they were reflected as by a mirror, none would come back in a
  straight hole. How the wall reflects can therefore matter by at most the loss itself: up to half of $A\,v/4$ for the
  straight hole in the thick plate, but only 1% for a hole with a thickness of 0.01 diameters.
- **Either side.** The conductance between two large volumes is the same with the cone up- or downstream (45°: 8.94 l/s and
  8.93 ± 0.04 l/s).

These are conductances between two large volumes: the hole must be small against the vessels on both sides.

## Conductances in series, and what a bend costs

For two conductances one behind the other the textbook gives $1/C = 1/C_1 + 1/C_2$. `series.py` cuts a tube into two halves
and puts them together again.

![Two halves of a tube joined directly, and with a vessel between them](img/series.png)

*Left: conductance of two halves joined directly, divided by Berman's value for the whole tube. Right: two tubes of 2 d with a
cylindrical vessel between them. Bars: statistical errors.*

- **Joined directly, the formula is too low:** by 40% for a whole tube of 0.5 diameters, 28% for 2 and still 8% for 20.
  The conductance of a tube includes the resistance of its inlet, $4/(A\,v)$, and the formula counts it for every piece.
- **Counting the inlet once** helps: with the parts $W_1$, $W_2$ of the molecules that get through each piece of the same
  section (Oatley 1957),

  $$ \frac{1}{W} = \frac{1}{W_1} + \frac{1}{W_2} - 1 . $$

  This is within 4% here, always low. The rest comes from the first piece, which sends its gas forward as a beam.
- **With a vessel between them the formula is right.** The gas forgets its direction there: the calculation gives 0.185,
  0.182 and 0.180 ± 0.001 of $A\,v/4$ for vessels 2, 4 and 8 tube diameters wide and long, the formula 0.178.
- **A bend** of 90° with a straight piece of one diameter at each end conducts 6 to 8% less than a straight tube as long
  as its axis. It acts like a tube longer by about 0.35 diameters, for radii of the bend from 0.6 to 1.5 diameters.

## Measuring a pumping speed

The speed of a pump is the gas flow divided by the pressure, but the pressure is not the same everywhere near a pump. A test dome
fixes where it is measured and how the gas enters. `test_dome.py` puts a pump of known speed under a dome with common
proportions (height 1.5 D, gas let in on the axis at the height D towards the ceiling, gauge on the side wall at D/2) and
evaluates it as a measurement would. For a real measurement take the dimensions from the standard, ISO 21360-1.

![Test dome, and measured over true speed against the height of the gauge](img/test_dome.png)

*The pump keeps the part H of the molecules that arrive. Statistical errors are smaller than the points.*

- **The true speed** is that for gas that arrives evenly from all directions, as from a large vessel: $S = H A\,v/4$.
- **Height of the gauge.** Near the pump the pressure on the wall is too low and the speed reads too high, near the ceiling
  the opposite. At D/2 the reading is right within 0.5% for H = 0.1, 1.5% for H = 0.3 and 6% for a pump that keeps
  everything. For that pump the reading runs from 1.9 to 0.5 times the true speed along the wall.
- **Direction of the gas.** A narrow beam aimed at the pump is the extreme case. The part H is pumped before it ever counts
  as pressure, so the speed reads $1/(1-H)$ times too high at every height: 1.11 for H = 0.1, 1.43 for H = 0.3. Gas sent to the ceiling
  first is spread before it comes down.

## Holes in a pumping surface

A getter film or a cold surface keeps only a part s of the molecules that hit it. In a hole, a molecule that is not kept gets more
chances before it finds the way out. `cavity.py` calculates the sticking of a round hole with a closed end, seen from its mouth.

![Sticking of a hole against its depth, and pumping of a plate with holes](img/cavity.png)

*Left: holes whose wall and end have the sticking s; dashed: the well-mixed formula. Right: plate with holes 4 d deep on 60% of its area, against a flat plate.*

- **Shallow holes** act through their larger area. If all of the wall saw the mouth equally well, a wall with a times the
  area of the mouth would give

  $$ s_\mathrm{eff} = \frac{s}{s + (1-s)/a}, \qquad a = 1 + 4\,\frac{h}{d} $$

  for the depth h and the diameter d. Up to one diameter this is within 3% of the calculation.
- **Deep holes** stop gaining: the gas is taken away before it reaches the end. For small s, the balance of diffusion along the
  hole and pumping on its wall gives the depth $d/\sqrt{3 s}$ over which the gas falls by a factor e, and the limit
  $x/(1+x)$ with $x = 4\sqrt{s/3}$. For s = 0.01 these are 5.8 diameters and 0.188; the calculation gives 0.196 ± 0.002 at 16 diameters.
- **What it is good for.** Holes help where s is small: the plate with holes pumps 10 times better for s = 0.001 and 8
  times for 0.01, but only 1.2 times for 0.7. No surface can pump more than all that arrives.
- **Not included:** the larger area also holds more gas before it is full, and may give off more.

## The beam from a tube

Gas that leaves a thin opening goes in all directions, with the cosine distribution. A tube lets the molecules that fly
along its axis pass and turns most of the others back. `beaming.py` records the directions behind tubes with
`conductance.beam`.

![Molecules per solid angle behind tubes of three lengths, and the part of the gas within an angle](img/beaming.png)

*Left: molecules per solid angle for the same gas entering; points: calculated, with statistical errors. Right: part of the leaving gas within an
angle of the axis.*

- **On the axis** the intensity is the same for every length: molecules that fly straight never meet the wall. All other
  directions become weaker, so the same beam costs less gas. Behind a tube of 10 diameters 11% of the gas arrives, with the full
  intensity on the axis.
- **Part of the gas in the beam.** Within 10° of the axis are 3.0% of the gas from a thin opening, 7.2% from a tube of 2 and
  11.6 ± 0.2% from one of 10 diameters. Even a long tube sends most of its gas elsewhere.
- **Theory.** Clausing's formula (`conductance.tube_intensity`, Clausing 1930) agrees with the points within the statistics or, at 10
  diameters, within a few percent. Summed over all directions it gives Berman's transmission.
- **Where it matters.** The gas does not forget its direction behind a tube. That is the reason why conductances in series do not
  simply add up (above), and why a gas inlet must not point at the pump of a test dome.

## Vessels at different temperatures

Two vessels joined by a tube, one at 293 K, the other at 77 K. The flow stops when as many molecules go one way as the other,
and that number is proportional to $p/\sqrt{T}$. At equal pressure gas would still flow, from the cold to the warm side. At rest

$$ \frac{p_1}{p_2} = \sqrt{\frac{T_1}{T_2}} , \qquad \frac{n_1}{n_2} = \sqrt{\frac{T_2}{T_1}} , $$

which is called thermal transpiration. `transpiration.py` gives parts of a chamber their own temperature
(`Model.wall_temperature`).

![Pressure and density along the axis through both vessels and the tube, for two temperature profiles of the tube](img/transpiration.png)

- **The ratio** does not depend on how the temperature falls along the tube: on the wall of the vessels it is 0.5125 for a step as for an even
  fall, the same as the theory. On the axis of the cold vessel it is about 1% higher, because some of the molecules there come
  straight from the warmer tube.
- **Gauges.** A gauge at room temperature on a cold vessel reads too much. The pressure in the vessel is $\sqrt{T/293\,\mathrm{K}}$ times the reading, 0.51 at 77 K and
  0.12 at 4.5 K. What counts for the scattering of a beam is the density. It is 1.95 and 8.1 times that of the gas in the gauge.
- **Assumed:** molecules leave a wall with its temperature. In reality light gases do not adapt fully at one hit.

## Pumping a vessel down

A vessel of 21 l with a pump of 50 l/s, filled with nitrogen at 0.01 Pa when the pump opens. `pump_down.py` follows the pressure from
hundredths of a second to ten years, with gas loads assumed for a steel wall that was not baked: water falling as $1/t$, hydrogen that diffuses out of the metal
as $t^{-1/2}$, and a small leak.

![Pressure against time from 0.02 s to ten years with the parts of the gases, and pressure along a tube at six times](img/pump_down.png)

*Left: mean pressure on the wall. The loads of water and hydrogen are held constant during the first minute; how they begin is not known. Right: a tube of
400 mm, 20 mm wide, pumped at its left end.*

- **The volume is empty at once.** Its gas falls by 1/e every $V/S$ = 0.42 s. After ten seconds nothing is left of it.
- **Then the walls decide.** The pressure is $Q(t)/S$. With water at $1/t$, ten times lower pressure takes ten times as long: 3.6e-5 Pa after
  an hour, 3.6e-6 Pa after ten. Baking takes the water out, and leaves the hydrogen.
- **At the end is the leak.** A constant load never pumps down. The slope of the curve in this plot tells which gas load
  is at work: −1, −1/2 or 0.
- **A tube empties by diffusion.** The pressure falls by 1/e in 23 ms. Diffusion alone gives
  $4L^2/(\pi^2 D)$ = 21 ms with $D = d\bar v/3$, for a tube so long that its ends do not count. Volume over conductance gives 51 ms, too long by a factor of two: most of
  the gas does not have to pass the whole tube.

## What a bakeout does

The same vessel, now with water that sticks to its wall and is freed again, and with hydrogen dissolved in the steel. `bakeout.py`
heats it for 24 hours, ten hours after the start of the pump.

![Pressure against time without bakeout, baked at 80 and 150 °C and with a cold end plate; partial pressures of water and hydrogen after a week against the temperature of the bakeout](img/bakeout.png)

- **Without heating** water comes off as $1/t$ by itself: the weakly bound molecules first, then ever stronger ones. After a week it still makes 1.3e-7 Pa, four times
  the hydrogen, and after 300 days 31% of the water is still there. All of that is bound so firmly that it hardly matters.
- **Heating** raises the pressure up to a hundredfold for a few hours, while the water leaves. At 150 °C all of it goes. Back at room temperature the pressure is 2.1e-8 Pa instead of 3.3e-7 Pa on the third day.
- **Even 80 °C helps:** it leaves the most firmly bound 19%, which at room temperature stays where it is. In the model, 24 hours
  at 60 °C bring the water to a thirtieth. In practice 120 °C for at least 12 hours are recommended for metals (Chiggiato 2020).
- **Then hydrogen is left.** A day at 150 °C lowers it by a third only, at 250 °C by a factor of four, because it must diffuse out of the metal. Much less takes a treatment of the parts in a vacuum furnace at
  950 °C before assembly.
- **A cold place spoils it.** With the end plate at room temperature, the plate takes up water from the warm gas and keeps half of its own. On the third day the
  water is back at 3.5e-9 Pa, where the vessel heated all over has none.

The density of the water is chosen to give the measured 3e-7 Pa m³/(s m²) after 10 hours, and the content of hydrogen to give the 3e-9 after a day at 150 °C
(both from Chiggiato 2020). The rest follows from the model ([chambers.md](chambers.md#water-on-the-wall-and-baking-it-out)); real walls differ.

## References

- P. Chiggiato, [arXiv:2006.07124](https://arxiv.org/abs/2006.07124) (2020): outgassing of water and hydrogen, isotherms, bakeout, vacuum firing.
- P. A. Redhead, J. Vac. Sci. Technol. A 13, 467 (1995), [doi:10.1116/1.579381](https://doi.org/10.1116/1.579381): pump-down of an adsorbed gas.
- P. Clausing, Z. Phys. 66, 471 (1930): directions of the molecules behind a tube.
- C. W. Oatley, Br. J. Appl. Phys. 8, 15 (1957), [doi:10.1088/0508-3443/8/1/305](https://doi.org/10.1088/0508-3443/8/1/305): composite systems at very low pressure.
