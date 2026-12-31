---
myst:
  html_meta:
    description: "Calculate particle accelerator beam lifetime due to residual gas scattering and the Touschek effect using Shinku's Kagero module."
---

# Kagero: beam lifetime from the residual gas and the Touschek effect

`shinku.kagero` calculates how fast a stored electron or positron beam is lost by scattering on
the residual gas, where in the ring and on which gas. It takes the optics from the SAD lattice,
the aperture from the wall file and the collimator settings, and the pressure from Kiryu, from
gauges or from assumed values. The Touschek effect can be added, with the momentum acceptance and
the dynamic aperture from tracking in SAD.

```bash
cd examples/lifetime
python make_wall.py             # an invented chamber
shinku-kagero ring.toml         # needs SAD: export SHINKU_SAD=/path/to/SAD/bin/gs
shinku-kagero touschek.toml     # with the Touschek effect, tracking and magnet errors
```

The folder of the results holds `report.txt`, `breakdown.csv` (losses by process, place, gas and
pressure entry), `regions.csv` and `map.csv` (where the losses come from, see below), `places.csv`
(optics, pressures and losses along the ring), `aperture.csv` (the tightest places),
`collimators.csv` (each collimator alone), `scan.csv`, `momentum.csv` and `dynamic.csv` (tracking),
`emittance.csv`, `gauges.csv` (when a calculation is brought to gauges), figures and a copy of the input.

## Input

All lengths in m, pressures in Pa, times in s, x and y in the coordinates of the lattice (see
"Coordinates" in [geometry.md](geometry.md); +y mostly points down).

| Table | Entries | Default | |
|---|---|---|---|
| `[lattice]` | `file`, `line` | needed | SAD lattice and the name of its line |
| | `radiation` | true | closed orbit and modes with radiation loss |
| | `step` | 0.25 | largest distance between the places |
| | `setup` | | file with FFS commands after the line is selected: magnet errors, knobs, corrections |
| | `seed` | | seed of the random numbers in `setup` |
| `[aperture]` | `wall` | | wall file for the whole ring |
| | `two_jx`, `two_jy` | | limits set by hand for twice the action of modes 1 and 2 |
| | `momentum` | | largest \|dp/p\| that survives, e.g. from a dynamic aperture |
| | `range`, `momentum_range` | | 95 % ranges of factors on twice the action and on the momentum acceptance |
| `[beam]` | `current` | | [A], for pressures given at another current |
| | `other_lifetime` | | e.g. a measured Touschek lifetime, added to the result |
| | `measured_lifetime` | | [s], only to compare: which pressure would explain it |
| `[touschek]` | `bunches` | needed | number of bunches; the current is that of `[beam]` |
| | `emittance_x`, `emittance_y`, `energy_spread` | lattice | of modes 1 and 2 [m]; relative |
| | `bunch_length` | lattice | rms [m]; give the measured one, bunches lengthen with current |
| | `scan` | | other vertical emittances to try [m], with the same momentum acceptance |
| `[tracking]` | `turns` | 1000 | |
| | `places` | 60 | places with a momentum acceptance of their own |
| | `highest` | 1.1 x bucket | largest momentum change tried |
| | `directions` | 9 | of the dynamic aperture; 0 leaves it out |
| `[[collimator]]` | `name`, `s`, `x`, `y` | | jaws at `[from, to]` |
| | `replace` | 0 | leaves out the wall within this distance |
| `[[nonlinear]]` | `name`, `s`, `k2`, `sk2`, `collimator` | | thin sextupole in front of a collimator |
| `[[pressure]]` | `name`, `s` | whole ring | `[from, to]` or a list of them; `[370, 6]` passes s = 0 |
| | `value`, `gauges` or `file` | needed | one of them, or `file` and `gauges` together, see below |
| | `readings` | `gauges.csv` next to `file` | calculated readings, for `file` and `gauges` together |
| | `smooth` | 0 | [m], over which measured / calculated is averaged; 0: straight lines between the gauges, those at the same place averaged |
| | `lowest` | 0 | [Pa]; gauges that read this or less are left out |
| | `gases` | N2 | shares of the partial pressures (not for `file`) |
| | `period` | | [m]; `file` holds one period of the ring, such as one cell, and is repeated |
| | `factor` | 1 | multiplies the pressure |
| | `current`, `base` | | the pressure holds at this current; `base` is the part without beam, before `factor` |
| | `range` | | 95 % range of a factor on the pressure |
| | `scan` | | absolute pressures [Pa] at operating current, after scaling (with `value`) |
| `[[section]]` | `name`, `s` | the entries | parts of the ring for the breakdown |
| `[output]` | `folder`, `figures`, `samples`, `seed`, `temperature` | | gas temperature 293.15 K |

**Pressure.** Each place takes the last entry that covers it.

* `file`: a table with `s_m` and columns such as `p_CO_Pa`; the `orbit.csv` of `shinku run`
  ([run.md](run.md)) can be used as it is. s < 0 is counted back from the end of the ring.
* `gauges`: a table with `s_m` and `p_Pa` (or the name in `column`), interpolated around the
  ring. A gauge stands at a port and reads as nitrogen; `factor` converts the reading to the
  beam (`shinku-kiryu factor`, [factor.md](factor.md)). With `gases` left out, the pressure is that of N2 with the same
  scattering.
  `gauges` can also take the readings straight from a table logged against time, at a given beam current:
  `gauges = { file = "log.parquet", current = [1.19, 1.21], ... }`, see [gauges.md](gauges.md).
* `file` and `gauges` together: the calculated pressure of each gas along the beam, brought to the
  measured level. For each gauge the measured reading is divided by the one that Kiryu calculates at the
  same port, and this ratio, interpolated along the ring, multiplies all gases. The pressure between
  the gauges, the step from the port to the beam and the mixture of gases then come from the
  calculation, so `factor` stays 1. The table of `gauges` needs the names (`gauge`), as in the
  `gauges.csv` of `shinku run`; a pump with `gauge` in its input file gives the calculated ones. For a whole ring
  `shinku-kiryu factor` ([factor.md](factor.md)) writes both tables.
  `current` and `base` are those of the measurement; the current of the calculation does not matter.
  The report gives the scatter of the ratios, and how well each gauge follows from the others with
  and without the calculation: if the calculation does not help there, its peaks between the gauges are not
  confirmed either. What the gauges cannot see (speed of the pumps at the port, sensitivity,
  mixture) belongs in `range`.
* `value`: one pressure. Use an entry of its own for a part without gauges or calculation, such as
  RF cavities, with `scan` and `range`, so that the report shows what the assumption does.

**Collimators.** The wall file holds the chamber at one time. Jaws only narrow it, unless
`replace` takes the drawn ones out. Collimators are moved, added and taken away over the
years: keep one input file for each period, with the settings of that time. For a collimator that was
not there, give the opening of the pipe with `replace`.

## Which part of the ring matters

`[[section]]` divides the ring; a place belongs to the first section that covers it, and what is left
is "rest". For each one the report and `regions.csv` give the share of the losses from the gas, with
its 95 % range when the input has ranges, and the share divided by the share of the length
(`density`), next to the mean pressure and beta functions that cause it. `map.csv` and `map.png` show the
losses in 150 pieces of the ring, and the report names the largest.

The place is where the scattering happens. The particle is lost at the tightest collimator or
elsewhere, often many turns later.

With `measured_lifetime` the report gives the factor on each pressure alone, and on all
of them, that would lead to it. A factor far beyond what the pressure can be in error rules this
explanation out.

## Model

* **Optics.** SAD gives the closed orbit and the normal modes (6 x 6, with coupling and
  dispersion) at many places, also inside elements.
* **Aperture.** A particle with the amplitudes $A_1$, $A_2$ of the two transverse modes is lost if any
  combination of the two phases takes it out of the chamber at any place. The free distance is
  measured from the closed orbit in all directions, side chambers included. The result is a curve in the plane of $A_1$ and $A_2$; $A^2$ is
  twice the action.
* **Nuclei.** Rutherford scattering with Moliere's screening. The smallest angle that is lost is
  found for each direction. With a vertical limit only, this is the usual
  $\sigma = 2\pi r_e^2 Z^2 \beta_y / (\gamma^2 \cdot 2 J_y)$.
* **Electrons.** The same with $Z$ for $Z^2$, atomic electrons taken as free. This is Moller scattering
  (Bhabha scattering for a positron beam; both are the same at these small angles). The energy that
  goes to the electron, $\gamma\theta^2 / 2$ of the beam energy, is far below the momentum
  acceptance, so that the angle decides.
* **Bremsstrahlung.** Complete screening with the electrons (Tsai, in the form of the Particle
  Data Group), above the momentum acceptance: the smallest of the RF bucket, of the chamber
  with the oscillation around the dispersive orbit, and of `momentum`.
* **Nonlinear collimator.** A particle at the sextupole gets its kick, and SAD's transfer matrix
  takes it to the jaws. The kick does not change the later turns.

Not included: beam-beam effects, ions, scattering on the nucleus beyond Rutherford. The gas
lifetime uses linear motion with all phases, which overestimates it when the dynamic aperture is
smaller than the chamber. `[tracking]` shows whether that is so; use `two_jx`, `two_jy` and
`momentum` then.

## Touschek effect

Two particles of a bunch scatter on each other (Moller scattering) and turn transverse into
longitudinal momentum. `[touschek]` adds the losses:

* **Rate.** Piwinski's formula (DESY 98-179) with the second moments of the beam at each
  place from the normal modes, so vertical dispersion and coupling are in it. Intrabeam scattering
  is not: give measured emittances and the bunch length at the current, or
  [calculated ones](research.md#bunches-with-current).
* **Momentum acceptance, linear.** Without `[tracking]`: the smaller of the RF bucket and the
  chamber for linear motion. It has no resonances and no change of the optics with momentum,
  and can be wrong by a large factor in either direction.
* **Momentum acceptance, tracked.** With `[tracking]`, a particle on the closed orbit gets a momentum
  change at a place, and SAD tracks it through all magnets, with RF and radiation damping (without
  its random part). It is lost when it hits the chamber or the jaws. `highest` is
  tried in 8 steps, then the step where the first loss occurs is divided by 5 and by 4, so the
  resolution is 1/160 of `highest` (the rate goes with the second to third power of the acceptance);
  islands of stability beyond the first loss do not count. The places are
  chosen so that each stands for the same share of the losses.
* **Chamber in the tracking.** Rectangles (SAD's `APERT`) at the entrances of the thick elements, with
  the opening of the wall and jaws along x and y. The opening inside an element is brought to the
  nearest entrance with the square root of the beta functions. Corners are not cut.
* **Dynamic aperture.** The same runs track particles from s = 0 with amplitudes in both modes, from
  the phase where x and y are largest. The report gives the ratio to the linear aperture.

A sextupole of `[[nonlinear]]` must also be in the lattice for the tracking to see it.

The time goes with elements x particles x turns: a ring of some thousand elements needs about a
quarter of an hour on four cores for 40 places and 800 turns. The error in the report is only the spread between
the places. Take enough turns for several
synchrotron periods, and repeat with more turns to see whether the result holds.

## Errors in the lattice

A lattice without errors has almost no vertical emittance and a larger dynamic aperture than a
real ring. The commands in `setup` run after the line is selected, before the closed orbit is
calculated, in every run of SAD including the tracking. `examples/lifetime/errors.sad` displaces
and rolls all quadrupoles:

```
DELX RANDOM 20e-6 Q*;
DELY RANDOM 20e-6 Q*;
DTHETA RANDOM 2e-4 Q*;
```

* `shinku-errors` ([errors.md](errors.md)) writes such files for a chosen beta beat and vertical
  emittance, one for each seed. `shinku-kagero ring.toml --setup errors_*.sad` then runs all
  of them: a folder of results for each, `setups.csv`, and the shortest, median and longest lifetime.
* Do not set errors with `LINE["DX","Q.3"]=...`: for elements used more than once SAD
  replaces them by those of the first one ([errors.md](errors.md)).
* Name the elements and do not count them: the tracking adds `APERT` elements (`SHNKA0`, ...),
  which change the numbers of the positions.
* SAD's search for the closed orbit with radiation can give up when a lattice with small vertical
  beta at the start has vertical errors, although the orbit exists: its test weights $p_y$ very
  strongly. Shinku therefore sets wider `CODCONV` weights in front of `setup`; the orbit is the
  same. If you work in SAD directly, `CODCONV={1,1,10,1000,1,1};` before `CELL` does it. When no
  orbit is found the program stops.
* Errors as measured are usually larger than what remains after the corrections of the machine.
  Either put the corrections in the file, or use small errors that leave the beta beat and the
  vertical emittance of the corrected ring (`shinku-errors`).
* With random numbers set `seed`, so that all runs get the same errors, and repeat with other seeds.
  The program stops if the closed orbits of the runs differ.
* Orbit and coupling corrections, or knobs of the machine, can follow in the same file.

**Ranges.** Each `range` is the 95 % range of a factor, log-normal with median 1 and a
different width on each side. The ranges are varied independently. The report gives the median and 95 % range of
the lifetime and the effect of each input alone.

## From Python

```python
import shinku

case = shinku.load("ring.toml")
for current in (0.2, 0.4, 0.8):         # optics, aperture and tracking: only the first time
    case["beam"]["current"] = current
    r = case.run()
    print(current, r.lifetime / 60, r.by("section"))
```

More in [python.md](python.md). With `[tracking]`, a new current repeats the tracking;
`shinku.kagero.lifetime.run(d, folder, prepared=ring)` keeps the old one.

`r.regions()`, `r.map(width)`, `r.needed(lifetime)` and `r.ring.aperture.jaws` hold the tables above.

## Comparing with a measurement

A measured lifetime contains the Touschek effect, and beam-beam losses in collision, so compare
with single-beam operation. `shinku.kagero.measured` prepares the data:

```python
from shinku.kagero.measured import decay_points, fit, gas_factor, loss_rates, separate

r = loss_rates(t, current, minimum=20)          # 1/lifetime, also between top-up shots
p = decay_points(t, current, 20, other, 1)      # one value a minute, the other beam below 1
f = fit(rate, gas, touschek)                    # rate = f.gas x gas + f.touschek x touschek
fit = separate(rate, ey, setting)               # rate = T / sqrt(ey) + rest[setting]
f, other = gas_factor((fit.rest["narrow"], fit.rest["wide"]), (calc_narrow, calc_wide))
```

`decay_points` picks from a long record the points at which the beam only decayed. `fit` with the
calculated losses at these points shows how much the calculation lacks and in which part;
`f.correlation` near 1 warns that gas and Touschek losses rise together and cannot be told
apart: then measurements with other bunch numbers or emittances are needed. The same function with the mean pressure
and $I / (N_b \sigma_z)$ gives the constants of the usual regression.
`examples/lifetime/compare.py` does all of this with a made-up record.

To see what a change of the machine did, compare the two periods first without any calculation:

```python
from shinku.kagero.measured import matched_ratio

m = matched_ratio(rate, now, rate_before, before, within={"current": 0.2, "bunch": 0.1}, group=decay)
m.ratio, m.low, m.high                          # loss now / loss before at similar conditions
```

`now` and `before` are dicts of arrays. The range counts whole decays, because the points of one
decay are not independent; with two or three decays it is not meaningful. If the calculated ratio
differs, check the tune first: the momentum acceptance from tracking can change much with it. Set
the lattice to the measured tune ([errors.md](errors.md), "Setting the tunes") and vary it. A tune
measured for the whole bunch need not be the tune of single particles in the model.

`rest` is often taken as the gas loss, but it holds every loss that does not follow $1/\sqrt{\epsilon_y}$.
Measuring with two openings of the collimator that limits the vertical aperture tests this: the
opening changes the gas loss in a known ratio, so the difference gives the factor `f` on the
calculated gas loss, and `other` is a loss that the opening does not change. A factor on the
pressure alone would leave `other` at zero. The result depends on how well the two openings, and
the strength of the sextupole of a nonlinear collimator, are known: repeat it over their ranges.

## Checks

`tests/test_kagero.py`: the formulas above, radiation lengths against the Particle Data Group,
free distances of simple shapes, and tracking: particles kicked by 97 % of the calculated angle in
several directions stay inside the jaws of an invented coupled ring for 300 turns in SAD, and those
kicked by 103 % pass them; shares, ranges and needed pressures against direct sums. `tests/test_touschek.py`: the Touschek rate against a direct Monte Carlo
integration of the Moller cross section over the momenta of the bunch (0.5 %), and the losses with
`APERT` elements against the positions in the original lattice turn by turn.
