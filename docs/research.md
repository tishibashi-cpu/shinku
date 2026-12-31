---
myst:
  html_meta:
    description: "Studies with Shinku: gas loads from vacuum gauges, placement of pumps and gauges, ion-induced pressure instability, conditioning, magnet errors, importance sampling, temperature diagnostics, intrabeam scattering, Touschek losses."
---

# Studies

The other pages of the guide go from a machine to its light, pressure and lifetime. The functions here
ask the questions around that: what do the gauges really say, where would a pump help most, what
happens after chambers were replaced, how much does a result change with the errors of the magnets?

| Question | Function | Example |
|---|---|---|
| Which gas loads and pumping speeds explain the readings, and which cannot be told apart? | `reconstruct` | `gauges.py` |
| Where to put the next gauges? | `select_gauges` | `gauges.py` |
| Where to add pumping speed? | `sensitivity`, `allocate` | `gauges.py` |
| How does the pressure develop when chambers are replaced? | `forecast` | `history.py` |
| At which current do ions or a warm wall let the pressure run away? | `critical_current`, `equilibrium` | `feedback.py` |
| How often is a limit passed, over many sets of magnet errors? | `ensemble`, `risk` | `magnet_errors.py` |
| Water, light or a sensor: what changed a temperature? | `diagnose` | `temperatures.py` |
| How large is the bunch with current, and what does this do to the lifetime? | `equilibrium_beam`, `bunch_shape` | `bunch.py` |
| What impedance does the resistance of the wall give? | `wall_impedance`, `frequency_range` | `impedance.py` |
| Where are Touschek particles lost, and what does the lifetime depend on? | `loss_map`, `lifetime_elasticity`, `converge` | `losses.py` |
| Which heat, water or pump does one sensor or gauge see? | `temperature_sensitivity`, `chamber_sensitivity` | `derivatives.py` |
| Less noise where little reflected light arrives | `importance_from` | `importance.py` |

```bash
python3 examples/research/gauges.py out         # also feedback.py, temperatures.py, derivatives.py, impedance.py: no SAD
SHINKU_SAD=/path/to/SAD/bin/gs python3 examples/research/history.py out
```

All examples are in [`examples/research`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/research)
and use invented machines; numbers and figures below are theirs. The functions are called from Python only and
are new: their arguments may still change. They have been tested against known solutions and artificial data. Two have been compared with measurements, `forecast` and
`reconstruct`: see [SuperKEKB](results/superkekb.md#new-surfaces-after-a-shutdown).

The pressure is that of a `Line` (`shinku.kiryu.line`), one dimension along the ring, one gas at a time:

$$
A\, p = q , \qquad A = \text{(flow between the cells)} + \mathrm{diag}(S)
$$

with the gas load $q$ [Pa m³/s] and the pumping speed $S$ [m³/s] of every cell. `line.matrix()` gives $A$.

## What the gauges determine

`reconstruct` looks for factors $x \ge 0$ on assumed gas loads $Q$ and speeds $P$ such that

$$
\bigl(A + \mathrm{diag}(P x)\bigr)\, p = q_0 + Q x
$$

gives the readings, for several gases and several operating points at once. A reading is any sum over the
pressures of the cells and gases: a gauge with its sensitivity to each gas, a partial pressure from a residual gas
analyser (RGA), or the loss rate of the beam from the gas (`loss_weights`).

```python
from shinku.research.vacuum import Gas, Observation, loss_weights, reconstruct

h2 = Gas(line, source, pump, response)          # Q and P: cells x parameters; readings x cells
fit = reconstruct([Observation([h2, co], data, error)], start, prior=1.0, prior_error=0.5)
fit.x, fit.std                                  # the factors and their errors
fit.data_std                                    # the errors without the prior; inf: not determined
fit.covariance                                  # for the error of a ratio of two factors
fit.data_rank, fit.rank                         # combinations determined, without and with the prior
fit.data_condition                              # largest over smallest error of a combination
```

**Look at `data_std` first.** More gas and more pumping can give the same readings, and the fit then returns
what was assumed before. In the example, five factors are unknown: a ring of 216 m with 12 gauges, two gases,
three new chambers, readings with errors of 5 % (10 % for the loss rate). The errors of the factors from the readings
alone are:

| Readings | H₂, old wall | CO, old wall | new chambers | H₂ speed | CO speed |
|---|---|---|---|---|---|
| gauges | not determined | not determined | 2.8 | 2.9 | 7.5 |
| gauges, RGA | 1.1 | 9.3 | 4.6 | 0.66 | 15 |
| gauges, RGA, loss rate | 0.36 | 0.75 | 0.30 | 0.21 | 1.2 |

Twelve gauges alone do not determine a single factor. One RGA helps with H₂. The loss rate weighs the gases
differently again: with it, all factors but the speed for CO have errors below their size.

- A full rank is not enough. Two readings that see two loads almost alike, in the ratios 1 : 1 and 1 : 1.001, with
  an error of 1 each, give `data_rank` 2, but a `data_std` of 1400 for both loads and a `data_condition` of 4000. In
  `covariance` the two errors are almost opposite: the sum of the loads is known to 1, their difference is not.
- The *start* must not matter: try several. The *prior* does matter; give one only if you would defend it.
- Take off first what the gas does not cause: the base of a gauge, the Touschek part of a loss rate. Gauges at
  their lower limit are no readings.
- `error` is taken as independent from reading to reading. A calibration that is wrong for all gauges is not;
  make it a parameter, or vary it.
- The errors are linear approximations, and mean nothing for a factor that ends at 0.

`select_gauges` takes rows of `data_jacobian` calculated for all possible places, and picks those
that tell most about all factors together, one after the other. In the example it chooses one gauge in the
middle of each group of new chambers, and two in the undisturbed part, far from them.

![Pressure of both gases from the readings; CO before and after the additional pumps; speed added at each place](img/gauges.png)

## Where to add pumps

`sensitivity` gives, with one more solution, how the loss changes with the gas load and with the speed of every
cell. `allocate` distributes a given total speed so that the loss is smallest:

```python
from shinku.research.vacuum import allocate, sensitivity

r = sensitivity(line, weights)                  # r.loss, r.by_gas, r.by_speed
more = allocate(line, weights, 0.5, places, limit=0.15)     # [m^3/s] in total, and at most per place
```

| 0.5 m³/s more for CO | Beam loss from CO |
|---|---|
| shared equally by 48 places | −20.8 % |
| at the 4 places with the highest pressure | −32.4 % |
| `allocate` | −36.6 % |

The best solution has the same benefit per m³/s wherever a pump was added. Here it puts most of the speed at the
new chambers and shares the rest thinly, and the gain over the simple choice is small: **compare with simple choices
before building anything.** The speeds are those at the beam pipe, behind the conductance of the port (`limit`), and
hold for one gas. Calculate the chosen pumps again with real sizes and all gases.

## After chambers were replaced

Kiryu's `[dose]` gives the same beam dose to the whole wall. `forecast` counts the photons of every cell by itself, over
any history of currents, stops, replaced chambers (`retain` = 0) and changed pumps (`speed_factor`). The yield is

$$
\eta(D) = \eta_0 \left(1 + \frac{D}{D_0}\right)^{-\alpha} ,
$$

averaged exactly over each interval. Far above $D_0$ this is the law of `shinku.kiryu.gas.Yield`, whose numbers can be used:

```python
from shinku.research.dynamics import forecast

y = YIELDS["copper"]["CO"]
r = forecast(line, flux, seconds, y.eta0 * line.length, y.d0, y.alpha,      # flux: photons/s/m
             retain=retain, weights=weights)                                # intervals x cells
r.pressure, r.loss, r.dose
```

![Beam loss against dose, and the pressure around the new chambers](img/history.png)

In the example two half-cells, 9 m of 216 m, are replaced after 2000 A h. In the first 50 A h afterwards the beam loss from CO is
3 times higher than before, and 57 % of it comes from these 9 m. It is back within 10 % after 250 A h. A single dose
for the whole ring shows none of this.

At [SuperKEKB](results/superkekb.md#new-surfaces-after-a-shutdown), a fit to the first six weeks after a shutdown foretold the
next five months within a factor of 1.6 at seven of eight gauges (medians).

### Getters that fill and are activated again

With `getter` and `capacity`, `forecast` also counts the gas that the getters of every cell have taken up, $N$. Their speed falls
as

$$
S(N) = S_0\, e^{-N/C} , \qquad \frac{dN}{dt} = S(N)\, p ,
$$

and `activated` marks the intervals at whose start they are fresh again ($N = 0$):

```python
r = forecast(line, flux, seconds, eta, scale, alpha,
             getter=speed,              # fresh, m^3/s per cell, besides the pumps of the line
             capacity=capacity,         # Pa m^3 per cell that lowers the speed by a factor e
             activated=activated)       # intervals x cells, true or false
r.taken                                 # Pa m^3 in the getters at the end of each interval
```

This is for one gas; other gases that fill the same getter are not counted. Hydrogen goes into the bulk and needs a capacity of
its own. The exponential is an assumption; where a measured curve of the getter is known, take $C$ from it. The gas
set free by the heating is left out, so readings soon after an activation lie above the curve. Within an interval the pressure is
constant; take intervals in which the speed changes little. In one cell the result agrees with the exact solution to
10⁻³ (1000 intervals, `tests/test_research.py`).

[A gauge of SuperKEKB](results/superkekb.md#a-bellows-replaced-in-the-winter-stop) shows it at work.

The pressure is the steady one for the mean yield of each interval; a pump-down is not included.

## Ions and a warm wall

The beam ionizes the gas, the ions hit the wall and free more gas. With $\eta$ molecules per ion and the cross
section $\sigma$, a length $L$ of beam pipe gives off $(\eta \sigma L / e)\, I p$ (`ion_feedback`). Above a
critical current there is no steady pressure any more. Between pumps of large speed at a distance $L$ it is

$$
(\eta I)_\mathrm{crit} = \frac{\pi^2 c\, e}{\sigma L^2} ,
$$

$c$ being the conductance times the length. `critical_current` finds it for any line, from the largest eigenvalue of
$A^{-1} B$, where $B$ holds the values of `ion_feedback`.

| Pumps every 8 m, beam pipe of 60 mm, CO, η = 3 | Critical current |
|---|---|
| formula | 1.46 A |
| 10⁴ m³/s | 1.47 A |
| 0.2 m³/s | 1.29 A |
| 0.1 m³/s | 1.15 A |
| 0.05 m³/s | 0.93 A |

(The first two differ because the pumps are in the middle of the first and last of 400 cells.)

![Pressure against current without feedback, with ions, and with ions and a warm wall](img/feedback.png)

`equilibrium` adds gas that depends on the temperature of the wall, thermal ($e^{-E/kT}$) and from light, with a
function of yours that gives the temperature for a pressure. The iteration starts from a cold wall and ends at the
first steady state above it, or with an error when the pressure runs away. Current, light and temperature must belong together. That a steady state exists does not
prove that it is stable, and one gas is followed: the ions of one gas that free another are not included.

## Spread over magnet errors

`ensemble` repeats a calculation for many random sets of magnet errors, and `risk` says how often the result
is above a limit:

```python
from shinku.research.diagnostics import ensemble

def measure(lattice, rng):                      # a ring with errors: any number or numbers
    return lattice.light(wall, (21.7, 22.1), current=0.5).deposits.power.sum()

r = ensemble(ring, [dict(elements=["Q*"], dx=5e-5, dy=5e-5, roll=0.0, k1=1e-3)], range(20), measure, limit=800)
r["quantiles"], r["probability"], r["lower"], r["upper"]
```

![Distance of the light from the middle of the mask in 20 sets of errors](img/magnet_errors.png)

In the example, errors of 50 µm of the quadrupoles leave the power on a mask within 1 %, but move the light up or down
by up to 0.8 mm. It leaves the part of ±0.5 mm in 25 % of the sets. **With 20 sets, the 95 % interval is 11 to 47 %.** And
0 of 20 still allows 16 %.

The errors are those of `shinku-errors` ([errors.md](errors.md)), at the size given and without a correction of the orbit. For
sets that reach a given beta beat and emittance, pass a function instead of the groups:

```python
ensemble(ring, lambda seed: Path(f"error_sets_out/errors_{seed}.sad").read_text(), [1, 2, 3], measure, limit)
```

A set without a stable ring stops the calculation; `skip_unstable=True` leaves it out and lists it.

## Patterns in temperatures

Measured minus calculated temperatures scatter. `diagnose` asks whether they do so in the pattern of a known
cause: less water in one line, more light, a drift of one sensor. The pattern is the calculated change of every sensor
for one unit of the cause.

```python
from shinku.research.diagnostics import diagnose

z, found = diagnose(measured, predicted, 0.3, {"water of line 2": change, "light": other}, threshold=4,
                    persistence=3)
found["light"]["score"], found["light"]["alert"], found["light"]["residual_chi2"]
```

![Measured minus calculated temperatures, and the score of five patterns against time](img/temperatures.png)

In the example, line 2 has 7 % less water from the hour 50 on:

| Pattern | First alert | Amplitude, 60 to 90 h | χ² per reading |
|---|---|---|---|
| water of line 2 | 52 h | 7.7 % less water | 0.98 |
| light | 52 h | 2.1 % more light | 8.2 |
| water of line 1, water of line 3, sensor 11 | none by then | | 12 |

Two patterns give an alert, because more light also warms line 2. **Only the one with χ² near 1 explains the readings.** Later, a
drift of sensor 11 also raises the score of its water line. An alert is a reason to look, not a cause.

Without a cause the score is normal with rms 1 if `error` is right. A calculation that is wrong by some percent
for all currents is not noise: fit it on a normal period first, and test the thresholds on periods whose history is known.

## Bunches with current

The Touschek lifetime goes with the density of the bunch, and the density changes with the current. Two effects are here:

**Scattering inside the bunch** (intrabeam scattering). `ibs_growth` gives the growth of the three
emittances from the integral of Bjorken and Mtingwa, written with the moments of the beam from the normal modes, so vertical dispersion and coupling are
included. `equilibrium_beam` finds the size at which radiation damping and scattering balance:

```python
from shinku.research.bunch import bunch_shape, damping_times, equilibrium_beam, wake_strength

optics = ring_optics(text, "RING")
b = equilibrium_beam(optics, particles, damping_times(text, "RING"), e2=e2, coupled=1.0)
beam = touschek.beam(optics, *b[:4])                        # for the Touschek lifetime
```

`coupled` is the part of the vertical emittance that comes from coupling and grows with the horizontal one. It has to
be known or assumed, and matters: the rest, from vertical dispersion, grows by itself.

**A wake** changes the length and the shape. `bunch_shape` solves the equation of Haissinski for the density
$\lambda(z)$, with the head at $z > 0$:

$$
\frac{\lambda'}{\lambda} = -\frac{z}{\sigma_z^2} + \frac{Q}{C\, \eta\, \sigma_\delta^2\, E/e}
\int_z^\infty \lambda(z')\, w(z' - z)\, dz'
$$

with the charge $Q$, the circumference $C$, the momentum compaction $\eta$ and the wake $w$ of one turn [V/C], positive where energy is lost. `collisions` is the factor
on Touschek rates that were calculated with a Gaussian bunch.

![Size of the bunch, Touschek lifetime and shape of the bunch against the current](img/bunch.png)

In the example, the ring of the tutorials at 1 GeV with an invented impedance, scattering doubles the emittance at 2 mA for each bunch, and
the Touschek lifetime is 16 min instead of the 4 min for the bunch without current. The wake adds 2 min.

- The Coulomb logarithm is known to some 10 %, and so are the growth rates. The default is that of SAD.
- Above the threshold of the microwave instability the energy spread grows as well. `bunch_shape` knows nothing about this.
- The scattering is calculated for a Gaussian bunch, not for the shape with the wake. Space charge, electron clouds and the other beam are not included.

## Impedance of the wall

The image current of the bunch flows in a thin layer of the wall, whose resistance takes energy from the beam. For a
beam on the axis of a round beam pipe, at the speed of light, `wall_impedance` gives the longitudinal impedance per length:

$$
\frac{Z_\parallel}{L} = \frac{Z_s}{2\pi b}, \qquad Z_s = (1 + i) \sqrt{\frac{\omega\mu}{2\sigma}}, \qquad
\delta = \sqrt{\frac{2}{\omega\mu\sigma}}
$$

with the inner radius $b$ [m], the conductivity $\sigma$ [S/m] and the permeability $\mu$ of the wall. $Z_s$ [Ω] is the
surface impedance and $\delta$ [m] the skin depth.

```python
from shinku.research.impedance import frequency_range, skin_depth, wall_impedance

z = wall_impedance(1e9, 0.020, 5.8e7)              # 1 GHz, copper: 0.0657 + 0.0657i ohm/m
low, high = frequency_range(0.020, 5.8e7, 2e-3)    # where this holds to 1 %, for a wall of 2 mm
```

![Impedance per length of round beam pipes of three metals against the frequency](img/impedance.png)

| 20 mm inner radius, 2 mm wall | Skin depth at 1 GHz | Re = Im at 1 GHz | Range for 1 % |
|---|---|---|---|
| copper, 5.8 × 10⁷ S/m | 2.09 µm | 0.0657 Ω/m | 55 kHz to 133 GHz |
| aluminium, 3.5 × 10⁷ S/m | 2.69 µm | 0.0845 Ω/m | 90 kHz to 113 GHz |
| stainless steel, 1.4 × 10⁶ S/m | 13.5 µm | 0.423 Ω/m | 2.3 MHz to 39 GHz |

- **Convention:** time goes as $e^{+i\omega t}$. For $e^{-i\omega t}$ take the complex conjugate, and the same for negative frequencies. The
  real part is positive: the beam loses energy.
- **Range:** below it, the skin depth is no longer small against the wall and the radius; above it, the field in the
  beam pipe changes the current in the wall. The function gives a value outside the range too, without a warning.
- At 0 the result is 0, so that integrals over the frequency can start there. This is not the resistance for a direct
  current.
- **Not included:** coatings, roughness, steps, gaps and other shapes than round. In good conductors at high frequencies the mean free
  path of the electrons matters as well (anomalous skin effect), and `frequency_range` does not know this: in copper at room
  temperature it is 0.04 µm, a tenth of the skin depth at 29 GHz.
- The power for a train of Gaussian bunches comes from `wall_loss_factor` and `bunch_heating` ([kiryu.md](kiryu.md)), which use the
  same impedance. They take the resistivity $1/\sigma$.

## Where Touschek particles go

`loss_map` tracks particles after a collision like the calculation of the lifetime, and asks SAD where and when each is
lost. Every particle stands for the rate of collisions that give such a change of momentum, so the sum over the map is the
inverse of the lifetime.

```python
from shinku.research.touschek import converge, lifetime_elasticity, loss_map

m = loss_map(track, beam, particles, places=40, kicks=40, highest=0.03)      # track: shinku.kagero.touschek.Tracking
m.lifetime, m.largest(5), m.first_turns(10)
r = lifetime_elasticity(optics, particles, low, high, e1=4e-9, e2=4e-11, sigma_z=6e-3, sigma_delta=7e-4)
```

![Effect of the momentum acceptance on the lifetime along the ring, and share of the losses at two collimators](img/losses.png)

| Vertical gap | Lifetime | Lost at the vertical jaws | at the horizontal jaws | Within 10 turns |
|---|---|---|---|---|
| ±5 mm | 3395 s | 90 % | 10 % | 23 % |
| ±3.5 mm | 3096 s | 92 % | 8 % | 30 % |
| ±2.5 mm | 2599 s | 94 % | 6 % | 40 % |

`lifetime_elasticity` tells how many percent of lifetime one percent of each quantity gives. Here it is 2.2 % for the momentum
acceptance of the whole ring, 1 % for the bunch length and 0.3 % for the vertical emittance. The left figure shows at which places a larger acceptance
would help.

`converge` repeats the tracking with more places and turns until the lifetime stays the same:

| Places | Turns | Lifetime | Change |
|---|---|---|---|
| 15 | 75 | 3618 ± 43 s | |
| 30 | 150 | 3182 ± 25 s | −12.1 % |
| 60 | 300 | 3078 ± 17 s | −3.2 % |
| 120 | 600 | 3070 ± 13 s | −0.3 % |

- The place is the element with the aperture that stops the particle: a jaw, or the entrance of a thick element, where the
  chamber is checked. It is not the point on the wall, and jaws do not scatter: particles that would go on
  from the edge of a jaw end there.
- The particles start on the closed orbit, with a change of momentum only. The map does not give the losses from the gas.
- `with_tracked_acceptance` hands the tracked acceptance to the losses by bremsstrahlung on the gas, for which Kagero takes the linear
  one.

## What one sensor sees

How does the temperature at a sensor depend on where the light falls? Instead of one calculation for every place, one more
solution of the same equations gives the answer for all of them (the adjoint method):

```python
from shinku.research.heat import temperature_sensitivity
from shinku.research.vacuum import chamber_sensitivity

r = temperature_sensitivity(model, (0.0505, 0.0005, 0.0085))      # a HeatModel and a point in it
r.power                     # K for one W in every cell
r.film["water"]             # K for one W/m²K more heat transfer
c = chamber_sensitivity(kiryu, gas, gauge)          # a Kiryu, molecules/s per patch, a view
c.by_gas, c.by_speed["near 0.4 m"]
```

![Sensor temperature against the place of the light, and effect of gas along a beam pipe on a gauge](img/derivatives.png)

Left: a mask with water below one half only. The curve comes from one solution, the points from new calculations with the light there. Right: gas
at different places of a beam pipe with two pumps, as a gauge in the middle sees it.

- The temperature is a sum over the heat, so `r.power` is exact for any heat. For the heat transfer, stickings and speeds
  the derivatives hold for small changes: 10 % more speed of one pump lowers the pressure by 4.25 %, not by the 4.55 % of the
  derivative.
- The derivatives can be multiplied: K per W times W per ampere is K per ampere. The change of a temperature in
  °C for `diagnose` comes from them directly.

## Less noise in dark places

Where only few reflected photons arrive, behind a mask or at a gauge port, most macro-photons are spent
elsewhere. `reflect_light(..., importance=...)` starts them more often on the direct rays that matter, with smaller
weights, so that all mean values stay what they were. `importance_from` finds these rays with a short run:

```python
from shinku.kosen.reflect import importance_from, reflect_light

pilot = reflect_light(hits, scene, surface, n_photons=20_000, seed=1000)
s = lambda q: scene.interpolate("sxy", q.object, q.triangle, q.u, q.v)[:, 0]
target = (s(pilot) > 22.11) & (s(pilot) < 22.30)
groups = np.digitize(s(hits), np.arange(4, 34, 0.25))           # one importance for every 0.25 m
w = importance_from(pilot, target, groups)
result = reflect_light(hits, scene, surface, n_photons=1_000_000, importance=w)
```

![Importance of the direct light against the place where it lands](img/importance.png)

For the shadow of the mask in the [tutorial](tutorials/reflections.md), one run of 10,000 macro-photons gives the power to
±1.2 W instead of ±1.9 W (spread of 64 runs), as 2.7 ± 0.7 times as many would; the means are
19.8 ± 0.1 W and 19.6 ± 0.2 W. (The example makes 8 runs of each, too few to know the spread well.) The time for each macro-photon is about the same.

- The noise grows in other places. Use a run without importance for these.
- Take another seed for the pilot than for the run.
- A pilot in which no light reaches the target cannot help; `floor` keeps following light that it missed.

## Checks

`tests/test_research.py`:

- `reconstruct`: known factors come back from any start; over 200 sets of noise, the scatter of the results is
  that given by `std` within 15 %.
- `sensitivity` against differences; `allocate`: equal benefit at all places that received speed, to 0.1 %, and less elsewhere.
- `critical_current` against the formula above, to 0.4 %. `equilibrium`: the equations are fulfilled to 10⁻⁶.
- `forecast` against numerical integrals of the yield, to 10⁻⁷, and against Kiryu's yield at high dose.
- `risk`: the interval holds the true probability in 95 ± 1 % of all cases (average over the probabilities, 5 and 30 sets).
- `diagnose`: without a cause the score has rms 1 and passes 2 in 2.3 % of the times.
- Importance: equal weights change nothing, to the last digit; unequal ones move no mean value.

`tests/test_research_beam.py`:

- `ibs_growth` against the integral of Bjorken and Mtingwa, to 10⁻⁶. `equilibrium_beam` against the intrabeam scattering of
  SAD (`INTRA`), for a ring in which the emittance more than doubles: emittance and energy spread within 1.5 % and 1 %.
- `bunch_shape` against the closed solutions for a resistance and an inductance.
- `loss_map`: the same particles are lost as in the calculation of the lifetime, the lifetimes agree within the steps of the
  momentum, and all losses are at the two pairs of jaws.
- All derivatives against differences of two calculations.

`tests/test_impedance.py`:

- `wall_impedance` against the field in the beam pipe and the metal with Bessel functions, with the finite wall: inside
  `frequency_range` the difference stays within the tolerance, for four pipes and three tolerances. The integral over a Gaussian bunch gives
  `wall_loss_factor`.
