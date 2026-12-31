---
myst:
  html_meta:
    description: "Calculate molecular flow, vacuum pressure, conductance, and pumping speed in vacuum chambers using Shinku, independently of accelerator lattices."
---

# Pressure, conductance and pumping speed of any chamber

Kiryu also works without an accelerator: describe a chamber from simple parts or an STL
file, say where gas enters and where it is pumped, and get the pressure everywhere on the
wall and inside, in free molecular flow, in the steady state or against time.

```bash
pip install "shinku-sim[plot]"
shinku-kiryu examples/chamber/chamber.toml -o out
```

`out/` then holds `report.txt` (pressures; what each source gives and each pump takes),
a CSV file and a figure for every line and curve, `wall.vtk` for ParaView, and `wall.html`: the
chamber in 3D, coloured by pressure, in any browser and without a network (turn, zoom, cut,
choose the gas and the unit, point at the wall for the numbers).

## The input file

TOML. `length_unit` is `m`, `cm` or `mm`, `speed_unit` is `m3/s` or `l/s`. Gas is in SI units.
Unknown entries are errors.

| Section | Entries |
|---|---|
| `[model]` | `size` of the cells, `rays` per cell (1024), `temperature` [K] (293.15), `n_arc` corners of a circle (48), `seed` |
| `[[part]]` | `name`, `kind`: `pipe` (default), `box`, `bend`, `stl`; `solid = true` for an obstacle |
| - pipe | `shape`, `length`, `start`, `direction`, `up`, `to` (shape at the end), `after` (joined to the end of a part), `ends` (tags of the two end faces) |
| - box | `size`, `center` |
| - bend | `shape`, `radius`, `angle` [deg], `toward`, and `start`, `direction` or `after`, `ends` |
| - stl | `file`, `scale` to metres (default: `length_unit`). Closed surface, normals outwards |
| `[[mark]]` | `tag`, `center`, `size` (a radius or three sides), `of`: gives part of a surface its own tag |
| `[[pump]]` | `tag`, or `center` and `radius`; `speed = {N2 = 300}` or `sticking = {N2 = 0.01}`; `name` |
| `[[gas]]` | `tag`, or `center` and `radius`; `rate` [Pa m^3/(s m^2)] or `total` [Pa m^3/s] by gas; `name`; for a warm surface `energy` [kJ/mol] of desorption, `temperature` [K] and `reference` [K] of the rate (default: that of the model); `decay` for `[pump_down]`, see below |
| `[[adsorption]]` | `tag`, `gas` (H2O), `coverage` at the start (1), `energy = [65, 125]` [kJ/mol], `density` [1/m²], `sticking`: molecules that stick and are freed again, with `[pump_down]` |
| `[pump_down]` | `until` [s], `from` [s], `per_decade` (10), `start = {N2 = 0.01}` [Pa], `off = ["name of a pump"]`, `bake = {temperature = 423, start = 36000, duration = 86400, ramp = 7200, tags = ["main"]}` [K, s]: pressure against time instead of the steady state |
| `[[line]]` | `name`, `from`, `to`, `n`: pressure along a straight line |
| `[[curve]]` | `name`, `points = [[x, y, z], ...]` or `file` (x, y, z in columns), `n` or `step`, `smooth`: pressure along straight pieces from point to point, or (`smooth = true`) a smooth curve through them |
| `[wall_temperature]` | `tag = K` for every surface that is colder or warmer than `temperature` in `[model]`, for example `shield = 77` |
| `[[conductance]]` | `from`, `to` (tags), `gases`, `n` molecules |
| `[[speed]]` | `at` (tag of an opening), `gases`, `n`: speed of all pumps seen from there |

A shape is a diameter, or `{rectangle = [w, h]}`, `{ellipse = [w, h]}`, `{racetrack = [w, h]}`,
`{polygon = [[x, y], ...]}` (seen from the origin). Parts that overlap become one volume: start
a branch inside the pipe it leaves. Where walls of two parts lie on each other in the same plane, for example the ends of
two boxes of the same length, they count once, with the tag of an end or a mark if one has it, otherwise as a
wall of the part named first. An obstacle may stand on a wall; there is no gas below it.

Every surface carries the name of its part as tag, end faces the names given in `ends`.

## Units

Pressures are in Pa everywhere (reports, CSV, figures, the 3D page); other units only if
asked for, by `unit="mbar"` in the figures or the menu of the 3D page. To convert:

```bash
shinku-kiryu convert 5e-9 mbar                  # 5e-07 Pa: SI is the default
shinku-kiryu convert 5e-7 Pa Torr
shinku-kiryu convert 1e-12 "mbar l/(s cm2)"     # 1e-09 Pa m3/(s m2)
```

In Python `shinku.kiryu.units.convert(5e-9, "mbar")`, also for arrays. Pressures (Pa, mbar,
Torr, atm, molecules/cm3 ...), pumping speeds (m3/s, l/s, m3/h, cfm ...), gas flows (Pa m3/s,
mbar l/s, Torr l/s, sccm, molecules/s) and outgassing per area.

## In Python

`shinku.load("chamber.toml").run()` calculates an input file ([python.md](python.md)). Without a file:

```python
from shinku.kiryu.chamber import Chamber, rectangle
from shinku.kiryu.model import Model
from shinku.kiryu.profile import curve

ch = Chamber()
ch.pipe("main", 0.10, 0.40, ends=("leak", "main"))
ch.pipe("port", 0.06, 0.20, start=(0, 0, 0.2), direction=(1, 0, 0), ends=(None, "pump"))

m = Model(ch, size=0.0125)
m.pump("turbo", "pump", speed={"N2": 0.05, "H2": 0.05})
m.outgassing({"main": {"H2": 1e-8}}).leak("valve", {"N2": 1e-8}, tag="leak")
r = m.solve()
print(r.report())
axis = r.along((0, 0, 0.01), (0, 0, 0.39))      # {"s", "H2", "N2", "total"}
c = r.on_curve(curve([(0, 0, 0.01), (0, 0, 0.2), (0.19, 0, 0.2)], step=0.01))
c.pressure["H2"], c.total, c.density["H2"], c.average()     # [Pa], [1/m^3]
c.write_csv("to_the_pump.csv")
r.write_html("wall.html")
r.write_vtk("wall.vtk")
```

A curve is given by points (straight pieces, or `smooth=True`) or by a function of a number
from 0 to 1 that returns a point; it may be closed. `on_curve` also takes any points (n, 3).

Figures (`shinku.kiryu.plots`): `plot_pressure`, `plot_wall` (3D), `plot_balance`,
`plot_speeds`, and `plot_wall_map` for long chambers.

## Walls at different temperatures

`m.wall_temperature({"shield": 77, "bore": 4.5})` gives surfaces, by their tags, a temperature of their own. Molecules leave a surface
with its temperature. The balance counts molecules and stays the same; pressures and densities follow from the temperatures:

- `r.wall()` is the pressure of a gas at the temperature of each cell, `r.at` and `r.on_curve` add up what comes from all
  directions. `r.density_at(points)` and `r.on_curve(c).density` give molecules per volume, which is what scatters a beam.
- `r["H2"].gauge_pressure(293.15)` is the reading of a gauge at that temperature joined to the wall by a small opening, for every cell.
- Speeds of pumps and gas loads in Pa m³/s refer to the `temperature` of the model, whatever the surface. How much a cold
  surface pumps is not calculated: give its `sticking`.

## Pumping down, and other changes in time

`pump_down` follows the pressure in time: the gas of the volume, gas loads that fall, the rise with closed pumps.

```python
from shinku.kiryu.gas import Diffusion, PowerLaw
from shinku.kiryu.pumpdown import pump_down

m.outgassing({"main": {"H2O": 5e-6}}, name="water", law=PowerLaw(1.0))       # rate one hour after the start
m.outgassing({"main": {"H2": 1e-7}}, name="hydrogen", law=Diffusion(1e-3, 5e-16))
h = pump_down(m, np.geomspace(0.01, 1e6, 100), start={"N2": 0.01})           # times [s], first pressure [Pa]
h.mean()["total"], h.at((0, 0, 0.2))["H2O"]     # [Pa] for every time: on the wall, at points inside
h.state(3600).report()                          # everything at one time, as from m.solve()
rise = pump_down(m, 1e6 + np.array([1, 10, 100]), start=h, off="turbo")      # goes on from there, pump closed
```

- **Laws** are factors on the rate against the time. `PowerLaw(power)` is $(t/1\,\mathrm{h})^{-\text{power}}$, with a power near 1 usual for
  water from metal that was not baked. `Diffusion(thickness, diffusivity)` is gas dissolved in the wall, such as hydrogen in steel: first
  $t^{-1/2}$, then exponential. `at` changes the time of the given rate. Before `hold` (60 s) both stay constant. Any function
  of the time [s] will do. Without a law the load is constant.
- In the input file: `decay = {power = 1}` or `decay = {thickness = 1, diffusivity = 5e-16}` in `[[gas]]` (thickness in the length unit of the file,
  diffusivity in m²/s), with `at` and `hold` [s]. The folder then has `history.csv` and a figure; the other results are those of
  the last time.
- **What is calculated:** the balance of every cell with the gas that is on its way between the walls, so that long tubes take the time
  they need to empty. Changes within a single flight across the chamber (milliseconds) are not resolved.
- **Going on from an earlier result:** `start=h` takes the last state of `h`, with what is then on the wall, and keeps its clock: the
  new times are later than the last one of `h`. The pumps may be closed or open in between.
- **What is not:** the first part of a real pump-down, above about 1e-3 Pa, is not molecular.

### Water on the wall, and baking it out

Instead of giving the load of water as a law, let it stick to the wall and come off again:

```python
from shinku.kiryu.gas import Adsorption, Diffusion, bake

heat = bake(423.15, start=36000, duration=86400)            # 150 °C for a day, from 10 h on, ramps of 2 h
m.adsorption("main", {"H2O": Adsorption()})                 # full at the start
steel = dict(thickness=1e-3, diffusivity=1.4e-16, energy=48.2e3, age=3.2e7)
m.outgassing({"main": {"H2": 7e-9}}, law=Diffusion(**steel, temperature=heat))
h = pump_down(m, np.geomspace(60, 1e6, 100), temperature=heat)     # or temperature={"main": heat}
h.on_wall("H2O")                                            # molecules per m² for every time
```

- **Model:** places for the molecules with binding energies spread evenly from 65 to 125 kJ/mol. Molecules that hit a free place stick with the
  probability `sticking`, and those bound with the energy $E$ leave at the rate $\nu\,e^{-E/RT}$ with $\nu$ = 10¹³ /s. In equilibrium this is the isotherm
  of Temkin, which P. A. Redhead used for the pump-down of water (J. Vac. Sci. Technol. A 13, 467 (1995)). The load falls as $1/t$ by itself, and
  molecules go from a warm part to a cold one.
- **Numbers:** the default density gives the 3e-7 Pa m³/(s m²) that P. Chiggiato ([arXiv:2006.07124](https://arxiv.org/abs/2006.07124)) lists for
  stainless steel after 10 h at room temperature. While the load falls as $1/t$ it is proportional to `density` over the width of the energy range and depends little on `sticking`, which
  is assumed. Other surfaces need their own measurement.
- **Hydrogen** in the metal is `Diffusion` with an activation `energy`; the bakeout is given to the law as well. In the input file `decay` with `energy` [kJ/mol]
  and `age` [s] takes the temperature from `bake`.

## Conductance and effective speed

`shinku.kiryu.conductance`:

| Function | Gives |
|---|---|
| `aperture`, `tube` | formulas: thin opening; round tube of any length (Berman 1965) |
| `duct(shape)` | conductance times length of a long duct of any section |
| `conductance(chamber, inlet, outlet)` | any chamber between two of its surfaces, by following molecules |
| `beam(chamber, inlet, outlet)` | directions of the molecules that leave: `intensity()` by angle, `share(angle)` |
| `tube_intensity(angle, length, diameter)` | the same behind a round tube, by formula (Clausing 1930) |
| `speed_at(chamber, opening, pumps, speeds)` | speed of the pumps as seen from an opening |
| `series`, `effective_speed` | $1/S = 1/S_0 + 1/C_1 + \dots$, an estimate |

How an effective speed is computed: molecules enter the opening with the cosine distribution
and are followed from wall to wall until a pump takes them or they return through the opening.
With the part $W$ that is pumped, $S = A\, \frac{v}{4}\, W$, where $A$ is the area of the opening and $v$ the mean speed of the gas. $S$ therefore
refers to the pressure of the gas that arrives at the
opening. Ports with slotted screens and getter strips: "Ports" in [kiryu.md](kiryu.md).

A pump given by `speed` on a surface takes the part $S / (A v / 4)$ of what arrives; it cannot
exceed 1. Catalogue speeds are measured in a test dome and include its geometry, so close to a
strong pump results carry the uncertainty of what the catalogue speed means.

`shinku.kiryu.line.Line` solves long lines in one dimension from `duct`, in milliseconds.

Examples from the textbook, from the orifice to pumping a vessel down, are in [textbook.md](textbook.md).

## Accuracy

- Cells: a quarter of the radius of the pipes for about 1%. Repeat with half the size.
- Rays: areas and pressures of single cells scatter by a few percent with 1024 rays; averages
  much less. The balance of the gas is exact.
- A round pipe is a polygon with `n_arc` corners on the circle: 0.3% less area with 48.

## Validation

- `tube` against R. J. Cole (1977); `conductance` of a tube against `tube`; both directions of a
  pipe with a change of section agree (reciprocity), within the statistics.
- `duct`: circle and square against the closed forms, 0.3%.
- A pipe with a branch, a pump on the branch and a weaker one at the end, against 300,000
  molecules followed in two exact cylinders by a separate program: share of the branch 0.603
  against 0.599 +- 0.001, pressure at five points within 0.4%, with cells of a quarter of the
  radius of the pipe.
- Without a pump the pressure is the same everywhere, also around an obstacle.
- Two vessels at 293 K and 77 K without flow between them: pressures in the ratio of the square roots of the temperatures.
- Directions behind tubes of 0.5 to 10 diameters against the formula of Clausing.
- Pumping down: a tube of 10 diameters, closed at one end, against 150,000 molecules followed in time by a separate program: gas left after 2 to
  24 ms (64% to 2%) within 1% of the gas left at the start, and at the end within the statistics (2%), with cells of a quarter of the radius. With
  closed pumps the pressure rises as gas load over volume within 0.5%.
- Water on the wall: a vessel with a slow pump, with and without a bakeout, against the equations of an even gas solved by a separate program: within 0.2%
  over seven decades of time, and within 1% during the bakeout until the water is gone.

## Limits

Free molecular flow (mean free path much longer than the chamber: below about 1e-3 Pa for
0.1 m to 1 m), diffuse re-emission. No thin walls without
thickness, no perforated plates inside a chamber (use a port).
