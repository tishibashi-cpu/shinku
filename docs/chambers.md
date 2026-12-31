---
myst:
  html_meta:
    description: "Calculate molecular flow, vacuum pressure, conductance, and pumping speed in vacuum chambers using Shinku, independently of accelerator lattices."
---

# Pressure, conductance and pumping speed of any chamber

Kiryu also works without an accelerator: describe a chamber from simple parts or an STL
file, say where gas enters and where it is pumped, and get the pressure everywhere on the
wall and inside, in free molecular flow and steady state.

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
| `[[gas]]` | `tag`, or `center` and `radius`; `rate` [Pa m^3/(s m^2)] or `total` [Pa m^3/s] by gas; `name`; for a warm surface `energy` [kJ/mol] of desorption, `temperature` [K] and `reference` [K] of the rate (default: that of the model) |
| `[[line]]` | `name`, `from`, `to`, `n`: pressure along a straight line |
| `[[curve]]` | `name`, `points = [[x, y, z], ...]` or `file` (x, y, z in columns), `n` or `step`, `smooth`: pressure along straight pieces from point to point, or (`smooth = true`) a smooth curve through them |
| `[[conductance]]` | `from`, `to` (tags), `gases`, `n` molecules |
| `[[speed]]` | `at` (tag of an opening), `gases`, `n`: speed of all pumps seen from there |

A shape is a diameter, or `{rectangle = [w, h]}`, `{ellipse = [w, h]}`, `{racetrack = [w, h]}`,
`{polygon = [[x, y], ...]}` (seen from the origin). Parts that overlap become one volume: start
a branch inside the pipe it leaves. Every surface carries the name of its part as tag, end
faces the names given in `ends`.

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

## Conductance and effective speed

`shinku.kiryu.conductance`:

| Function | Gives |
|---|---|
| `aperture`, `tube` | formulas: thin opening; round tube of any length (Berman 1965) |
| `duct(shape)` | conductance times length of a long duct of any section |
| `conductance(chamber, inlet, outlet)` | any chamber between two of its surfaces, by following molecules |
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

## Example: an orifice, and why its edge is thin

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

## Limits

Free molecular flow (mean free path much longer than the chamber: below about 1e-3 Pa for
0.1 m to 1 m), steady state, diffuse re-emission, one temperature. No thin walls without
thickness, no perforated plates inside a chamber (use a port).
