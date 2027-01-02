# One input file for light, gas and pressure

```bash
pip install "shinku-sim[plot]"
export SHINKU_SAD=/path/to/SAD/bin/gs
shinku run ring.toml --check        # names, ranges and files; draws the wall; no SAD needed
shinku run ring.toml                # results in the folder ring/ (or -o folder)
```

`shinku run` goes from the lattice to the pressure: closed orbit (SAD), direct and reflected light
on the wall (Kosen), gas from the light and from warm walls, pressure on the wall and along the
beam (Kiryu). The example `examples/run/ring.toml` is an invented ring and takes about a minute.

SI units: m, A, Pa, Pa m³/s; s, x and y as in the SAD lattice ([geometry.md](geometry.md), "Coordinates").
Unknown or misspelled entries are errors, never ignored. Paths start at the folder of the file.

## Entries

| Table | Entry | Default | Meaning |
|---|---|---|---|
| `title` | | | |
| `[lattice]` | `file` | needed | SAD lattice |
| | `line` | | the line to use: adds `FFS USE=line;`. A session at the end of the file, from `FFS USE=...` to `END;`, is then left out |
| | `radiation` | true | closed orbit with radiation (energy sawtooth) |
| | `bend_ramps` | false | `with_bend_ramps`: linear fringe for bends with F1 and FRINGE = 0 |
| `[beam]` | `current` | needed | [A] |
| | `bunches` | | needed for `heating` |
| | `direction` | "+s" | "-s": the beam runs against s |
| | `size` | "equilibrium" | "none", or `{ emit_x = ..., emit_y = ... }` in m |
| `[wall]` | `file` | needed | wall file ([geometry.md](geometry.md)) |
| | `range` | needed | [from, to] of the results; may start below 0 in a ring |
| | `upstream` | 50 | [m] more wall and magnets on the side the light comes from |
| | `precision` | | `{ n_theta, tol, tol_shape }` of `Wall3D.to_scene` |
| `[parts]` | `name` | | `{ s = [from, to], angle = [from, to], chamber = "main" }`: a piece of the wall |
| `[light]` | `method` | "auto" | or "montecarlo" |
| | `spacing` | 2e-3 | [m] of the light on the wall |
| | `e_min` | 10 | [eV]; photons below it are not counted |
| | `reflection` | true | |
| | `reflect_above` | 0 | [eV]; reflected photons below it are not followed ([reflection.md](reflection.md#an-energy-limit)), at most `e_min` |
| | `photons` | 1000000 | of the Monte Carlo of the reflections; direct light with `method = "montecarlo"` always takes 1000000 |
| | `seed` | 1 | of the reflections, of the direct light with "montecarlo", and of the [particle slices](direct.md) with "auto" |
| `[[surface]]` | `part` | all | later ones replace earlier ones |
| | `material`, `density` | | formula and g/cm³ (known for common ones) |
| | `layers` | [] | from the top: `["Cu2O", 3e-9]`, with the density as third value if needed |
| | `table` | | reflectivity table of synrad3d instead of a material |
| | `roughness`, `correlation` | 0, 1e-6 | [m] |
| | `model` | "kirchhoff" | or "facet" ([reflection.md](reflection.md)) |
| `[pressure]` | `cell` | needed | [m] along s, or `{ default = 0.1, part = 0.01 }`, see below |
| | `model` | "3d" | "1d": one pressure in each cell, for long pieces |
| | `angles`, `rays` | 16, 1024 | patches around, rays from each patch |
| | `temperature` | 293.15 | of the gas [K] |
| | `gases` | H2, CO, CO2, CH4 | |
| | `ends` | "closed" | nothing passes; "periodic" (only 1d): the range is a whole ring or cell |
| | `check` | false | the pressure once more with cells twice as long; the report shows the change |
| `[dose]` | `ampere_hours` | | one number, or a list for several results |
| | `width` | | [m] of the band on which the yields were measured (`psd` in [kiryu.md](kiryu.md)) |
| | `angles` | 90 | cells around the chamber for the photons per area, only with `width` |
| `[[desorption]]` | `part` | all | later ones replace earlier ones |
| | `yields` | needed | "aluminium", "copper", "gold", or `{ H2 = { eta0, alpha, dose0, floor } }` |
| | `factor` | 1 | times these yields, for a coating or another state of the surface |
| `[[gas]]` | `name`, `part` | all | gas without light; these add up |
| | `rate` or `total` | | `{ CO = 1e-9 }` in Pa m³/s per m², or for the whole part |
| | `energy`, `reference` | | [kJ/mol], and the temperature at which `rate` holds [K] |
| | `temperature` | | wall in K, or the name of a file with s [m] and K |
| | `heating` | | `{ loss_factor [V/C], resistance [K/W] }`: warmed by the bunches |
| `[[pump]]` | `name`, `part` | needed | |
| | `speed` or `sticking` | | `{ H2 = 0.1 }` effective at the wall in m³/s, or probability |
| | `gauge` | | `{ name, ratio = { H2 = 0.6 } }`: a gauge here, and its pressure / that at the wall |
| `[output]` | `folder` | name of the file | |
| | `step` | 0.05 | [m] of the tables |
| | `region` | | `{ "IP" = [-0.5, 0.5] }`: more rows in the report |
| | `gauge_factors` | | sensitivity relative to N2 |
| | `figures`, `wall3d`, `save_light`, `photon_list` | true, true, true, false | |

Parts: `angle` in degrees is seen from the reference orbit, 0 at +x and 90 at +y (which usually
points down), and runs from the first to the second value, so `[170, -170]` is the piece around -x.
`chamber` is "main" or the name of a side chamber of the wall file.

### A hot spot

A place that gets hot, by a bad contact or by light it was not made for, gives much gas that does
not go in proportion to the current. Give it a part and a `[[gas]]`:

```toml
[parts]
flange = { s = [18.1, 18.5] }

[[gas]]
name = "hot flange"
part = "flange"
rate = { H2 = 1e-9, CO = 5e-10 }    # at 293 K
energy = 90
temperature = 450
```

or `total = { CO = 1e-6 }` for a rate found from gauges. The report, `pumps.csv` and
`gauge_sources.csv` then show how much of the gas, and of each gauge, comes from there. The rates
of technical surfaces are known within a factor of ten or so, and the energy enters
exponentially: use such an entry to see how far the gas reaches, not to predict its amount.

### Cells

The pressure is the same all over a patch. A cell longer than the pipe is wide carries the gas along
too easily, and the pressure between the pumps comes out too low: in the example, with a pipe
25 mm high from the middle, by 9 % for cells of 0.1 m against 0.05 m, and by another 3 % against
0.03 m. A note in the report warns of it, and `check = true` shows how much it is. Where the pipe is narrow in one place only, give shorter
cells there: `cell = { default = 0.1, neck = 0.005 }` with `neck = { s = [...] }` in `[parts]`; where
several parts overlap, the shortest counts. The 1D model has no such error, but takes the pressure
as equal over the cross-section and the light from the same calculation.

### Doses and the width of the light

Without `width` the dose is that of the whole cell along s, as photons per metre of chamber. With it,
the photons per area count, and these must be resolved: they are counted in `[dose] angles` = 90
cells around the chamber, however few `[pressure] angles` there are. In cells wider than the band of
the light the dose comes out too low and the gas too high, easily by a factor of two.

## Two rings

Where two rings share a chamber, as at an interaction point, gas also leaves through the pipe of the
other ring, and the light of the other beam makes gas too. One ring alone then gives a wrong
pressure near the common chamber. A short file joins the inputs of both
(`examples/run/crossing/`, invented, about a minute):

```toml
title = "Interaction region"

[join]
crossing_angle = 0.08       # [rad]
common = 0.6                # [m]

[[ring]]
name = "A"                  # also the name of its folder in the results
file = "a.toml"             # an ordinary input; it still runs alone
s = 0.0                     # where the rings meet, in the s of this ring

[[ring]]
name = "B"
file = "b.toml"
s = 0.0
```

```bash
shinku run rings.toml
```

| Table | Entry | Default | Meaning |
|---|---|---|---|
| `[join]` | `crossing_angle` | needed | [rad] in the x-s plane, from +s of the first ring to +s of the second, positive towards +x of the first. If the two lattices run against each other it is near ±3.14 |
| | `common` | needed | [m] on both sides of the meeting point: there one chamber may reach into the other |
| | `margin` | 3e-4 | [m]: walls closer than this are the same wall |
| `[[ring]]` | `name`, `file`, `s` | needed | exactly two |
| `[output]` | `folder`, `figures` | name of the file, true | |

- **Walls.** Each ring has its own wall file. In the common part a wall counts only where it is not
  inside the chamber of the other ring, so either file may hold just its own pipe, or both may hold
  the whole common chamber seen from their own orbit. The reference orbits must be straight there
  and meet at the same height.
- **Light** is traced for each ring on its own wall. What lands on wall that is open to the other
  ring is put on the nearest real wall; the report says how much. If it is much, and the place
  matters, give both files the whole common chamber.
- **Pressure.** `gases`, `temperature`, `angles`, `rays` and `seed` must be the same in both files, and
  `model` "3d". `cell` may differ; where the two ranges of s overlap, the shorter one holds for both.
- **Doses.** Each ring has its own `ampere_hours`; the first values belong together, then the second
  ones. A place that both beams light gets the dose of both only if it is the same patch: where
  both files hold the same wall, each counts its own light, and the dose there is somewhat low.

Each ring gets a folder with the results of its light, its orbit, gauges and wall. Gas and pumps are
those of the whole, with the ring in front ("A: ion pump"); "A: light on the wall of B" is gas that
the light of A makes there. `report.txt` and `pressure.png` in the folder above hold both rings.
From Python: `shinku.load("rings.toml").run()`, with `.rings["A"]` a result as below ([python.md](python.md)).

## Results

```
ring/
  report.txt            power, gas, pumped gas, mean pressures, gauges, notes
  input.toml            the input with all defaults written out; it runs as it is
  light/   along_s.csv  wall_map.csv  by_magnet.csv  light.npz
  pressure/orbit.csv    along the beam: each gas, total, as N2
           wall.csv     each patch: photons, gas, pressures
           pumps.csv  gauges.csv
           gauge_sources.csv   which wall each gauge sees
  figures/              PNG
  light.html  pressure.html   the wall in 3D, to turn and to read values (one file, offline)
  wall.vtk              the same for ParaView
```

With several doses the pressure files end in `_100Ah` and so on. `light.npz` holds the light: if
nothing that it depends on has changed, the next run into the same folder starts from it, so that
yields, pumps and doses can be varied quickly. SAD is still asked for the orbit and the beam: if another
build gives other numbers, the light is traced again. `report.txt` names the versions of Shinku and SAD that computed
the light, and the seed. The file can be large.

3D pages and tables contain the shape of the chamber.

From Python ([python.md](python.md)): `r = shinku.load("ring.toml").run()`; `r.light` is a `Deposits`
([post.md](post.md)), `r.cases[0].orbit` a `Profile` ([kiryu.md](kiryu.md)). `r.write(folder)` writes
the files.

Not in the input file yet: walls from CAD, temperatures of the wall from the light, the time to pump
down, pumps that saturate.
