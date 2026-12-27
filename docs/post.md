# Looking at the results: tables, figures, joints

`shinku.kosen.post` turns the light of `direct_light` or `reflect_light` into
numbers, `shinku.kosen.plots` into figures (matplotlib, `pip install
shinku[plot]`), and `shinku.kosen.joints` lists the flange joints that are hit by
direct light. All x, y and s are those of the lattice ([geometry.md](geometry.md),
"Coordinates"). A complete example with an invented ring:
`examples/plots/ring_plots.py`.

## Light on the wall

`Lattice.light` does all of this in one call ([python.md](python.md)). Step by step:

```python
from shinku.kosen.post import deposits, energy_spectrum, write_table

d = deposits(result, scene, sources, table)      # kind="absorbed"
d.total()                                        # W and its statistical error
part = d.between(7.7, 8.1)                       # from s to s; or any mask, d[d.x > 0]
s, power, error = part.profile(edges)            # W/m along the chamber
part.around(edges_deg)                           # W/deg around the chamber
```

`kind` chooses the light: `"direct"` (as it arrives, before any reflection),
`"first"` (what the wall absorbs of it), `"reflected"` (absorbed after at least
one reflection), `"absorbed"` (both) or `"arriving"` (what arrives, counted at every
hit). `e_min` counts only photons above an energy, and `weight="photons"` in the methods
gives photon rates instead of power ([photons.md](photons.md)). The arrays are s, x, y, power, photons,
the number of reflections (`order`) and the source of each entry.

## Where the light comes from

```python
for row in part.by_element("name"):              # strongest first
    print(row.name, row.power, row.photons, row.mean_energy)
write_table("origins.csv", part.by_element("element"))
part.matrix({"mask": (7.7, 8.1), "taper": (10, 10.5)}, by="field")
```

`by` is `"element"` (each element), `"name"` (elements of one name in SAD
together), `"type"` (BEND, QUAD, ...) or `"field"` (bends, their fringe ramps,
quadrupoles, solenoid ramps, ...). Reflected light keeps its first source.

## Energy spectra

`energy_spectrum(result, kind)` gives power and photon rate per energy bin, for
all the light or a part of the wall (`where`). Direct light has the exact spectrum
of every ray; light after a reflection is a Monte Carlo sample. The kind
`"leaving"` is the light that the wall sends on at the first hits.

## Figures

| Function | Shows |
|---|---|
| `plot_profile` | power per metre along the chamber, several cases |
| `plot_radii` | distance to the wall on the four sides |
| `plot_unrolled` | power density on the unrolled wall |
| `plot_around`, `plot_across`, `plot_face` | light around, across and on a face (step, mask, gasket) |
| `plot_reflectivity` | reflectivity against the photon energy at several angles |
| `plot_spectrum` | power or photons per decade, or per 0.1% bandwidth |
| `plot_origins`, `plot_source_map` | elements that emit the light; landing against emission |
| `plot_plan` | orbit, wall, magnets and rays seen from above or from the side |
| `plot_outline` | inside of the chamber from above or from the side |
| `plot_3d` | the chamber with samples of the light; `rings=wall`: the cross sections of the wall file |
| `plot_joints` | power on every flange joint along the ring, ranked |
| `plot_temperature`, `plot_temperature_lines` | results of `shinku.kosen.heat` |

Each draws into `ax` if given and returns the axes. `z` maps s to another
coordinate (for example the distance from an interaction point), `up="-y"` puts
the real top at the top. `new_axes()` and `style(ax, "x [mm]", "y [mm]")` give figures of your own the
same look, and `mark_bends(ax, table)` shades the bends in them. `plot_profile` takes several cases, and draws the
statistical errors as bands.

## Joints between flanges

A gasket that stands out from the wall by a fraction of a millimetre catches the
light of a much longer piece of wall: h / tan(angle). The scan lists all joints by
this power:

```bash
shinku-joints ring.sad ring.wall3d joints.csv --use RING --current 1.0 -o found.csv
```

or `scan_joints(sources, table, scene, joints, beam=beam)` and `joint_report`.
For every joint: the power on a flush gasket and on gaskets that stand out (0.1,
0.3 and 0.5 mm by default), W/m on the wall, the angle and side of the light, and
the element that emits it.

**Where the joints are.** A wall file holds the shape of the chamber, not its
joints: a joint inside a uniform pipe leaves no trace. They are taken from

1. a CSV file with columns s, name, tolerance, note [m];
2. `! joint = s, "name"` comments in the wall file (`WallBuilder.joint` writes
   them; synrad3d ignores them);
3. the names of its sections, if they match `--names`.

The scan has two steps: rays 4 mm apart for the whole ring, then the 30 strongest
joints (`refine`) again with rays 0.5 mm apart, from the parts of the orbit whose light passes near
them. The first step alone has few rays on each gasket, and its powers scatter by some 20 %.

If a position is only known within a tolerance, the worst place within it counts.

**Wigglers.** Their light lands under a fraction of a milliradian, so a gasket that
stands out by 0.5 mm has a shadow of metres. Rays that land more than 0.3 m behind
a joint are therefore judged by their distance from the wall in the cross-section
at the joint; `reach` (10 m) sets how far behind the joint they may land. Many
poles light the same place, so few rays per slice are enough: `max_sub` (128) sets
the time there. On a real wiggler section, the default gave 4 to 13% more
power on a gasket that stands out by a fraction of a mm than about eight times as many rays. The power on a flush gasket there is much smaller and only
known within a factor of about two.

**Limits.** The gasket is not part of the wall: the scan adds the light that
lands in the shadow such a gasket would have, for each joint as if it were the only
one that stands out. This agrees within 2% with a gasket
built into the wall in the tests, and within about 15% with a detailed calculation
on a real chamber, where most of the difference comes from the coarse rays of the
scan. It is meant for finding and ranking; follow up the strongest joints with
`builder.inset` and [heat.md](heat.md). Reflected light is not included. For a whole
ring build the scene with `to_scene(table, n_theta=120, tol=3e-5, tol_shape=1e-3)`
to save memory.
