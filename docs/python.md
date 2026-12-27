# From Python

Every input file of Shinku can be loaded, changed, run and plotted with the same few lines, in a
script or a notebook:

```python
import shinku

case = shinku.load("examples/run/ring.toml")
case["beam"]["current"] = 1.0           # [A]
r = case.run()

print(r.report())
r.plot("pressure")
r.write("ring_out")                     # the files that the command writes
```

| Input of | `case.kind` | Result of `case.run()` |
|---|---|---|
| `shinku run` ([run.md](run.md)) | `"run"` | `shinku.run.Run`: `light`, `direct`, `cases[0].orbit`, `cases[0].gauges` |
| `shinku run`, two rings | `"joined"` | `shinku.joined.Joined`: `rings["A"]`, each as above |
| `shinku-kagero` ([kagero.md](kagero.md)) | `"lifetime"` | `shinku.kagero.lifetime.Lifetime`: `lifetime`, `total`, `by("section")`, `regions()` |
| `shinku-kiryu` ([chambers.md](chambers.md)) | `"chamber"` | `shinku.kiryu.cli.ChamberResult`: `pressure`, `lines["axis"]` |

`load` finds out which one it is. The other commands have functions of their own, see the
[modules](api/index.md).

## The input

A `Case` is the dictionary of the input file, with all defaults filled in. Numbers are in SI units and
have the names of the file. `print(case)` shows it as TOML.

```python
case["pump"][0]["speed"]["H2"] = 0.2                     # change it in place
other = case.changed(beam={"current": 0.2})              # or a copy; the rest stays
case.check()                                             # names, ranges and files; no SAD
case.check("folder")                                     # with a 3D page of the wall
```

In `changed`, a list such as `pump` replaces the whole list, and `None` takes an entry out. A name that
does not exist, or a value out of range, raises `shinku.InputError`, which says where it is.

An input needs no file: `shinku.load({"lattice": {...}, ...}, folder=".")` takes a dictionary; `folder`
is where its relative paths start.

## The run

`case.run()` prints its steps; `progress=False` keeps it quiet. What did not change since the last run
is used again, also by copies made with `changed`:

- light, gas and pressure: the light, when only the gas, the pumps, the dose or the output changed;
- a lifetime: optics, aperture and tracking, when only the pressure or the beam changed. With
  `[tracking]`, a change of the beam repeats them.

`case.run("folder")` also writes the files, and uses light that an earlier run left in that folder.

## The result

All results have `report()`, `write(folder)`, `plots` (the names of the figures) and `plot(name)`. `plot`
returns the matplotlib axes, so that titles, limits and measured points can be added. `ax=` draws into
axes that exist:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 1, figsize=(8, 6))
r.plot("power", ax[0])
r.plot("pressure", ax[1])
ax[1].set_xlim(12, 18)
```

`plot("ring")` of a lifetime takes and returns three axes, `plot("optics")` of a lattice two. More
figures of the light, such as spectra, are in [post.md](post.md).

## The ring

```python
ring = shinku.Lattice("examples/toy_ring/toy_ring.sad", line="RING")
print(ring.report())                    # energy, tunes, emittances, ...
ring.plot("optics", s_range=(0, 48))    # beta functions and dispersion
ring.plot("orbit"), ring.plot("plan")   # closed orbit; the ring from above

ring.table                              # elements, closed orbit and geometry at every entrance
ring.optics.s, ring.optics.beta, ring.optics.dispersion, ring.optics.orbit
ring.tunes, ring.emittances
```

`Lattice(..., bend_ramps=True)` lets the light of every bend use the length of the fringe field given in the
lattice, also where the file switches the fringe off.

SAD runs when one of these is asked for, and only once for each. `case.lattice()` is the ring of an
input. `ring.table` is what the functions of [sources.md](sources.md) start from.

`ring.sizes()` gives the rms width and height of the beam at `ring.optics.s`, also for other
emittances: `ring.sizes(emit_y=10e-12)`.

## Light on a piece of wall

Without an input file, for a quick look or for settings that the file does not have:

```python
light = ring.light("ring.wall3d", (12, 18), current=0.5, upstream=20)   # direct light
print(light.report())                   # power, photons, where from
light.plot("power")                     # or "photons", "plan", "map", "magnets", "chamber", "3d"
light.deposits.between(14, 15).total()  # W and its statistical error, on a part of the wall
light.joints()                          # power on gaskets that stand out (post.md)

from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.reflect import Surface
copper = Surface(Reflectivity.from_layers(Layer("Cu", 8.96)), sigma=0.4e-6, corr=20e-6)
more = light.reflected(copper, n_photons=200_000)       # with reflections; the direct light is kept
```

The light starts from a beam of the equilibrium size; `size={"emit_y": 10e-12}` sets an emittance and
`size="none"` starts it on the closed orbit, which is faster. Other options go to `direct_light`
([direct.md](direct.md)), such as `h_res=5e-3` for fewer rays. `light.sources`, `light.scene`,
`light.hits` and `light.result` are there for the functions that take them.

## From the light to the lifetime

The pressure along the beam goes into the lifetime as it is, in the place of a file:

```python
r = shinku.load("examples/run/ring.toml").run()
t = shinku.load("examples/lifetime/ring.toml")
t["pressure"].append({"name": "bend", "file": r.cases[-1].orbit})
print(t.run().report())
```

For a ring of equal cells, compute one cell and add its length as `"period"`: the pressure is then
repeated around the ring. The example only shows the syntax, as the two examples have different rings. `examples/python/conditioning.py`
does it for one ring, from its optics to the lifetime at three beam doses.
