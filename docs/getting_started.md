---
myst:
  html_meta:
    description: "Install Shinku, an open-source particle accelerator vacuum simulation toolkit, and run your first simulation using the shinku-sim Python package."
---

# Getting started

## Install

```bash
python3 -m venv venv && . venv/bin/activate
pip install "shinku-sim[plot]"
```

The name on PyPI is `shinku-sim`, in Python it is `import shinku`; the package `shinku` on PyPI is another
project. Ready-built for Python 3.10 to 3.14 on Linux (x86-64 and ARM) and on macOS 11 or later (Apple
silicon). The examples are in the repository:

```bash
git clone https://github.com/tishibashi-cpu/shinku.git && cd shinku
```

### From the source

For the newest state of the repository, or another system: a C++17 compiler is needed, `g++` on Linux or
Apple's command line tools on macOS (`xcode-select --install`). Windows has not been tested
(a way to try: [WSL](sad_build.md#windows)). In the cloned folder:

```bash
pip install ".[plot]"
```

The light is traced on all processors; the environment variable `OMP_NUM_THREADS` sets another number.

### Optional packages

numpy, scipy and periodictable (scattering factors of the elements) are always installed. More:

| Extra | Adds | Needed for |
|---|---|---|
| `plot` or `kiryu` | matplotlib | figures |
| `heat` | pyamg | faster solution of large temperature models |
| `cad` | ezdxf | cross-sections from DXF drawings |
| `step` | cadquery-ocp | chambers from STEP models |
| `parquet` | pyarrow | gauge readings in Parquet files |
| `test` | pytest and what the tests use | running the tests |

Several at once: `pip install "shinku-sim[plot,heat,cad]"`.

## Without SAD: the pressure in a chamber

```bash
shinku-kiryu examples/chamber/chamber.toml -o chamber_out
```

takes about 20 s and prints, for each gas, the pressure on the wall and what every source gives and
every pump takes:

```
gas     wall pressure [Pa]: lowest        mean     highest
H2                       1.739e-09   2.102e-09   2.191e-09
H2O                      3.129e-08   5.690e-08   6.398e-08
N2                       2.737e-09   5.535e-09   6.983e-09
total                    3.576e-08   6.453e-08   7.222e-08
```

Open `chamber_out/wall.html` in a browser to turn and cut the chamber. To describe your own chamber,
start from a copy of `chamber.toml`; all entries are in [chambers.md](chambers.md).

Also without SAD: the analysis of gauge readings (`shinku-kiryu gauges`, `scrubbing`, `factor`),
units (`shinku-kiryu convert 5e-9 mbar`), the wall viewer
(`shinku-wallview examples/run/ring.wall3d`), reading and building walls, temperatures for a given
heat load (`examples/heat/beam_pipe.py`), and `shinku run FILE --check`.

## With SAD: from a lattice to the pressure

SAD is needed for everything that starts from a lattice: the light, `shinku run`, `shinku-kagero`,
`shinku-errors` and `shinku-joints`. Its home is [KatsOide/SAD](https://github.com/KatsOide/SAD). The version that
Shinku is tested with (0.1.3 and later) is in a fork by the author of Shinku, under the tag
[shinku-0.1.3](https://github.com/tishibashi-cpu/SAD/releases/tag/shinku-0.1.3):

```bash
git clone --branch shinku-0.1.3 https://github.com/tishibashi-cpu/SAD.git
```

It is SAD of February 2026 with a few corrections, among them those for the two cases of `shinku-sadcheck` (the authors of SAD
have not confirmed the one for `tbende_exit_ramp`; see [sadcheck.md](sadcheck.md)).
The author of Shinku may not be able to answer questions about SAD itself.

[Building SAD](sad_build.md) has the commands for macOS and Linux, from the tools to a first calculation. With SAD
built, say where it is:

```bash
export SHINKU_SAD=/path/to/SAD/bin/gs
shinku-sadcheck
```

`shinku-sadcheck` compares the radiation of this SAD with theory in two cases; [sadcheck.md](sadcheck.md)
explains them, what they change in Shinku, and which patches there are. Then:

```bash
shinku run examples/run/ring.toml --check       # reads the input, draws the wall
shinku run examples/run/ring.toml -o ring_out   # about a minute
```

This traces the light of a bend of an invented ring, with reflections, and computes the gas and the
pressure on the wall and along the beam. The input file is explained in [run.md](run.md).

The example leaves the side chamber open at both ends, s = 12.6 m and 15.4 m, and says so in warnings. A note at the
end tells that from some points only 99.9 % of the directions end on a wall, so the pressure there comes out too
low. This percentage describes the geometry; it is no limit for the error of the pressure. In your own wall, close
openings that are not meant.

For the beam lifetime of an invented ring:

```bash
shinku-kagero examples/lifetime/ring.toml -o lifetime_out
```

## Again without SAD: saved answers

Shinku asks SAD for the closed orbit, the optics, the size of the beam, tracked particles, and tunes. With

```bash
export SHINKU_SAD_SAVED=/path/to/a/folder
```

every answer is kept in this folder, and the same question later gets it from there. A calculation that ran once then
runs again without SAD, also on another computer that has a copy of the folder. This holds for all commands and for Python.
Light and pressure of the same lattice then also need no SAD with another wall, current, emittance, surface or pump, because they do
not change what Shinku asks.

- A new question needs SAD: another lattice (a changed comment is enough), other magnet errors, `radiation`, `step` or
  `bend_ramps`; for the lifetime also other places of wall sections or collimators, and for tracking another
  aperture or bunch. Without SAD, the error message says that the folder has no answer.
- Another version of Shinku may ask differently. For calculations that must run again in some years, keep
  the version of Shinku together with the folder.
- After changing to another build of SAD, use a new folder: a saved answer is used even if this SAD would
  give another one. Failed runs are not saved.
- `shinku-sadcheck` ignores `SHINKU_SAD_SAVED`. It has its own memory of results for each SAD executable; `shinku-sadcheck
  --no-cache` repeats both checks.
- Each file (JSON, compressed with gzip) holds the complete script with the lattice, what SAD printed, and the files it wrote. Treat the folder
  as confidential if the lattice is.

## In Python

```python
import shinku

r = shinku.load("examples/chamber/chamber.toml").run()
print(r.report())
r.plot("wall")
```

The same for the other input files; [python.md](python.md) shows how to change the input, use the
results and look at the optics of a ring.

## Where to go next

- One ring from the lattice to the lifetime, with estimates by hand: the [tutorials](tutorials/index.md).
- What is computed, and why: [physics and methods](theory/index.md).
- Your own wall: [geometry.md](geometry.md). Read "Coordinates" first: in SAD lattices +y usually
  points down.
- The light alone, in Python: [sources.md](sources.md), [direct.md](direct.md),
  [reflection.md](reflection.md); the temperature: [heat.md](heat.md).
- How well it agrees with theory and other programs: [benchmarks.md](benchmarks.md).
