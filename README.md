# Shinku

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25700961.svg)](https://doi.org/10.5281/zenodo.25700961)

Shinku (Japanese for "vacuum") is a vacuum-system simulation toolkit for particle
accelerators: synchrotron radiation and the heat it leaves, gas and pressure, and the beam
lifetime that follows. It works directly from
[SAD](https://github.com/KatsOide/SAD) lattices, without converting them to another
code's format. The pressure of a vacuum chamber can also be computed on its own, without
an accelerator and without SAD.

| Component | What it does | Documentation |
|---|---|---|
| **Kosen** ("ray") | Synchrotron radiation in 3D from the closed orbit with radiation: direct light by deterministic integration, reflections by Monte Carlo, photon flux, heat load and temperature, scan of flange joints | [sources](docs/sources.md), [direct light](docs/direct.md), [reflection](docs/reflection.md), [photon flux](docs/photons.md), [heat](docs/heat.md), [results](docs/post.md) |
| **Kiryu** ("rarefied flow") | Gas released by the light and by warm walls, pressure in molecular flow on the wall and along the beam; conductances and pumping speeds of any chamber; analysis of gauge readings | [pressure](docs/kiryu.md), [any chamber](docs/chambers.md), [gauges](docs/gauges.md), [gauges to the beam](docs/factor.md) |
| **Kagero** ("mayfly") | Beam lifetime from the residual gas and the Touschek effect, by place and gas; comparison with measured decays | [lifetime](docs/kagero.md), [magnet errors](docs/errors.md) |
| **Hamon** ("ripples", new) | Impedance of the chamber and the power that the bunches leave in it; so far the resistance of uniform beam pipes, tested against theory only | [impedance](docs/hamon.md) |
| `shinku.research` | Studies around a calculation (new): what gauges determine, where pumps and gauges help most, replaced chambers, ion-induced instability, spread over magnet errors, patterns in temperatures | [studies](docs/research.md) |
| `shinku.sad` | Runs SAD and reads its lattice, orbit, optics and geometry | [sources](docs/sources.md) |
| `shinku.sadcheck` | Checks the radiation of a SAD build against theory and patches its source | [sadcheck](docs/sadcheck.md) |

Walls come from cross-sections, synrad3d wall files, DXF drawings, STEP models or STL meshes
([geometry](docs/geometry.md)).

Documentation as a web site: <https://tishibashi-cpu.github.io/shinku/>. Questions and errors:
[issues](https://github.com/tishibashi-cpu/shinku/issues).

**Status:** the parts above work and are tested against theory, SAD and synrad3d
([benchmarks](docs/benchmarks.md)). Before version 1.0 interfaces may change between versions, see
[CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install "shinku-sim[plot]"        # then: import shinku
```

`[plot]` also installs matplotlib, for the figures; the calculations and tables work without it
(`pip install shinku-sim`). Other optional packages are added the same way, several at once as in
`"shinku-sim[plot,heat]"`:

| Extra | Adds | Needed for |
|---|---|---|
| `plot` | matplotlib | figures |
| `heat` | pyamg | faster solution of large temperature models |
| `cad` | ezdxf | cross-sections from DXF drawings |
| `step` | cadquery-ocp | chambers from STEP models |
| `parquet` | pyarrow | gauge readings in Parquet files |

The quotes keep the shell from reading the brackets as a pattern.

The name on PyPI is `shinku-sim`; the package `shinku` there is another project. Ready-built for Python
3.10 to 3.14 on Linux and on macOS 11 or later (Apple silicon), without a compiler. The examples below
are in the repository:

```bash
git clone https://github.com/tishibashi-cpu/shinku.git && cd shinku
```

SAD is needed for everything that starts from a lattice: [Building SAD](docs/sad_build.md) has the
commands for macOS and Linux. What works without it, building from the source and a first calculation: [Getting started](docs/getting_started.md). The
[tutorials](docs/tutorials/index.md) take one small ring from the lattice to the beam lifetime, and
[physics and methods](docs/theory/index.md) explains what is computed.

## First calculations

A small vacuum chamber, without SAD (about 20 s):

```bash
shinku-kiryu examples/chamber/chamber.toml -o chamber_out
```

From a lattice to the pressure, for one bend of an invented ring:

```bash
export SHINKU_SAD=/path/to/SAD/bin/gs
shinku-sadcheck                                      # does its radiation agree with theory?
shinku run examples/run/ring.toml -o ring_out        # light, gas, pressure
```

Both write tables, figures and a page that shows the chamber in 3D in any browser. The same from
Python, in a script or a notebook ([From Python](docs/python.md)):

```python
import shinku

case = shinku.load("examples/run/ring.toml")
case["beam"]["current"] = 1.0
r = case.run()
r.plot("pressure")
```

| Command | Purpose |
|---|---|
| `shinku run` | light, gas and pressure from one input file ([run](docs/run.md)) |
| `shinku-kiryu` | pressure in a chamber; `gauges`, `scrubbing`, `factor`, `convert` |
| `shinku-kagero` | beam lifetime |
| `shinku-errors` | random magnet errors for a given beta beat and vertical emittance |
| `shinku-joints` | direct light on the flange joints of a ring |
| `shinku-wallview` | shows and compares wall files |
| `shinku-sadcheck` | checks the radiation of a SAD build |

All x and y are those of the SAD lattice, where +y usually points down; see "Coordinates" in
[geometry](docs/geometry.md).

## Repository

```
python/shinku/      Python package
cpp/kosen/          C++17 core (BVH ray tracing, pybind11 module shinku._kosen)
examples/           small invented lattices and chambers, and both rings of SuperKEKB
tests/              Python tests
benchmarks/         comparison with theory, SAD and synrad3d
docs/               documentation; docs/plan.md: design and roadmap
```

Tests (those that need SAD are skipped without `SHINKU_SAD`):

```bash
cmake -S cpp -B build && cmake --build build && ctest --test-dir build
pip install -e ".[test]" && pytest
```

The documentation as a web site (needs Python 3.12):

```bash
pip install -e ".[plot]" -r docs/requirements.txt
sphinx-build -W docs docs/_build/html        # open docs/_build/html/index.html
```

## Citation

Please cite Shinku as given in [CITATION.cff](CITATION.cff) ("Cite this repository" on GitHub).

> T. Ishibashi, *Shinku: vacuum-system simulation for particle accelerators*, Zenodo,
> [doi:10.5281/zenodo.25700961](https://doi.org/10.5281/zenodo.25700961).

This DOI always leads to the newest version; each version also has its own on that page.

## License

BSD 3-Clause, see `LICENSE`. The patches in `python/shinku/sadcheck/patches` change SAD source code,
which is Copyright (c) KEK Accelerator Laboratory under its own BSD 3-Clause license
(`LICENSE.SAD` there). Shinku is not endorsed by KEK. Shinku contains no code from Bmad or synrad3d
(GPLv3); those programs are used only as external references for comparison.
