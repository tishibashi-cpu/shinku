---
myst:
  html_meta:
    description: "Shinku is an open-source particle accelerator vacuum simulation toolkit for synchrotron radiation, heat load, molecular flow, vacuum pressure, and beam lifetime."
---

# Shinku
Shinku (Japanese for "vacuum") simulates the vacuum system of particle accelerators: the synchrotron
radiation and the heat it leaves, the gas and the pressure, and the beam lifetime that follows. It
works directly from [SAD](https://github.com/KatsOide/SAD) lattices. The pressure of a vacuum
chamber can also be computed on its own, without an accelerator and without SAD.

| Component | Question it answers |
|---|---|
| **Kosen** ("ray") | Where does the synchrotron radiation land, directly and after reflections, and how hot does the wall get? |
| **Kiryu** ("rarefied flow") | How much gas does the wall release, and what is the pressure on the wall and along the beam? |
| **Kagero** ("mayfly") | How long does the beam live, and where is it lost? |
| **Hamon** ("ripples", new) | What impedance does the chamber have, and how much power do the bunches leave in it? So far for the resistance of uniform beam pipes. |

- **New here:** [Getting started](getting_started.md) installs Shinku and runs a first case: a
  chamber without SAD, or a piece of a ring with SAD ([which SAD, and how to build it](sad_build.md)).
- **Learning by example:** the [tutorials](tutorials/index.md) go from a small ring in SAD to its
  beam lifetime.
- **What is computed, and why:** [physics and methods](theory/index.md).
- **How to do one thing:** the user guide, by topic, in the menu.
- **Measured data:** [studies](research.md) of gauge readings, getters and beam losses.
- **Get it, cite it:** [PyPI](https://pypi.org/project/shinku-sim/),
  [source and changes](https://github.com/tishibashi-cpu/shinku),
  [DOI](https://doi.org/10.5281/zenodo.25700961).
- **Can it be trusted:** the [comparisons](results/index.md) with theory, SAD and synrad3d.

```{toctree}
:hidden:
:caption: Start

getting_started
sad_build
tutorials/index
theory/index
results/index
```

```{toctree}
:hidden:
:caption: "User guide: general"

python
run
geometry
sources
sadcheck
```

```{toctree}
:hidden:
:caption: "User guide: light and heat (Kosen)"

direct
reflection
photons
heat
post
```

```{toctree}
:hidden:
:caption: "User guide: gas and pressure (Kiryu)"

kiryu
chambers
textbook
gauges
factor
```

```{toctree}
:hidden:
:caption: "User guide: beam lifetime (Kagero)"

kagero
errors
```

```{toctree}
:hidden:
:caption: "User guide: impedance (Hamon)"

hamon
```

```{toctree}
:hidden:
:caption: "User guide: studies"

research
```

```{toctree}
:hidden:
:caption: Reference

api/index
plan
changelog
```
