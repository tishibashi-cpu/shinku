# Design and roadmap

## Design

- **SAD lattices as they are.** SAD computes the closed orbit with radiation, the optics and the
  equilibrium beam; Shinku runs it with small scripts and reads the results from files. SAD itself
  is not changed; only `shinku-sadcheck --fix`, when asked to, patches its source.
- **C++17 core, Python around it.** Rays are traced in C++ (`cpp/kosen`, bounding-volume hierarchy,
  threads). Data are kept as structures of arrays, so that a GPU version stays possible.
- **Deterministic where possible.** The first hit of the light is integrated; only light after a reflection is
  Monte Carlo. Where the size of the beam matters as much as the opening of the light, the first hit is
  averaged over quasi-random particles, which depend on the seed ([direct.md](direct.md)).
- **Physics from the literature.** Models are written from papers and manuals. No code from
  Bmad or synrad3d (GPLv3) is used.
- **Small invented examples.** Tests and most examples use small invented lattices and chambers. The one
  real machine among the examples is [SuperKEKB](results/superkekb.md). Where other pages mention a
  real ring, they give relative agreement only.

```
SAD: lattice, closed orbit, optics
  |
  v
Kosen: photon sources -> direct light -> reflections     sources.md, direct.md, reflection.md
  |                          |
  |                          +-> heat load, temperature  heat.md
  v
photon flux on the wall                                  photons.md
  |
  v
Kiryu: desorption -> pressure on the wall and beam       kiryu.md
  |
  v
Kagero: beam lifetime                                    kagero.md
```

Hamon ([hamon.md](hamon.md)) stands beside these: the impedance of the chamber and the power that the bunches leave in it. It
uses none of the others; they can take its power as heat.

`shinku.research` ([Studies](research.md)) uses these parts for questions around a calculation: what the gauges
determine, where pumps help most, how a result spreads over magnet errors.

## Possible additions

Not promised, and in no fixed order.

- **Kosen:** fringe fields of quadrupoles; misalignments other than DX and DY; finer cells at the
  boundaries of surfaces; exact ruled surfaces between wall sections; curved perforated plates;
  roughness on two scales or with a direction; diffraction at low photon energies.
- **Heat:** temperatures that change with time; thermal conductivity that depends on the
  temperature; absorption depth of hard photons; output for finite-element programs.
- **Kiryu:** different temperatures along an accelerator (chambers have them); saturation of getters in three
  dimensions (along a line: `shinku.research`); STEP files as input; screens with many openings
  inside a chamber.
- **Kagero:** scattered particles followed from a displaced closed orbit; magnet errors of measured
  size with simulated corrections.
- **General:** a GPU version.
