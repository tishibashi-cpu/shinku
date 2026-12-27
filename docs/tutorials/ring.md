# 1. A small ring in SAD

Shinku starts from a lattice of [SAD](https://github.com/KatsOide/SAD), the accelerator code of KEK.
This part writes one: a ring of 3 GeV, small enough to understand completely, that the other parts
use. If you have a lattice already, go to [part 2](light.md).

The files are in
[`examples/tutorial`](https://github.com/tishibashi-cpu/shinku/tree/main/examples/tutorial). The
numbers and figures of this page come from `part1_ring.py`.

## Running SAD

SAD is built from its repository with `make all` (a C and a Fortran compiler, X11, Tcl/Tk); its
README lists what it needs. The program is `bin/gs`. It takes a file with the lattice and the
commands:

```bash
/path/to/SAD/bin/gs design.sad
```

Shinku runs SAD by itself. It only has to know where it is:

```bash
export SHINKU_SAD=/path/to/SAD/bin/gs
shinku-sadcheck
```

`shinku-sadcheck` compares the radiation of this build of SAD with theory in two cases.
[sadcheck](../sadcheck.md) says what a difference means for your results.

## The elements

This is the whole ring, `ring.sad`:

```
MOMENTUM = 3e9;                          ! p0 c [eV]
MARK   M0  = ();                         ! where the line starts
DRIFT  D1  = (L=0.3)  D2 = (L=0.8);
BEND   B   = (L=2.5  ANGLE=0.1308996939);         ! 48 of them: 2 pi
QUAD   QF  = (L=0.4  K1= 0.31427481)  QD = (L=0.4  K1=-0.26480834);
SEXT   SF  = (L=0.2  K2= 0.29473421)  SD = (L=0.2  K2=-0.42983823);
CAVI   RF  = (L=0  VOLT=3e6  HARM=360);
LINE   CELL1 = (QF D1 SF D1 B D2 QD D1 SD D1 B D2);
LINE   RING  = (M0 RF 24*CELL1);
```

| Type | What it is | Parameters used here |
|---|---|---|
| `MARK` | a point; a line should start with one | |
| `DRIFT` | no field | `L` length [m] |
| `BEND` | bending magnet | `L`, `ANGLE` bending angle [rad] |
| `QUAD` | quadrupole | `L`, `K1` = B' L / (Bρ) [1/m] |
| `SEXT` | sextupole | `L`, `K2` = B'' L / (Bρ) [1/m²] |
| `CAVI` | accelerating cavity | `VOLT` [V], `HARM` harmonic number |

Three things surprise people who know other codes:

- **`K1` and `K2` include the length** of the magnet. A quadrupole with `K1 = 0.314` and `L = 0.4` has
  the gradient 0.786 /m². Positive `K1` focuses horizontally.
- `!` starts a comment, and names have no underscore.
- **+y usually points down.** SAD uses a right-handed frame (x, y, s), and a positive `ANGLE` bends
  the beam towards −x. Here, too, the outer side of the ring is at +x. Shinku keeps these coordinates;
  see [conventions](../theory/conventions.md).

## From a cell to a ring

A **FODO cell** is the simplest arrangement that focuses in both planes: a quadrupole that focuses
horizontally (`QF`), a bend, one that focuses vertically (`QD`), a bend. Our cell is 9 m long:

| Element | `QF` | `SF` | `B` | `QD` | `SD` | `B` | end |
|---|---|---|---|---|---|---|---|
| from s [m] | 0 | 0.7 | 1.2 | 4.5 | 5.2 | 5.7 | 9.0 |
| to s [m] | 0.4 | 0.9 | 3.7 | 4.9 | 5.4 | 8.2 | |

For the ring to close, all bending angles together must be 2π. With 24 cells and 2 bends in each,

$$\theta = \frac{2\pi}{48} = 0.1309\ \mathrm{rad}, \qquad
\rho = \frac{L}{\theta} = \frac{2.5}{0.1309} = 19.1\ \mathrm{m}.$$

The number of cells is a choice. More and weaker bends give a smaller emittance and softer light, but a
longer ring.

![The ring from above, with its bends in blue](img/ring_plan.png)

## The strengths of the quadrupoles and sextupoles

The **tune** is the number of oscillations that a particle makes around the orbit in one turn. We want
6.22 horizontally and 4.31 vertically: about 93° and 65° in each cell, and away from integers and half
integers, where small errors add up from turn to turn.

`design.sad` starts with guessed quadrupoles (±0.3, which give 5.64 and 5.45) and lets SAD find the
right ones:

```
FFS USE=RING;
CELL; CALC;                              ! periodic optics
FREE QF QD;                              ! 1. the tunes, with the quadrupoles
FIT $$$ NX 6.22 NY 4.31;                 !    $$$: the end of the line
GO;
```

`FREE` names what may change, `FIT` what is wanted and where, and `GO` does it.

A particle with more energy is focused less, so its tune is lower; this is the **chromaticity**. The
sextupoles correct it: they stand where the dispersion sorts the particles by energy. SAD does this when
the same tunes are asked for at three energies (−1 %, 0 and +1 %):

```
FIX QF QD; FREE SF SD;
FIT $$$ NX 6.22 3 NY 4.31 3;             ! 3: at three energies
GO;
```

The strengths that it prints are those in `ring.sad`.

## Radiation and the cavity

An electron loses the energy

$$U_0 = \frac{4\pi}{3}\,r_e m c^2\,\frac{\gamma^4}{\rho}
\approx 88.46\,\frac{E^4[\mathrm{GeV}]}{\rho[\mathrm{m}]}\ \mathrm{keV}
= 88.46 \times \frac{81}{19.1} = 375\ \mathrm{keV}$$

in each turn. The cavity gives it back. Its voltage, 3 MV, has to be larger than U₀, and how much
larger decides which energies are still held: here ±0.70 % (the "bucket height" below), which matters
for the [lifetime](lifetime.md). The harmonic number is the number of oscillations of the
cavity in one turn: 360 × c / 216 m = 500 MHz.

## Looking at it with Shinku

```python
import shinku

ring = shinku.Lattice("ring.sad", line="RING")
print(ring.report())
ring.plot("optics", s_range=(0, 27))
ring.plot("plan")
```

```
energy                      3 GeV
circumference               216 m
tunes                       6.22, 4.31
emittances, modes 1 and 2   118.888, 1.3157e-29 nm
energy spread               0.0582153 %
energy loss per turn        0.375184 MeV
momentum compaction         0.0290094
bucket height               0.703287 %
```

The tunes are those asked for, and the energy loss is that of the formula.

![Beta functions and dispersion of the first three cells](img/ring_optics.png)

- The **beta functions** give the size of the beam: β_x is largest (13.8 m) in the `QF` and smallest
  (2.7 m) in the `QD`, and β_y the other way round (16.7 m and 4.3 m).
- The **dispersion** is how far a particle moves outwards for its energy: 0.7 to 1.5 m, so 1 mm for
  +0.1 %.
- With the emittance ε and the energy spread σ_δ, the rms width of the beam is
  $\sqrt{\varepsilon_x\beta_x + (\eta_x\sigma_\delta)^2}$: 0.70 to 1.54 mm.
- The **vertical emittance** is zero because nothing in this ring couples the two planes. In a real ring
  small errors do. The next parts give the beam 1.2 nm, 1 % of the horizontal emittance.
- The energy is lost all around the ring but restored in one place. The orbit therefore moves a
  little, by up to 0.19 mm, and the dispersion differs slightly from cell to cell.

## What Shinku needs from a lattice

- A `LINE` that closes and has a stable orbit. Shinku refuses it otherwise.
- `MOMENTUM`, and a cavity whose voltage restores the energy.
- Everything else, such as the commands of your own that follow the lattice, stays out of the file or
  is handled as [sources](../sources.md) describes.

## Try it

- Halve `VOLT`. What happens to the bucket height, and below which voltage is there no stable orbit?
- Make the ring of 32 cells: change `ANGLE`, and fit the tunes again with `design.sad` (more cells need
  larger tunes for the same phase in each). How does the emittance change?

Next: [light on the wall](light.md).
