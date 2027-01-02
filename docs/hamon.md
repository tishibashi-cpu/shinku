---
myst:
  html_meta:
    description: "Longitudinal impedance of resistive beam pipes and the heating by bunches, with Shinku's Hamon module."
---

# Hamon: impedance of the chamber

`shinku.hamon` is about the electromagnetic fields that the bunches leave behind in the chamber: the impedance, and the power that
the beam loses to it. It is new. So far it has the resistance of uniform beam pipes of any cross section, also of many in a ring; it needs no SAD and is called
from Python only. Its functions may still change, and they have been tested against theory, not against measurements.

## Impedance of the wall

The image current of the bunch flows in a thin layer of the wall, whose resistance takes energy from the beam. For a
beam on the axis of a round beam pipe, at the speed of light, `wall_impedance` gives the longitudinal impedance per length:

$$
\frac{Z_\parallel}{L} = \frac{Z_s}{2\pi b}, \qquad Z_s = (1 + i) \sqrt{\frac{\omega\mu}{2\sigma}}, \qquad
\delta = \sqrt{\frac{2}{\omega\mu\sigma}}
$$

with the inner radius $b$ [m], the conductivity $\sigma$ [S/m] and the permeability $\mu$ of the wall. $Z_s$ [Ω] is the
surface impedance and $\delta$ [m] the skin depth.

```python
from shinku.hamon.impedance import frequency_range, skin_depth, wall_impedance

z = wall_impedance(1e9, 0.020, 5.8e7)              # 1 GHz, copper: 0.0657 + 0.0657i ohm/m
low, high = frequency_range(0.020, 5.8e7, 2e-3)    # where this holds to 1 %, for a wall of 2 mm
```

![Impedance per length of round beam pipes of three metals against the frequency](img/impedance.png)

| 20 mm inner radius, 2 mm wall | Skin depth at 1 GHz | Re = Im at 1 GHz | Range for 1 % |
|---|---|---|---|
| copper, 5.8 × 10⁷ S/m | 2.09 µm | 0.0657 Ω/m | 55 kHz to 133 GHz |
| aluminium, 3.5 × 10⁷ S/m | 2.69 µm | 0.0845 Ω/m | 90 kHz to 113 GHz |
| stainless steel, 1.4 × 10⁶ S/m | 13.5 µm | 0.423 Ω/m | 2.3 MHz to 39 GHz |

- **Convention:** time goes as $e^{+i\omega t}$. For $e^{-i\omega t}$ take the complex conjugate, and the same for negative frequencies. The
  real part is positive: the beam loses energy.
- **Range:** below it, the skin depth is no longer small against the wall and the radius; above it, the field in the
  beam pipe changes the current in the wall. The function gives a value outside the range too, without a warning.
- At 0 the result is 0, so that integrals over the frequency can start there. This is not the resistance for a direct
  current.
- **Not included:** coatings, roughness, steps and gaps. Other shapes than round are [below](#other-cross-sections). In good conductors at high frequencies the mean free
  path of the electrons matters as well (anomalous skin effect), and `frequency_range` does not know this: in copper at room
  temperature it is 0.04 µm, a tenth of the skin depth at 29 GHz.

```bash
python3 examples/hamon/impedance.py out         # the table and the figure
```

## A ring of sections

`Ring` adds up the walls of sections with different radii and materials. The sections come from a table:

```python
from shinku.hamon.sections import Ring, read_sections

ring = Ring(read_sections("ring.csv"), circumference=120)
ring.impedance(1e9)              # ohm: sum of what is evaluated
ring.contributions(1e9)          # of each section; nan where it is not evaluated
ring.coverage()                  # lengths by status, devices and steps without an impedance
print(ring.report(1e9))
```

| Column | |
|---|---|
| `name` | of the device; its sections have the same name |
| `start`, `end` | position [m]; equal for a device without length. Cut a section that goes over the origin in two |
| `status` | `formula`: a uniform beam pipe, round or with the radius of [`wall_current`](#other-cross-sections). `approximation`: another wall, taken as such a one. `not evaluated` |
| `radius`, `conductivity`, `thickness` | inner radius [m], [S/m], wall [m]; not for `not evaluated` |
| `permeability` | relative to the vacuum, 1 if empty |
| `material`, `source` | free text, kept in the results |
| `note` | for `approximation`, how it was done; for `not evaluated`, why. Needed for both |

`python3 examples/hamon/ring.py` does this for an invented ring of 120 m, whose table leaves out 2 m on purpose:

```text
sum of the evaluated parts at 1 GHz: Z = 6.174 +6.174i ohm
length: formula 103 m, approximation 10 m, not evaluated 5 m, not listed 2 m, of 120 m
  straight 1 pipe            2.254 ohm   36.5 %
  arc 1                      1.313 ohm   21.3 %
  arc 2                      1.021 ohm   16.5 %
  wiggler pipe              0.8452 ohm   13.7 %  (approximation)
  straight 1 small pipe     0.5071 ohm    8.2 %
  arc 3                     0.2334 ohm    3.8 %
  arc 1 bellows         not evaluated
  cavities              not evaluated
steps of the radius, not evaluated: 3
steps at 57, 60, 95 m
```

- **The sum is that of the walls alone.** Steps between sections, gaps, bellows and cavities are not in it. Steps of the radius are found
  and listed; the others are only known if the table names them, as `not evaluated`.
- The share of the length that is evaluated does not tell the error: a short gap can count for more than all the walls.
- Sections that overlap are refused, because their walls would count twice.
- Nothing is taken as round by itself. Who replaces a flat pipe by a round one writes `approximation` and says how.
- `report` marks sections for which the frequency is outside `frequency_range`; `outside_range` gives this for many frequencies.
- `ring.write("out.csv", frequencies)` writes the table with the impedance of each section. `read_sections` reads it again.

## Power lost by the bunches

A bunch of charge $q$ loses the energy $k q^2$ in one passage. The loss factor $k$ [V/C] is the integral of the impedance
over the spectrum of the bunch:

$$
k = 2 \int_0^\infty \mathrm{Re}\,Z(f)\, |\tilde\lambda(f)|^2\, df, \qquad
|\tilde\lambda|^2 = e^{-(\omega\sigma_z/c)^2} \ \text{for a Gaussian bunch}, \qquad P = k\, f_\mathrm{rev} \sum q_i^2
$$

$P$ is the power if each bunch is alone, that is, if no field is left when the next one comes. So the current does not determine it:
the same current in half as many bunches gives twice the power.

```python
import numpy as np
from shinku.hamon.heating import wall_heating
from shinku.hamon.loss import GaussianBunch

fill = np.r_[np.ones(160), np.zeros(40)]         # relative charge of each bucket; or a number of equal bunches
heat = wall_heating(ring, GaussianBunch(6e-3), 0.5, fill)        # ring of sections (above), rms length, current
heat.power, heat.per_metre                       # W and W/m of each section; nan where it is not evaluated
print(heat.report())
```

`python3 examples/hamon/heating.py`, for the invented ring above:

```text
sum of the evaluated parts: 106.1 W, loss factor 0.1697 V/pC, 212.2 eV per electron and turn
0.5 A in 160 of 200 buckets, 1.25 to 1.25 nC, rms length 6 mm
each bunch alone; with the fields of the others -0.51 %
length: formula 103 m, approximation 10 m, not evaluated 5 m, not listed 2 m; steps not evaluated: 3
  section               start [m]  power [W]    [W/m]  outside range
  arc 1                         0      22.57    0.502      1.7e-07 %
  arc 1 bellows                20       not evaluated
  straight 1 pipe              45      38.73     3.23        0.016 %
  straight 1 small pipe        57      8.715     2.91      3.3e-05 %
  arc 2                        60      17.55    0.502      1.7e-07 %
  wiggler pipe                 95      14.53     1.45      4.2e-06 %  (approximation)
  cavities                    105       not evaluated
  arc 3                       110      4.012    0.502      1.7e-07 %

length [mm]  filled buckets  power [W]
          6             160      106.1
          3             160      300.1
         12             160       37.5
          6              80      212.2
```

- **Fields of the other bunches:** `heat.lines` is the power from the sum over the harmonics of the revolution with the real fill
  (`line_power`). The report gives the difference. It is small for a wall; for narrow resonances it is not, and $k$ alone is not enough.
- **Outside range:** the share of the power from frequencies where the formula of the wall is off by more than 1 %
  (`frequency_range`). Where it is not small, as for very short bunches, the number is not to be trusted.
- The power is what the beam loses, and for the resistance of a wall it stays in this wall. W/m is for the whole
  circumference: for a local temperature one needs its [distribution](#other-cross-sections), which is even only in a round pipe with the beam on its axis.
  What the warmer wall gives off: [thermal desorption](kiryu.md#thermal-desorption).
- Steps, gaps, bellows and cavities are not in the sum, and can take much more than the walls.
- `ProfileBunch(z, density)` takes any shape, e.g. that of [`bunch_shape`](research.md). `loss_factor(impedance, bunch)` takes any function of the
  frequency that is smooth; it doubles its points until the result no longer changes, and stops with an error if it does not settle.
  A resonance much narrower than the spectrum can be missed.

Without a ring:

```python
from shinku.hamon.loss import bunch_heating, wall_loss_factor

k = wall_loss_factor(0.045, 6e-3)                  # V/C for each metre: radius, rms bunch length
bunch_heating(1.0, 1000, f_rev, k)                 # W/m at 1 A in 1000 bunches
```

`wall_loss_factor` is the integral above in closed form, for a round wall and a Gaussian bunch. It takes the resistivity
$1/\sigma$; the default is that of copper. `bunch_heating` is $k I^2 / (N_b f_\mathrm{rev})$ for equal bunches.

## Other cross sections

`wall_current` calculates where the current that the beam draws flows in the wall of a uniform pipe of any cross section. The power per
length goes with the integral of its square along the outline, so there is a round pipe that takes the same. With the radius of
this one, everything above holds:

```python
from shinku.hamon.shape import wall_current

current = wall_current([[0.05, 0.02], [-0.05, 0.02], [-0.05, -0.02], [0.05, -0.02]])     # corners [m]; beam=(x, y)
current.radius                   # 0.02014 m: put it in wall_impedance or a Section
current.points, current.heat     # places on the wall, and W/m^2 there for 1 W/m
```

For a shape without sharp edges near the beam the radius is close to the smallest distance of the wall. At a sharp edge that points at the beam the
density of the power has no limit in this calculation; round the edge as it is in reality if the place matters.

## From the walls and a table of materials

`wall_sections` makes the sections from a [file of walls](geometry.md) and a table of materials (`start`, `end`, `name`, `conductivity`,
`thickness`, and if wanted `permeability`, `source`, `note`). A material with a note, such as a coating left out, gives an `approximation`.

```python
from shinku.hamon.walls import read_materials, wall_sections
from shinku.kosen.wall3d import Wall3D

sections = wall_sections(Wall3D.read("walls.wall3d"), read_materials("materials.csv"), places=magnets)
ring = Ring(sections, circumference=60)          # magnets: (s, name); each section has the name of the nearest
```

Evaluated is what lies between two equal cross sections (within 0.1 mm, `same`), also where the pipe goes over to the side at a small angle.
`beam` takes the closed orbit as rows s, x, y (from SAD: `table.s`, `table.orbit`): in a chicane the pipe follows the beam, far from the
reference orbit. Tapers, steps, places with a second tube inside, as the
jaws of a collimator, and places without a material are `not evaluated`, each with its reason. A file of walls does not know bellows, gaps of
flanges, pumping ports or cavities: these are not even in the list. `python3 examples/hamon/walls.py`, for an invented ring:

```text
round  same power as a round pipe of 40.00 mm; at 1 W/m 3.98 W/m^2 everywhere
slots  same power as a round pipe of 34.02 mm; at 1 W/m 9.15 W/m^2 at most, at |x| = 34, |y| = 9 mm
box    same power as a round pipe of 31.38 mm; at 1 W/m 13.10 W/m^2 at most, at |x| = 1, |y| = 30 mm

sum of the evaluated parts: 43.99 W, loss factor 0.07033 V/pC, 87.98 eV per electron and turn
0.5 A in 80 of 80 buckets, 1.25 to 1.25 nC, rms length 6 mm
each bunch alone; with the fields of the others -0.38 %
length: formula 19.7 m, approximation 34.999 m, not evaluated 5.301 m, not listed 0 m; steps not evaluated: 0
  section start [m]  power [W]    [W/m]  outside range
  Q1         0      5.642    0.564      2.4e-07 %
  Q1        10       not evaluated
  B1      10.3      6.435    0.663        4e-07 %
  Q2        20      9.074    0.907        1e-06 %  (approximation)
  Q3        30       not evaluated
  Q3   30.0005      1.967    0.984      1.3e-06 %  (approximation)
  Q3        32       not evaluated
  B2   32.0005      20.87    0.907        1e-06 %  (approximation)
  Q4        55       not evaluated
  Q4      59.7       not evaluated

material       length [m]  power [W]
aluminium              35      31.91
copper               19.7      12.08
```

For a real one: [SuperKEKB](results/superkekb.md#power-lost-to-the-resistance-of-the-walls).

## Checks

`tests/test_hamon.py`: `wall_impedance` against the field in the beam pipe and the metal with Bessel functions, with the finite
wall: inside `frequency_range` the difference stays within the tolerance, for four pipes and three tolerances. The integral over
a Gaussian bunch gives `wall_loss_factor`, to 10⁻⁶. A uniform ring cut into 1 to 1000 sections at random has the same
impedance to 10⁻¹², and the sections add up to the whole. The loss factor and the power with overlapping, unequal bunches
agree with the energy in a constant resistance calculated in time, to 10⁻⁹. The effect of the other bunches on the loss to a wall agrees with
its expansion, $\zeta(-\tfrac12)$ against the integral, within 0.2 % of the effect. `wall_current` gives the closed solutions for a beam off the axis of a round pipe,
for rectangles and for parallel plates, within 0.02 % of the radius.
