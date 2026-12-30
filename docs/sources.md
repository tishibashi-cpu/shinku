---
myst:
  html_meta:
    description: "Generate synchrotron radiation sources directly from SAD accelerator lattices, including closed-orbit and radiation information, using Shinku."
---

# SR sources from SAD

`shinku.kosen.sources` describes the synchrotron radiation emitted along
the closed orbit of a SAD lattice, deterministically: for each short slice
of the orbit, the position, photon direction, bending curvature, critical
energy, radiated power and photon flux. This is the input of the direct-light
calculation and the starting point of Monte Carlo photons for
reflections.

```python
from shinku.sad.export import export_lattice
from shinku.kosen.sources import build_sources, global_coordinates

table = export_lattice(open("ring.sad").read(), use="RING")   # runs SAD
src, residual = build_sources(table, ds_max=0.05)
print(src.energy_loss())            # U0 [eV]
pos, direction = global_coordinates(src, table)
```

## What comes from SAD

`export_lattice` runs SAD once (`CELL; RAD; RADCOD; CALC6D; CALC;`) and
writes, for every position of the line, the element parameters (`LINE[key,
i]`), the closed orbit with radiation at the entrance (`Twiss["DX"..."DDP",
i]`) and the global geometry (`LINE["GX".."GCHI3", i]`). It refuses a lattice
for which SAD finds no stable or no periodic closed orbit.

## Model

* Inside each element the orbit is integrated (RK4) from SAD's closed orbit
  at the entrance, in the element's frame, with the Lorentz force in the
  curvilinear frame of the reference orbit (exact in the orbit slopes; SAD's
  `px, py` give the slopes as $p_x / p_z$, $p_y / p_z$). The element frame is shifted by
  `DX, DY` first and then rotated by `ROTATE` about the shifted axis, as in
  SAD. Normal and skew multipoles up to octupole (`K0..K3`, `SK0..SK3` for
  `MULT`); bend edge angles as thin kicks. The orbit integrated to the exit
  is compared with SAD's orbit at the element's end (`residual`; a marker
  placed inside an element with `OFFSET` has its own row and is skipped).
* The bending curvature of the orbit is the vector
  $\mathbf{g} = \mathbf{t} \times \mathbf{b} / (1 + \delta)$, with the unit
  direction $\mathbf{t}$ of the orbit and the field $\mathbf{b}$ divided by
  $B\rho_0$. Power and photon flux use the local energy
  $\gamma = \gamma_0 (1 + \delta)$ and the path length of the orbit
  $dl = (1 + h x) \sqrt{1 + x'^2 + y'^2}\, ds$. Per particle:

  | Quantity | Formula |
  |---|---|
  | energy lost per length | $dE/dl = \tfrac23\, r_e m c^2 \gamma^4 g^2$ |
  | photons per length | $dN/dl = \dfrac{5}{2\sqrt3}\, \alpha \gamma g$ |
  | critical energy | $E_c = \tfrac32\, \hbar c\, \gamma^3 g$ |
  | mean photon energy | $\dfrac{8}{15\sqrt3}\, E_c$ |

  The power of a slice uses the mean of $g^2$ over the slice (Simpson's
  rule with the curvature at both ends and the middle), which is exact in
  the linear fringe ramps.
* Bend fringe ramps (`FRINGE` on): the dipole field rises linearly over
  `F1 + FB1` (entrance) and `F1 + FB2` (exit), centred on the hard edge;
  this reproduces SAD's `Emittance[]` ($U_0$ is lower, because $\int g^2\, ds$ is
  smaller by $g^2 F / 6$ per edge; $F$ is the length of the ramp). The
  outer half of a ramp radiates outside the magnet. The photon direction in
  a ramp includes the change of the orbit slope relative to the hard-edge
  orbit (up to $h F / 8$).
* Global coordinates: SAD's frame at the element entrance (same matrix as
  `tfchitogeo` in SAD's `src/tgrot.f`: with all angles 0, $s$ along $+X$,
  local $x$ along $-Y$, local $y$ along $-Z$) and the hard-edge reference orbit
  (straight or an arc in the plane of the rotated bend).

* Solenoids, as in SAD: a `SOL` element with `BOUND` opens a solenoid
  region and the next one closes it; the `BZ` (+`DBZ`) of a `SOL` element
  holds up to the next `SOL` element, along the reference axis of the region
  (a tilt of the solenoid against the beam is part of the lattice, e.g. skew
  dipoles in the slices). The normalized field is $b_z = q B_z c / p_0$
  (`CHARGE` is exported). Inside a region SAD's `px, py` are canonical:
  the kinematic momenta are $p_x + b_z y / 2$ and $p_y - b_z x / 2$. The orbit is integrated with
  the hard-edge field, as SAD tracks it.
* Solenoid ramps: at a `SOL` element with `F1 > 0` the field steps from the
  value in front to the value behind it. For the radiation the step is a
  linear ramp of length `F1`, with its radial field
  $b_r = -\tfrac{r}{2}\, db_z/ds$ about the solenoid axis. Its integrated kick
  equals the jump of the kinematic momentum at the hard edge. By default
  (`solenoid_ramps="vector"`) the radial field adds to the other fields of
  the element; with `solenoid_ramps="separate"` it radiates on its own, as
  in SAD (see below).

Not yet handled: misalignments other than DX/DY (including `OFFSET`
markers and `CHI1..3` of elements), quadrupole fringe fields.

## Validation

Invented test rings (`examples/test_ring/`: rectangular bends with fringe
ramps, a steering bend making a closed-orbit distortion through all
quadrupoles, vertical bends, a tilted quadrupole, a skew multipole; and the
same ring with a solenoid region, `test_ring_sol.sad`: a field map in
steps with F1 ramps, skew dipole slices, tilted and offset quadrupole
slices, an offset of the solenoid axis at the end), with a SAD build that
agrees with both checks of [sadcheck.md](sadcheck.md) (`tests/test_sources.py`):

| Quantity | Agreement |
|---|---|
| $U_0$ against `Emittance[]` (with `RADCOD`, `EMITDIVB=100`) | < 2e-6 |
| Orbit integrated to each exit inside the solenoid region | < 1e-9 m, < 1e-9 rad |
| Energy lost around the solenoid region, `solenoid_ramps="separate"` | 1e-4 |
| Energy lost per element, against the drop of SAD's closed-orbit delta | within 1e-3 (absolute 2 meV) for every element |
| Orbit integrated to each exit against SAD | < 2e-7 m, < 2e-7 rad |
| Photons per element family against `PhotonList` (Monte Carlo) | within statistics |
| Mean photon energy per family | within statistics |
| Photon directions in the bends, photon by photon against the nearest source point | mean difference < 30 urad (opening angle $1/\gamma$ = 128 urad) |

Analytic tests: a tilted orbit in a uniform solenoid ($g = b_z \sin\theta$)
and a straight orbit through a solenoid ramp (energy and integrated kick of
the radial field).

On a large real ring with a detector solenoid (outside the repository), $U_0$ agrees with SAD to 6e-6 and the orbit
integrated to every exit agrees with SAD's to 2e-8 (m and rad), also in the
interaction region. The remaining $U_0$ difference is in bends with fringe
ramps, largest (up to 1e-5 of their loss) where the orbit slope in the bend is
large.

## Radiation of the solenoid ramps: SAD counts it separately

SAD radiates the radial field of a solenoid ramp at the `SOL` element, on
its own, while the other fields at the same place (for example skew dipole
and quadrupole slices) radiate in the neighbouring elements. Photons are
emitted by the total field, so the curvatures must be added as vectors
before the power and photon number are computed. Counted separately, the
radial field of a detector-solenoid field map gives many soft photons (mean
energy a few tens of eV) that are not there when the fields are added: on a
real ring they are a few percent of the photons near the final quadrupoles,
which matches the excess of SAD over synrad3d found there earlier. Added
as vectors, the photon number changes by a few 1e-4 and the power slightly
decreases. `solenoid_ramps="separate"` reproduces SAD for comparisons.

## Properties of SAD's PhotonList found in the comparisons

These are approximations in SAD's photon generation (SAD 1.4.x with the
tphrec fix); Kosen's sources follow the orbit exactly.

1. **Photon positions lie on chords.** In bends the photon positions are
   offset from the orbit by up to 0.5-0.7 mm toward the centre of
   curvature, consistent with positions interpolated on the chord of each
   integration step (offset $l^2 h / 8$ for a step of length $l$). Newer SAD
   versions (1.4.6 and later) changed this formula.
2. **Photon directions in thick quadrupoles are those at the exit.** With
   a closed orbit offset of a few mm, the mean horizontal photon direction
   in a quadrupole equals the orbit slope at its exit, not the local slope,
   although the photon positions are spread over the magnet.
   In general the direction is that at the end of the integration step, also
   when a magnet is cut into many short elements.
3. **Gaussian photon angles.** The angle to the direction of the electron is
   drawn from a Gaussian whose width depends on the photon energy, in both
   planes. Its median out of the plane agrees with the exact distribution, its
   rms is 8 % (above the critical energy) to 20 % (far below) larger. This
   matters only where the tails of the light are used.
