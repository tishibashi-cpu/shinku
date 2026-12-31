---
myst:
  html_meta:
    description: "Simulate direct synchrotron radiation striking particle accelerator vacuum chamber walls using Shinku's Kosen module."
---

# Direct light on the wall

`shinku.kosen.direct` puts the direct synchrotron light of the sources
([sources.md](sources.md)) onto a wall made of triangles, without random numbers.

```python
from shinku.sad.export import export_lattice
from shinku.kosen.sources import build_sources
from shinku.kosen.wall import Wall
from shinku.kosen.direct import direct_light

table = export_lattice(open("ring.sad").read(), use="RING")
src, _ = build_sources(table)
wall = Wall.from_stl("chamber.stl", scale=1e-3)      # or Wall.from_sections(...)
hits = direct_light(src, table, wall, current=1.0)   # beam current [A]
power, photons = hits.per_triangle(len(wall))         # [W], [1/s] per triangle
density = power / wall.areas                          # [W/m^2]
```

With the beam size and divergence:

```python
from shinku.kosen.beam import beam_sigma

beam = beam_sigma(lattice_text, src, table, use="RING",
                  emittances=(None, 1e-11, None))  # SAD's e1 and e3, vertical e2 set
hits = direct_light(src, table, wall, current=1.0, beam=beam)
```

## Wall

`shinku.kosen.wall.Wall` holds vertices and triangles in SAD's global frame
(`LINE["GX".."GCHI3"]`) and a bounding volume hierarchy (C++, binned surface
area heuristic) for closest-hit ray queries, run on several threads.
Walls come from STL files (ASCII or binary, e.g. exported from CAD) or from
cross-sections (polygons in the local x, y of the reference orbit at given
s, joined by straight quadrilaterals).

## Method

Each source slice emits in the plane of its orbit (direction $\mathbf{t}$, curvature vector $\mathbf{g}$)
with the opening-angle distribution out of that plane
(`shinku.kosen.spectrum`; power and photon number integrated over photon
energy, in closed form). The integrals are done with fixed nodes:

* Along the slice: emission points at the midpoints of $n_\mathrm{sub}$ equal parts,
  each with its own position and direction ($\mathbf{t} + \sigma \mathbf{g}$ at the distance $\sigma$ along the orbit). $n_\mathrm{sub}$ follows from a first trace along $\mathbf{t}$,
  so that neighbouring points hit the wall closer
  than `h_res` (default 2 mm).
* Out of the plane: strata in $X = \gamma\psi$, the union of equal-power and
  equal-number quantiles and a geometric tail to $X = 1000$. Each node
  carries the exact power and photon-number weight of its stratum.

The result has no statistical noise; its error is the discretization,
controlled by `h_res` and the number of strata. Every hit keeps the source,
the angle $X$ and the critical energy, so that energy-dependent quantities
(reflectivity, desorption yield) can be computed from it later.

Fringe fields are included as they are in the sources: the bend fringe
ramps and the solenoid ramps radiate with their own curvature and direction.
The local synchrotron-radiation formulas assume that the field changes
little over the formation length ($\rho / \gamma$); in short ramps the
low-energy part of the spectrum (edge radiation) is not described.

Reflected light is computed from the result ([reflection.md](reflection.md)).

The spectrum of every ray is known, so an energy threshold is set afterwards, when the light is
summed up (`e_min`, [photons.md](photons.md)).

Not yet included: adaptive refinement of the strata where neighbouring rays hit different surfaces.
`direct_light` also takes a `Scene` (meshes, perforated plates, synrad3d
wall files; [geometry.md](geometry.md)) and the option `reverse=True` for a ring
written against its beam direction (synrad3d's `photon_direction = -1`).

## Beam size and divergence

`shinku.kosen.beam.beam_sigma` runs SAD once more for the equilibrium beam:
`Emittance[]` gives the emittances of the three normal modes, and
`NormalCoordinates[p]` the matrix $N$ of the normal coordinates at every
source (p = element + fraction of its length). The beam matrix
$N^{-1}\, \mathrm{diag}(\epsilon_1, \epsilon_1, \epsilon_2, \epsilon_2, \epsilon_3, \epsilon_3)\, N^{-T}$ includes the x-y coupling and the
dispersion (through the third mode). `radiation=False` takes the closed
orbit without the energy sawtooth, as in `export_lattice`. Any emittance can be replaced, e.g.
the vertical one of a ring with a coupling correction. (SAD's own
`BeamMatrix` puts 0 and $\mathrm{DP}^2$ on the diagonal of the third mode, which is
not the equilibrium beam when `CALC6D` is on.) The matrices are converted to
offsets $(x, x', y, y', \delta)$ with kinematic slopes (SAD's px, py are
canonical in a solenoid region).

`direct_light(..., beam=beam)` integrates over the beam in two ways.

* Deterministic quadrature (most slices). A ray that reaches the wall at
  distance $L$ from its emission point is moved, by a particle with offsets
  $z = (x, x', y, y')$, by $D = (x + L x', y + L y')$ across its direction;
  nothing else of $z$ matters there. $D = V z$ is Gaussian with covariance $V \Sigma V^T$ ($\Sigma$ the beam matrix at the source), so
  each ray is replaced by
  a few rays (`beam_rays`, default 8) at fixed points of $D$, each
  emitted with the offsets of the most likely particle displaced by $D$, $E[z \mid D] = \Sigma V^T (V \Sigma V^T)^{-1} D$. These
  rays are traced, so a displacement
  across an edge (a step, a mask) puts the light on the other surface.
  The points of $D$ are those of one lattice (Kronecker sequence) over the
  emission points, the opening angles and the rays, so that neighbouring
  rays fill the beam together. `beam_nodes=7` uses the same 7 x 7
  Gauss-Hermite nodes for every ray instead: exact second moments of the
  light on the wall, but 49 rays for each one. A ray that misses the wall
  takes its distance from the other rays of the same emission point and
  then from the hits of its own quadrature rays. The power of
  each ray is the mean of the particles displaced by $D$, $E[g^2 \mid D]$, with the
  curvature linear in the offsets, from the field at 8 points of the beam
  ($\pm 2\sigma$ along the Cholesky columns).
* Particles (slices whose power the beam size changes by more than
  `beam_ratio`, default 0.1, e.g. quadrupoles with the orbit near their
  axis). Every emission point is a particle of the beam, offset from the
  closed orbit by a quasi-random Gaussian point (scrambled Halton sequence
  mapped by Box-Muller; at least `n_beam` particles per slice). The
  particle has its own position and direction, and the field is evaluated
  at its position, so that its curvature, power, photon number and critical
  energy are its own. In a quadrupole with the orbit on its axis all the
  light comes from the beam size, $\langle g^2 \rangle = k_1^2 \langle x^2 + y^2 \rangle$. This part has
  the error of a quasi-Monte Carlo integral (about the inverse of the
  number of emission points).

The result has no seed dependence except through the particle slices, whose sequence is shifted by
`seed`. The Monte Carlo mode ([below](#monte-carlo)) depends on the seed everywhere. Record the
method and the seed when comparing runs.

Rays and memory: on the interaction regions of two real rings (outside the
repository) the default 8 rays agree with 7 x 7 nodes without a bias. Shifts
of the lattice change the power on the beam pipe by less than 0.1 %, on a
narrow step by 0.5 %, and on areas that get a few 1e-4 of the traced power by
1 %. This takes about a fifth of the rays. For
maps with small cells use more (`beam_rays=32`). About 120 bytes are stored per
hit, and a warning comes before a calculation of more than 8 GB; the next section shows what to do then.

## More rays than fit into the memory

`direct_light_in_parts` traces the same rays as `direct_light`, but in parts of about 2 million. Each part goes to a
function that you write, for example a histogram; the results are added up and the rays are forgotten:

```python
import numpy as np
from shinku.kosen.heat import wall_load
from shinku.kosen.parts import direct_light_in_parts

edges = np.arange(0, 60.01, 0.01)

def reduce(hits):
    load = wall_load(hits, scene)
    return {"profile": np.histogram(load.s, edges, weights=load.power)[0],      # added up
            "mask": load[(load.s > 21.0) & (load.s < 21.5)]}                    # joined

light = direct_light_in_parts(reduce, src, table, scene, current=1.0, beam=beam, h_res=5e-4,
                              folder="light_parts", progress=lambda i, n: print(i, "of", n))
light.value["profile"] / np.diff(edges)     # W/m
light.value["mask"]                         # a WallLoad, for HeatModel.heat
light.power, light.lost_power               # W, of all rays
```

- Arrays and numbers are added up, `WallLoad`s are joined. Give histograms fixed edges.
- With `folder`, the results of every part are kept. After an interruption, the same call goes on with the part that was
  not finished; when all are there, it gives the result almost at once. It refuses a folder made with other sources, another wall,
  other options or another version of Shinku. The first part is always traced again to compare: a changed function is
  refused when it gives something else there. Use a new folder when you change it.
- With `Lattice.light` ([python.md](python.md)): `light.in_parts(reduce, folder="light_parts")` in place of `light.hits`.
- Reflected light and `shinku run` need all rays at once. There, use a shorter piece of the ring, a larger `h_res`
  (`spacing`), or `method="montecarlo"`.

## Monte Carlo

`direct_light(..., method="montecarlo", n_photons=...)` traces single random
macro-photons instead; the default `method="auto"` is the quadrature above.
Emission point, particle of the beam (in all slices), angle, polarization and
energy are drawn from their distributions, without strata, nodes or beam
averages. Half of the photons are drawn in proportion to the power and half to
the photon number; each weight is the emitted rate over the combined
density of the two halves. `Hits.energy` has the photon energies and
`Hits.total(mask)` gives the power on a part of the wall with its statistical
error. `reflect_light` takes these hits as well: it uses the reflectivity at
the energy of each photon, and `ReflectedLight.total` includes the error of
the direct light. `sequence="halton"` replaces the pseudo-random numbers by a
quasi-random sequence: totals converge faster, and the error estimate is then
only an upper limit (compare several seeds).

Use "auto" for results; it has no noise and resolves small parts of the
wall. Monte Carlo is for checks of the quadrature and for lists of photons
(e.g. for other programs). Both share the sources, the wall and the ray
tracer, so that their agreement does not test these.

## Validation

* Monte Carlo against the quadrature: power, profiles, a cut at an edge with
  the beam size, a quadrupole with the orbit on its axis, the error
  estimate against the scatter of 60 seeds, and the reflected power
  (`tests/test_montecarlo.py`). On the interaction region of a real ring
  (outside the repository, with the beam size, 4e6 photons) all parts of
  the chamber agree within 2 standard deviations (0.02 % to 1 % on the main
  parts).
* Beam quadrature, analytic: behind a bend, with correlated $y$ and $y'$, the
  added vertical variance of the light agrees with
  $\sigma_y^2 + 2 L \langle y y' \rangle + L^2 \sigma_{y'}^2$ to 2e-6; on a wall that starts
  0.5 mm above the orbit plane the power agrees with 256 particles per
  slice to 0.1 % (`tests/test_beam.py`).
* Analytic: a sector bend and a flat wall beyond its exit. All the power and
  photons arrive (to 1e-12); the horizontal power profile agrees with the
  analytic one to the point-sampling error (one emission point per bin).
* synrad3d (run as an external program, no reflections, beam emittances
  set to almost zero) on the invented test ring converted with Bmad's
  `sad_to_bmad.py`, a 60 x 40 mm rectangular chamber, light from the first
  38 m; total power and photon rate from 3.4e7 photons (16 seeds), the rest from 2e6:

  | Quantity | Agreement |
  |---|---|
  | Total power on the wall | -1.5e-3 (statistical error 0.3e-3); +0.8e-3 without the ramp below |
  | Total photon rate | 1e-5 (4e-5) |
  | Power along s in 0.5 m bins | within statistics, except one bin (below) |
  | Power profile across the wall height, per 0.05-0.3 mm bin | 1-2 % (statistics) |
  | Power-weighted mean height of the light | 1 um |
  | Photon profile across the wall height, per bin | 0.002-0.003 of the total |
  | Wall side hit (outer, inner, top, bottom) | identical |

  (Values: Kosen / synrad3d - 1.) The one differing bin is the light from the entrance ramp of a bend whose
  ramp begins inside the vertical bend in front of it: the synrad3d build
  used then radiates the bend with a hard edge, while Kosen keeps the ramp,
  which agrees with SAD's energy loss per element. This is 0.2 % of the total
  power, more in synrad3d. The exit ramps and the
  other entrance ramps agree in 5 cm bins of the emission point.

* Beam matrices: transported from one source to another in the same element
  by the linear map of Kosen's own orbit integration (including the
  energy offset), they agree with SAD's to 1e-7 - 2e-6 in quadrupoles, a
  sextupole, skew multipoles and a drift in a solenoid, and to 1e-4 in the
  body of a bend (radiation damping and excitation inside the bend, which
  SAD includes). The vertical $\beta$ and $\alpha$ agree with SAD's Twiss.
* Beam on the wall, analytic: in a bend (uniform field) the power does not
  change and the width of the light on a flat wall grows by
  $\sigma_y^2 + \langle L^2 \rangle \sigma_{y'}^2$ ($L$: distance to the wall); in a quadrupole
  with the orbit on its axis the power is that of $\langle g^2 \rangle = k_1^2 \langle x^2 + y^2 \rangle$
  (to 1 % with 64 particles per slice).
* Beam, synrad3d: the same test ring and chamber with SAD's equilibrium
  horizontal emittance and energy spread and a vertical emittance of 1e-9 m.
  Total power and photon rate agree to 1.4e-3 and 5e-4 (the beam does not change
  the emitted light in synrad3d, see below). The added vertical
  width of the light (rms over the beam-free case) in Kosen agrees with
  the one expected from its beam matrices to 1 %. synrad3d starts the
  particle with $x' = \sqrt{\epsilon / \beta}\, (r_2 + \alpha r_1)$ (Bmad's
  synrad3d_utils.f90, sr3d_emit_photon), i.e. $\langle x x' \rangle = +\alpha\epsilon$ instead of $-\alpha\epsilon$.
  In a copy of the ring without coupling and without vertical
  dispersion its added width is therefore only 0.43 to 0.50 of Kosen's at
  4 places on the wall, as expected with the sign of $\langle y y' \rangle$ reversed; with
  the sign corrected it agrees with Kosen to 0.5 % (8 runs of 1.1e6 photons,
  statistical error 0.1 to 0.5 %).
  In the ring with coupling and vertical dispersion the ratio is 0.60 to 0.95
  before and 0.91 to 1.04 after the correction. The part from the vertical
  emittance then agrees to 1 %; the rest is in the part from the energy
  spread: synrad3d draws the energy offset independently for the horizontal
  and the vertical dispersion. With one offset for both, the ratio is the
  same at all 4 places, 0.96 to 0.97 (the last 3 to 4 % are not explained).
  synrad3d also takes the curvature of every photon from the closed orbit,
  so the light of the quadrupoles does not grow with the beam size (Kosen:
  +28 % for the quadrupoles of this ring, 6e-5 of the total power). Without
  beam, the light emitted in the quadrupoles is 3.5 % higher in Kosen than in
  synrad3d (7e-6 of the total power; not investigated).
* Time for those 38 m, a plain pipe, one thread each: Kosen 23 s (12 s on 4 threads) and
  2.3 s for the sources, with no statistical noise; synrad3d about 24 s for 1.5e6 photons
  (statistical error of 0.9 to 3 % per 0.5 m bin). [benchmarks.md](benchmarks.md) compares the
  times with reflections.

### Differences found in an interaction region

On an interaction region of a real ring (outside the repository) one part of
the chamber received 3 % more light in Kosen than in synrad3d. Comparing
the light by its emission point showed two separate reasons:

* **Fringe ramps of bends with `FRINGE = 0`.** Some weak, short bends had F1
  set but FRINGE = 0. SAD then tracks and radiates a hard edge, and so does
  Kosen. The synrad3d build used there radiates the ramps of every bend with
  F1. With F1 comparable to the length $L$, this lowers the power by the
  factor $1 - F_1 / (3 L)$. `shinku.kosen.sources.with_bend_ramps`
  gives a table in which every bend with F1 > 0 has its ramps; the light of
  these bends then agrees with synrad3d within 1 %. A real magnet has the
  ramp, so this is the better choice for heat loads.
* **Slopes of photons emitted against s.** With `photon_direction = -1`
  synrad3d gives the photon the transverse momenta $(x', y')$ of the orbit and
  a negative longitudinal one, so that the photon starts with the slope $-x'$ instead of $x'$. The
  orbit slope, the angle in the fringe ramps and the
  correlation $\langle x x' \rangle$ of the beam are all reversed. Kosen with reversed
  slopes reproduces that result to 0.1 %, and synrad3d with the sign
  corrected agrees with Kosen within its statistics (0.4 %). Runs with
  `photon_direction = +1` are not affected.
* **Wall at a jump of the reference frame.** At the ends of a solenoid region
  the reference frame can move sideways by millimetres. Kosen puts the
  resulting step of the wall at that place. synrad3d joins the two
  neighbouring sections by a straight surface across the jump (after adding
  a section at the end of a bend that lies between them), so that the step
  becomes a slope of some centimetres to a metre. At grazing incidence this
  moves the light next to it: 1 % of the power of the neighbouring parts of
  the chamber, nothing on the beam pipe around the interaction point. With
  synrad3d's surface Kosen agrees with it within its statistics, in both
  rings compared. Neither is the real chamber unless the wall file has
  sections on both sides of the jump.
* **Input orbit.** In the lattice converted for synrad3d of one ring, the
  time patches in front of the cavities, which stand for SAD's `FSHIFT`, added
  up to 5 % too much. With the RF on, this changed the energy of the closed
  orbit and, through the dispersion, moved it sideways in the bends. The
  light of a bend then starts to hit the wall a little later, which showed as
  0.3 % less power on the chamber far upstream. In both programs the distance
  from the emission point to the wall agrees with the analytic value for its own
  orbit, and the mean photon energy of synrad3d's generator with theory
  (1e-5). With the patches scaled to `FSHIFT` the difference is 0.06 % (1.0
  standard deviation). When two programs are compared, compare their closed
  orbits ($x$ and $\delta$) first.
* **Light of the final quadrupoles and energy sawtooth.** Without reflections
  Kosen was 0.7 % higher on the chamber upstream of the interaction point of one
  ring (3.6 standard deviations) and 1.4 % on the beam pipe around the interaction
  point of the other (2.8). The reasons are the same in both:
  * Quadrupoles emit more through the beam size (see above): half of the difference
    in the first case, nearly all of the lasting part in the second. When Kosen is
    given the curvature of the closed orbit for all particles, as in synrad3d, the
    light of the final quadrupoles on the pipe agrees within 1 % (statistical error
    2 %).
  * Kosen takes SAD's closed orbit with radiation, whose energy changes along the
    ring (sawtooth), synrad3d an orbit without it. The orbits differ by some um and
    urad, which moves the edge of a shadow, and the sawtooth changes the beta
    functions, here by up to 8 % in the final quadrupoles. The real machine is
    corrected to its design optics, so the one with the sawtooth is not
    necessarily nearer to it.

  For a comparison like for like use `radiation=False` in both `export_lattice` and
  `beam_sigma`. The light of the bends then agrees within the statistical errors
  (0.1 % in the more accurate case).
* **Final quadrupoles against SAD with the full beam.** synrad3d cannot confirm the light
  that the beam size adds in the quadrupoles, so it was also compared, for both rings, with
  SAD: a Gaussian beam with the same emittances tracked through the final quadrupoles, with
  the photons recorded in `PhotonList`. The emitted power agrees within 0.1 % (statistical
  error 0.2 %), with the part added by the beam (4 % of the final quadrupoles in one ring).
  Only tails of the beam light the chamber behind the interaction point and the beam pipe;
  there Kosen is 1.4 % (2.5 standard deviations) and 2.6 % (3.9) higher than SAD, where
  the curvature of the closed orbit gives almost nothing or 20 % less. The cause of the
  remaining difference is not known. This holds with the photon angles of the exact formula
  and with two approximations of SAD's photon directions removed (`sources.md`); the
  `PhotonList` as it is puts 8 % more of this light than Kosen on the beam pipe.
* **Correction in Kosen.** The comparison also showed that `method="auto"` gave 7 % too
  little of the quadrupole light that reaches the pipe, which comes from particles far
  from the centre of the beam. Slices whose power changes little with the beam size used
  the average power for all particles; every ray now has the power of the particles that
  arrive where it does. It agrees with `method="montecarlo"` within the scatter of 2 %.
  Light of bends, and the total power, do not change.
