---
myst:
  html_meta:
    description: "Simulate photon-stimulated desorption, gas loads, molecular flow, and vacuum pressure in particle accelerators using Shinku's Kiryu module."
---

# Kiryu: gas from the wall and pressure

`shinku.kiryu` computes the steady pressure of rarefied gas in the same 3D wall that
Kosen lights: photon flux -> photon-stimulated desorption -> pressure, also at the beam.

```python
from shinku.kiryu.patches import Patches, close_ends, exchange
from shinku.kiryu.desorb import photons_on, psd
from shinku.kiryu.gas import YIELDS
from shinku.kiryu.solve import Kiryu, view
from shinku.kiryu.axis import on_orbit

light = reflect_light(hits, scene, surface)              # Kosen, scene from Wall3D.to_scene
close_ends(scene)                                        # after the light is computed
p = Patches(scene, s_edges, n_angle=8)                   # the wall cut into patches
photons = photons_on(p, light, sources, table, e_min=10)
gas = psd(p, photons, YIELDS["copper"], ampere_hours=1000, current=1.0)

k = Kiryu(exchange(p, 4096))                             # geometry: once
k.add_pump("port", p.select(s=(2.0, 2.1), angle=(60, 120)), speed={"H2": 0.3, "CO": 0.1})
k.add_pump("strip", p.select(tag="neg"), sticking={"H2": 0.008, "CO": 0.7})
s = k.solve(gas["CO"], "CO")
at_beam = s.pressure_at(view(p, on_orbit(table, z)))     # [Pa]
```

For chambers without a lattice, conductances and the command `shinku-kiryu` see
[chambers.md](chambers.md). `shinku.kiryu.plots` draws both: `plot_pressure({"CO": (z, at_beam)})`,
`plot_wall_map(p, s.pressure)`.

SI units: speeds in m³/s (1000 l/s = 1), pressures in Pa. Other units: `shinku.kiryu.units.convert`
(`convert(5e-9, "mbar")` gives Pa) or `shinku-kiryu convert 5e-9 mbar`.

Many sources, few places: `r = k.response(view(p, points, 1024), "CO")` has one row for each point
and one column for each patch, and `r @ gas["CO"]` is the pressure there [Pa] for any gas load. One
solution per point is enough to try thousands of yields, or to fit yields to gauges.

## Pressure along the beam

```python
from shinku.kiryu.profile import beam_pressure, curve, pressure_on

b = beam_pressure(table, p, {"H2": s_h2, "CO": s_co}, z)    # on the closed orbit, z in m
b.pressure["CO"], b.total                                   # [Pa]
b.density["CO"]                                             # molecules / m^3
b.average(), b.average(weight=beta_y)                       # over s, plain or weighted
b.equivalent({"H2": 0.45, "CO": 1.05})                      # reading of an N2 gauge there
b.write_csv("orbit.csv")                                    # s, x, y, X, Y, Z, p, n
c = pressure_on(p, {"CO": s_co}, curve(points, step=0.01))  # any other curve
```

The table holds what a lifetime from scattering on the gas needs. The loss rate of a
particle is $c \sum_g \langle n_g(s)\, \sigma_g(s) \rangle$, the average taken over the ring; for a cross section
that grows with the beta function use `weight`. For a ring, `average(period=C)` closes the
gap between the last place and the first. Cross sections and lifetimes are not computed here.

Long rings: the line in one dimension (`shinku.kiryu.line.Line`, `ring=True` for a closed one)
takes photons, pumps and conductances per cell and solves a ring in milliseconds; put its
pressures into a `Profile(s, {gas: p})` for the same tables and averages. Its gas can be photon-stimulated (`gas`,
`source`), thermal (`outgassing`) or come from spaces beside the beam channel (`side`):
[Thermal desorption](#thermal-desorption).

## Method

Molecules are not followed from birth to pump. The wall is cut into patches, and rays
with the cosine distribution give the matrix $G_{ij}$ = (area of $i$) × (probability that a molecule leaving $i$ lands next on $j$). The rate $x_j$ of
arrivals per area then solves

$$A_j x_j = \sum_i G_{ij} \left( \frac{q_i}{A_i} + (1 - c_i)\, x_i \right)$$

with the gas $q_i$ from each patch and the part $c_i$ of the arriving molecules that is
pumped. This is the angular coefficient (view factor) method.

- The matrix depends on the geometry only. Another gas, pump, yield or beam dose costs one
  linear solution, and gases that are hardly pumped cost no more than others.
- Conductances of pipes, tapers and side chambers need no input: they are in the matrix.
- $G$ is made exactly symmetric and its rows define the areas. So a chamber without
  pumps has one pressure everywhere, and what is released is pumped, to rounding error.
- Inside the chamber, `view` looks from a point in all directions. The density is the mean
  of $4 J / v$ over the directions, $J$ being what leaves the wall seen there per area. That
  is the pressure at the beam; the pressure of the nearby wall is not used for it.

Pressures are those of a gas at the wall temperature with the density found.

## Cells

`s_edges` are the cells along the chamber, `n_angle` the cells around it. Steps and the two
sides of masks are kept apart, as are surface tags and objects. The gas leaving a patch
is taken as uniform on it, which makes a chain of coarse cells conduct too well: in a tube
the transmission is 1.5% too high with cells of half a radius, 0.4% with a quarter,
0.1 to 0.2% with an eighth. The error falls about with the square of the cell length.
Random errors are smaller: 4096 rays per patch give about 0.1% there.

## Pumps

`select` picks part of the wall by s, angle, tag, orientation (`kind`) and chamber.

- `speed`: for each gas, relative to the pressure of the gas arriving at that surface: an
  effective speed at the wall of the chamber, for a port behind a screen. An error is
  raised when the surface is too small for it.
- `sticking`: part of the arriving molecules that stays, for getters.

## Ports

The effective speed of a pump behind a screen with slots comes from the geometry of the
port (`shinku.kiryu.port`), a small scene of its own: $u$ along the chamber, $v$ across, $w$ from
the inner face of the screen towards the pump.

```python
from shinku.kiryu.port import Port, Section, add_housing, add_screen, slots
from shinku.kosen.scene import Scene

sc = Scene()
holes = slots(length=8e-3, width=4e-3, pitch_u=10e-3, pitch_v=7e-3, n_u=9, n_v=9)
add_screen(sc, holes, thickness=5e-3, size=(0.12, 3.14 * 0.045), radius=0.045)
add_housing(sc, -0.02, [Section("rectangle", (0.09, 0.09), 0.07),
                        Section("circle", 0.15, 0.10)], bottom="pump")
port = Port(sc, speeds={"pump": {"H2": 0.8, "CO": 0.4}})   # nominal speeds [m^3/s]
r = port.speed(["H2", "CO"])                               # r.speed, r.error
k.add_pump("port", p.select(s=(2.0, 2.09), angle=(50, 130)), speed=r.speed)
```

- Openings: rectangles, slots with round ends, circles; the screen is flat or bent around a
  round chamber (the openings then point to its axis). Several arrays may be combined.
- The housing is a row of round or rectangular pieces. `add_panel` puts getter strips in it.
  Any other mesh may be added to the scene, with its own tag.
- `pumps={tag: sticking}` for getters, `speeds={tag: {gas: m^3/s}}` for a pump of known speed,
  spread over its inlet.
- `sticking=1` right behind the screen gives the limit set by the openings.
- Molecules are followed from the openings until they are pumped or return. One run gives all
  gases; 60,000 molecules take seconds and give about 0.5%.

The speed refers to the gas arriving at the screen, as in `add_pump`. In the chamber the
port is a surface that pumps evenly: choose the part of the wall that the openings cover.
The speed "at the beam" quoted for a port, $Q / p$ on the axis of a short closed piece of
chamber, follows from `solve` with that piece.

## Gas

`psd` takes yields against photons per metre of chamber, as they are measured: all the
photons in a cell of s over its length. `width=` uses the photons per area times a
width instead. `YIELDS` holds straight lines read from figures of a talk
(see `gas.py`); use measured yields of your own material where there are any. Yields refer
to absorbed photons ([photons.md](photons.md)).

## Thermal desorption

Gas that the wall gives off by itself is added to the photon-stimulated part; it grows when
the beam heats the wall (`shinku.kiryu.thermal`):

```python
from shinku.hamon.loss import bunch_heating, wall_loss_factor
from shinku.kiryu.desorb import outgassing
from shinku.kiryu.thermal import Outgassing, fit_current

water = Outgassing(rate=1e-9, energy=66e3)                 # Pa m^3/(s m^2) at 293.15 K, J/mol
q = outgassing(k.exchange, water(t_wall))                  # t_wall [K]: a number or per patch
s = k.solve(q, "H2O")                                      # photon part: added in the same way

w = bunch_heating(1.0, 1000, f_rev, wall_loss_factor(0.045, 6e-3))     # [W/m]
f = fit_current(current, pressure, bunches, group=week)    # measured pressures
f.photon, f.thermal, f.share(1.0, 1000)
```

In one dimension (`Line`), with the inner circumference of the duct and closed spaces beside it:

```python
from shinku.kiryu.line import Line

line = Line(edges, duct, ring=True).pump(0.1, (0, 3000))   # one gas
line.outgassing(1e-9, 0.7)                                 # Pa m^3/(s m^2), circumference [m]
line.side("jaw", 120.0, conductance=5e-3, gas=1e-8)        # m^3/s, Pa m^3/s
p = line.solve()
line.side_pressures(p)                                     # {"jaw": Pa}
```

- A side space without a pump gives all of its gas to the line, whatever the conductance; the
  conductance sets the pressure in the space itself, $p + q/C$. Without gas of its own it has the pressure of the line.
- The gas load of a warmer wall is `Outgassing(...)(temperature)` in both dimensions. A rise of
  the pressure with the beam contains only what the beam adds to the outgassing.
- `Outgassing` is first-order desorption from a wall whose coverage does not change:
  $\exp[-\frac{E}{R} (\frac1T - \frac1{T_0})]$. The gas load at the reference temperature and $E$ must be known.
  Temperatures come from `shinku.kosen.heat`, from thermocouples or from an estimate.
- `bunch_heating` is $k I^2 / (N_b f_\mathrm{rev})$. `wall_loss_factor` gives $k$ of the wall currents in a
  smooth round pipe; bellows, gaps and collimators need a loss factor of their own ([hamon.md](hamon.md)).
- `fit_current` splits measured pressures into a base, a part $\propto I$ and one $\propto (I^2 / N_b)^2$,
  after Suetsugu et al., Phys. Rev. Accel. Beams 26, 013201 (2023). The shape alone does not
  tell the process: electrons that hit the wall, or gauges at their lower limit, also give
  a rise faster than the current.
- The pressure counts molecules at one temperature (see Limits); only the gas load changes.

## Limits

- Steady state, free molecular flow, diffuse re-emission, one temperature.
- Pump speeds do not fall with the amount pumped.
- No desorption by ions or electrons. For ions in one dimension: [Studies](research.md#ions-and-a-warm-wall).
- Perforated plates (`Plate`) are not cut into patches: use a port.
- The two ends of the scene reflect: place them away from the region of interest.
- Pressures follow the yields, which differ by factors between chambers.

## Validation

- Transmission of cylindrical tubes, length / radius 1 to 20: within 0.2% of the numerical
  solution of Clausing's equation (R. J. Cole, 1977) with cells of radius / 8.
- Pressure near the axis of a tube with a source at one end and a partly sticking surface at
  the other, against 720,000 molecules followed one by one in an exact cylinder by a separate
  program: -1.1%, -0.4%, -0.2% on average with cells of r/2, r/4, r/8.
- Ports: a round hole against Cole and a long slot against Berman (1965), within the
  statistics (0.5%). For weak pumps the speed goes to the nominal one.
- A short closed pipe with a strong pump behind a bent screen, followed molecule by molecule
  in the complete geometry: the pressure on the axis with the port as a pumping surface is
  2-3% higher. Finer patches do not change this; a thinner screen makes it smaller. The
  molecules do not arrive with the even cosine distribution that the port assumes, which
  matters most for deep openings that take a large part of what arrives.
- Published speeds of two ports behind the same slotted screen (four gases). The length of
  the openings is not published: one plausible value gives all of them within 3%, others are
  up to 17% higher.
