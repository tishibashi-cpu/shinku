---
myst:
  html_meta:
    description: "Calculate synchrotron radiation heat loads and temperature distributions in particle accelerator vacuum chambers using Shinku."
---

# Heat load and temperature

`shinku.kosen.heat` computes the steady temperature of chamber parts heated by
synchrotron light, `shinku.kosen.water` the heat transfer to cooling water.
A complete example with an invented ring and flange is
`examples/heat/gasket.py`. With pyamg large models are much
faster (`pip install shinku-sim[heat]`).

```python
from shinku.kosen.heat import CONDUCTIVITY, HeatModel, wall_load
from shinku.kosen.water import water_film

load = wall_load(hits, scene)            # s, x, y [m] and absorbed power [W]
                                         # hits: direct_light or reflect_light
m = HeatModel("box", cell=1.5e-3)        # x, y, z; or "cylinder": r, phi, z
m.add("gasket", CONDUCTIVITY["copper"], (0, 2e-3), (-0.02, 0.02), (0, 0.018))
m.add("flange", 320, (2e-3, 0.03), (-0.02, 0.02), (2e-4, 0.018))
m.contact("gasket", "flange", 3e4)       # [W/m^2/K]
m.channel(water_film(4.0, 6e-3, 10e-3).h, (0.016, 0.022), (-0.02, 0.02), (5e-3, 15e-3))
m.refine(0, 0.0, 2e-5)                   # small cells where the light is
m.heat(points, load.power)               # points: positions in the model
print(m.solve())
```

Lengths are in m, angles in rad, powers in W. Temperatures are rises above the
water. They are proportional to the beam current. The rise of the water itself
along the channel comes on top (`rise_per_watt` of `water_film`, times the
total power given to the water).

## Describing a part

* `add` places a block of one material; later blocks replace earlier ones where
  they overlap, `remove` takes material out. Blocks of one name are one part.
* `contact` gives the heat transfer coefficient between two parts that touch;
  without it they are one piece.
* `cool` cools the free faces on a plane, `channel` cuts a rectangular channel
  and cools its walls. `h=math.inf` fixes the temperature of a face. All other
  faces are insulated.
* `channel(..., fins=[(part, k, a, b, c), ...])` leaves fins standing in the
  channel. `section_film(flow, area, perimeter)` gives the heat transfer for
  such a cross section.
* The vacuum side is insulated, and so is the outside unless it is cooled: for the
  air, `cool(h, ...)` on the outer faces. Free convection and radiation together
  are typically 5 to 10 W/m²/K. This is little for copper with water close to
  the light, and can matter for parts that are far from the water.
* `mirror=1` halves the model at y = 0. It is right only if the light is
  symmetric as well: with a vertical orbit distortion it is not.
* The curvature of a wall is neglected in a "box" and exact in a "cylinder".
  Channels that follow a curve are approximated by blocks. Give a finite
  element program the powers of `wall_load` if the shape matters.

The conductivities in `CONDUCTIVITY` are typical values near 20 C, with their
sources in the module. Contacts are the least known input: vary them.

## Light to heat

The user turns the wall coordinates s, x, y into those of the model. `heat`
gives the power of each point to the nearest free face within `tol` (10 um).
Nothing is dropped silently: `outside` is the power of points outside the
model, `missed` that of points inside its limits but on no face, with a
warning.

`direct_light` represents the light by rays. For a temperature they must be
dense compared with the cells, otherwise single rays appear as hot spots:

* `h_res`, the distance of the rays along the wall, must be much smaller than
  $h / \theta$ to resolve a face of height $h$ that light at the angle $\theta$ to the wall
  meets, and `max_sub` large enough to allow it (per slice of the orbit);
* `n_power`, the number of directions out of the plane of the orbit (24 by
  default), is too small for cells below about a millimetre: use 100 or more,
  with a small `n_number`, and check that the temperature does not change;
* `select` limits the sources to the part of the orbit whose light arrives.
  **Find that part first with all sources**, with few rays: light from magnets
  further upstream may reach the same place.

With reflected light the noise of the macro-photons enters. Compare results
of different seeds.

## Looking at the temperature in 3D

`HeatResult.write_html(path, title=..., scale=1 / current, unit="K/A", marks={"sensor": (x, y, z)})`
writes one page that opens in any browser, without a network: turn the model, cut it
along the three axes, hide parts, show both halves of a mirrored model, and read the
temperature under the pointer. A mark behind the material is dotted and called
"hidden". Every cell has one colour; there is no smoothing.
If the axes of the model are left-handed (for example x outwards, y up and z along
the beam when outwards is to the left), give `left_handed=True`, otherwise the
picture is a mirror image. The page contains the shape of the model, so treat it like
the drawing. `write_vtk(path)` writes the same cells for ParaView.

## Method

Finite volumes on a grid of the three coordinates that follows all block
boundaries. The size of the cells is the smallest of `cell` and, for each
`refine`, its size plus `growth` (0.2) times the distance. The heat flow
between neighbouring cells is that of one-dimensional conduction between their
centres (logarithmic in r), in series with contacts and water films. Heat is
conserved to the precision of the linear solver (`balance`).

`solve` repeats the calculation with cells twice as large and gives the change
of the highest temperature (`grid_change`). At an edge that faces the light
the temperature converges slowly; refine there until the change is small.
`peak` gives the highest temperature at cell centres; `peak(surface=True)`
adds the half cell to the heated surface, for smooth heat only.

Not included: time dependence, thermal stress, radiation, temperature
dependent conductivity, and the depth in which hard photons are absorbed (all
heat enters at the surface).

`thin_shell` solves a thin cylinder heated at one edge, such as a step in a
pipe, with a Fourier series around it.

## Water

`water_film(flow_lpm, width, height)` uses Gnielinski's formulas of the VDI Heat Atlas for turbulent
flow with the viscosity and conductivity of water from IAPWS SR6-08(2011). It
warns below Re = 3000, where the heat transfer is uncertain. The formulas are in the
[theory](theory/heat.md#water).

## Cooling circuits and measured temperatures

`examples/heat/beam_pipe.py` goes through these steps for an invented pipe.

* `cooling.split_flow` divides the flow of a meter between parallel branches of
  `Piece`s (channels, hoses, bends) with the same pressure drop.
* `cooling.WaterLine` gives the temperature of the water along its way from the heat
  of `wall_load`; `cooling.coupled_water` does it for channels that exchange heat
  or lose it to the air.
* `cooling.flow_for_temperature` finds the flow at which the calculation gives a
  measured temperature. All other errors end up in this flow.
* `measured.rise_per_ampere` takes the rise per ampere from archived series with
  steady beam. `measured.follows_beam` compares the reading of a flow meter
  with and without beam: it should not change.
* `measured.surface_sensor` estimates how much too low a thermometer reads that
  touches the surface on one side and the air on the others.

Compare with an estimate by hand first: the rise of the water plus
`q / (h * perimeter)` for the heat q per length. It is a lower bound where
conduction spreads the heat unevenly over the channel.

### The chamber behind the flange

A thermometer near a flange also feels the chamber on the other side of the joint.
A model that ends at the flange face lets no heat through and is too warm: in one
comparison with measurements (outside the repository) the cooled bellows chamber
lowered the calculated rise by about a third. `bellows.CooledChamber` describes such a
chamber (flange, neck, body with a water channel around the aperture), and `attach`
adds it to a box model through a gasket. `examples/heat/bellows.py` shows it.

* Water from a circuit of its own: give its temperature to `attach`.
* Water in series, after the pipe: `water_in_series` finds its temperature from that
  of the water that leaves the pipe and the heat that crosses the joint. This can change
  the result a lot, because the warm water no longer cools the flange. The channel
  also adds a pressure drop (`section`, `ring.length` for a `Piece`), which lowers the
  flow of this branch.

The heat transfer of the gasket contact is an input and seldom known; vary it by a
factor of 10. Bolts, the air gap between the flanges and heat from light on the
chamber itself are left out.

What limits the comparison with a measurement is usually not the conduction:
the flow in each branch, the heat transfer coefficient (the correlation is for
long, smooth channels), the contact and position of the thermometer, and the
air. If the flow is known only from a meter for several branches, vary it.

## Checks

The tests compare with exact solutions: layers with a contact and a film, a
pipe wall, a heated strip on a plate, and the thin shell against the
cylinder model, a fin in a water channel, a long pipe with warming water (film,
wall and water by hand), the laminar and turbulent pressure drop, the division of
a flow between branches, the exchange of heat between channels, a thermometer on a
plate, and a chamber behind a joint (the contacts and the film in series). One test
goes from an invented bend to the temperature of a
gasket, whose power agrees with the arc whose tangents end on it.

On a gasket in a real ring (outside the repository), the temperatures agree
within 1% with those of an earlier independent program for the same synrad3d
photons. With the light computed by Kosen, the power on the gasket agrees with
synrad3d within the statistics of the latter (a few percent) and with the
analytic estimate, and the temperature within 4%.

## Parallel cooling channels

The Darcy friction factor in `shinku.kosen.cooling` uses 64/Re up to
Re = 2300 and the Haaland correlation from Re = 4000. In between, the
weight of the Haaland value increases linearly from zero to one. This
engineering approximation keeps the pressure drop continuous. Check
transitional-flow predictions against measurements for the channel in use.
