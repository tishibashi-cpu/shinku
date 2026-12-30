# Geometry: scenes, fine structures and wall files

All Kosen ray queries go through a `shinku.kosen.scene.Scene`. The same
scene is meant to serve the later stages (molecules in the pressure
calculation) and to be exported for other programs, so it is built for
three needs:

1. accurate surfaces where light and molecules hit (masks, steps, tapers);
2. fine structures that are small compared with the chamber but numerous:
   pumping screens (rows of small holes or slots in front of a pump port or
   antechamber, which keep beam-induced fields out of the pump while gas
   passes), RF shields, mesh screens;
3. surface identities (tags) for materials, pumps and output grouping.

## Scene

```python
from shinku.kosen.scene import Scene, Plate, HoleArray

sc = Scene()
part = sc.add_part(vertices, faces, tags="flange")      # local coordinates
sc.add_instance(part, origin, axes)                     # placed any number of times
sc.add_wall(wall)                                        # a Wall in the global frame
sc.add_plate(Plate(origin, axes, lu=0.8, lv=0.016, thick=0.002,
                   holes=[HoleArray("circle", u0=0.004, v0=0.004, pu=0.006, pv=0.008,
                                    nu=130, nv=2, a=0.002)],
                   tag_face="screen", tag_hole="screen_hole"))
hit = sc.trace(origins, dirs)    # t, object, prim, tag, u, v, normal
```

* **Parts and instances.** A part is a triangle mesh in its own frame with
  a tag per triangle; an instance places it by a rigid frame. Repeated
  components are stored once (two-level bounding volume hierarchy: a tree
  over the objects, a tree over each part's triangles).
* **Perforated plates.** A plate (rectangle lu by lv, thickness `thick`)
  with rectangular arrays of holes: circles, slots (straight part plus
  round ends) or rectangles, through the thickness. Holes are not cut into
  triangles: at a hit on a face the hole around the point is found by
  rounding to the array, and a ray inside a hole either leaves through the
  other face or hits the hole's wall (a cylinder or prism of the plate's
  thickness), exactly. A screen with tens of thousands of holes costs one
  object, has no polygon error, and keeps the transmission of thick holes
  (direct flight through a cylinder of length $L$ and radius $R$: $1 + \frac{x^2}{2} - \frac{x}{2} \sqrt{x^2 + 4}$, $x = L/R$, reproduced
  in the C++ tests).
  The plate's four narrow sides are not surfaces (plates are joined to
  other walls there). Several arrays per plate allow groups of holes with
  gaps between them.
* **Tags.** Names mapped to integers; hits return the tag of the surface
  (for a plate, faces and hole walls have their own tags). Physics attaches
  properties to tags (reflectivity, sticking probability, desorption
  yield, heat-transfer boundary).
* **Unions.** Volumes that together form one chamber (synrad3d's
  sub-chambers): hits on a member's wall that lie inside another member
  are skipped and the ray continues.
* **Normals** of hits point to the side the ray came from (the vacuum side).

`Scene.to_mesh(n_arc)` expands everything into triangles, with each plate
as a closed solid (holes as polygons of n_arc corners, shared points
between neighbouring cells so the mesh is watertight).
`write_stl` and `write_obj` (one group per tag) export it, e.g. to inspect
it in a CAD viewer or to hand a local region with its fine structure to a
field solver that needs real geometry. The tests check that the explicit
mesh converges to the exact plate as $1/n_\mathrm{arc}^2$.

`direct_light` takes a `Scene` (or a `Wall`); its hits carry the object,
the tag and the surface coordinates, and `Hits.per_tag(scene)` sums power
and photon rate per tag.

## synrad3d wall files

`shinku.kosen.wall3d.Wall3D` reads `&place` / `&shape_def` files,
implemented from the format description in the synrad3d and Bmad manuals:
mirror symmetries, circular and elliptic arcs (centre nearer to the origin
for positive radii, farther for negative), single-vertex ellipses and
rectangles, `r0` and `absolute_vertices`, sub-chambers with `START`/`END`.

Not everything synrad3d accepts is read. `&multi_place`, `&subchamber_branch`
and a sub-chamber that runs across the end of a ring (its `END` before its
`START`) stop with an error; the `surface` of a section is ignored with a
warning, since a calculation has one surface for the whole wall. The wall
is not continued from the last section of a ring to the first. `&fast_slow`
only speeds up synrad3d and is not needed. Everything that `Wall3D.write`
writes is read by synrad3d.

One difference remains in the meaning of a file: where a sub-chamber ends
exactly at a step of another one, synrad3d closes it with a wall, while here
its end is open. Let the two overlap by 0.1 mm, as the synrad3d manual
advises; `check_wall` points such places out.

`Wall3D.to_scene(table, s_range=...)` builds one mesh per sub-chamber tube
in SAD's global frame and registers the union. Each ring of points lies on
the exact outline of its section (arcs sampled every 2 degrees, plus a
uniform grid of `n_theta` angles); neighbouring rings are joined so that
the tube is closed. Between sections the surface is synrad3d's: at a polar
angle about the linearly interpolated origin, the radius is interpolated
linearly in s. Two triangles per quadrilateral depart from this ruled
surface where the two outlines change differently between neighbouring
angles; intermediate rings keep the departure below `tol_shape` (default
0.2 mm, the order of the precision of wall files made from CAD). Inside
bends, rings are added so that the straight bands follow the curved
reference orbit within `tol` (default 10 um). Where the reference frame
jumps (the ends of a solenoid region in SAD, where it changes from the design
orbit to the solenoid axis) the wall, which is given relative to the frame,
has a step at that place, closed by a ring on each side. The wall's own coordinates
(s, x, y) of any hit come from `scene.interpolate("sxy", ...)`. For a ring,
`s_range=(-40, 40)` takes the piece across its start (s < 0 is s plus the
circumference). `! joint = s, "name"` comments, kept by reading and writing,
mark the flange joints ([post.md](post.md)).

Comparison: on an interaction region of a real ring (outside the
repository), the direct light of the beam line upstream of the interaction
point, without beam size, agrees with synrad3d without reflections (2e7
photons) on the beam pipe around the interaction point (0.1%), on a small
step facing the beam (0.8%, 0.6 sigma) and on a taper (0.3%). One part of the
chamber upstream of the beam pipe first differed by 3%; the reasons are
understood ([direct.md](direct.md), "Differences found in an interaction
region"), and with the same conventions in both programs it agrees to 0.1%.
Reading and meshing the wall take about a second, the direct
light 20 s (4 threads).

## Coordinates: which way is up?

**Every x, y and s in Shinku, in the input and in the results, is that of
the SAD lattice.** (x, y, s) is right-handed and relative to the reference
orbit; the beam runs along s, or against it (`reverse=True`). In SAD, a positive `ANGLE` bends towards
-x, and with SAD's default orientation of the global axes (zeta = -y; zeta
is usually taken as the height) **+y points down** and +x to the right, seen
along +s. CAD drawings mostly have +y up.

| | right, seen along +s | up | right-handed? |
|---|---|---|---|
| usual SAD lattice, Shinku, wall files for it | +x | -y | yes |
| CAD model with +z along s and +y up | -x | +y | yes |
| a drawing with +y up and +x to the right, seen along +s | +x | +y | **no** |

SAD knows no gravity, so the lattice alone does not prove which way is up:
one whose bends go to the other side may have been written with +y up. Check
it with a vertical bend or a known asymmetric part of the ring.

Converting a chamber:

* **STEP**: `read_step(path, start, end, up=...)` converts. `up` is the
  direction in the model that points up in the real chamber, (0, 1, 0) by
  default;
* **DXF**: `read_outline(path, seen="+s")` converts. `seen` tells whether the
  drawing shows the section looking along +s or against it (`"-s"`), and
  `up` what is up in the drawing (`"+y"` by default);
* **numbers typed by hand**: from the CAD model of the table, (x, y)
  becomes (-x, -y); from a drawing seen along +s only the sign of y changes.

The word `up` always means up in the real chamber. For a lattice whose +y
points up give `lattice_up="+y"` to the two functions above and `up="+y"` to
`WallBuilder` and `shinku-wallview`.

Bmad and Xsuite also use right-handed coordinates in which a positive bend
angle bends towards -x, but by convention with +y up, so that positive angles
run clockwise seen from above. A lattice converted from SAD that keeps its x, y
and angles keeps +y down as well, and the same wall file fits. For a lattice
written with +y up, both x and y of the wall change sign.

Changing the sign of y in the lattice frame alone would make it left-handed,
where skew fields, solenoids and rotations change sign. This is why the
calculation keeps the lattice's frame and only the pictures are turned.

Say which way is up with `WallBuilder(up="-y")` (or `"+y"`). This changes no
number. `write` puts the meaning of the coordinates and `! up = -y` at the top
of the wall file as comments, which synrad3d ignores and `Wall3D.read`
reads back; for a file from elsewhere, add that line by hand. `write` warns
if the chamber is not symmetric about y = 0 and `up` is not given.

## Looking at a wall

```bash
shinku-wallview chamber.wall3d                       # writes chamber.wall3d.html
shinku-wallview old.wall3d --up=-y                   # a file that does not say it
shinku-wallview new.wall3d --compare old.wall3d --range 10 20 -o new.html
shinku-wallview ring.wall3d --range -4 4              # both sides of s = 0 in a ring
```

or `shinku.kosen.view.write_html("w.html", wall, other)` with `Wall3D` objects
or files. The result is one HTML file for a browser, without other files or a
network connection. It contains the wall: treat it as confidential if the
wall is.

A range may start below 0. The part of a ring before s = 0 is at the end of
the wall file, and is shown at s - length, so that both sides of an
interaction point at s = 0 are seen together. The length is the s at which the
main chamber ends; a wall whose main chamber starts at s = 0 is taken as a
ring. There is a warning if the range goes beyond the wall.

The page shows

* cuts along the beam from above and from the side, at any y and x;
* the cross-section at any s, and from section to section with the arrow
  keys, with both sides of a step;
* the chamber in 3D, opened at the side or the top, with long parts
  shortened (the factor is given);
* the problems found by `check_wall`; a click goes to the place;
* with a second wall, its outline over the first, the largest distance
  between the two outlines along s and a list of the places where it exceeds
  `--tol` (0.05 mm). The distance is taken between neighbouring sections
  (`view.compare`), so a step that has moved along s shows over the length
  by which it moved.

All pictures have up at the top and show the directions of +x and +y; the
numbers are those of the file (minus the length of the ring, where s is
negative). The side chambers are drawn joined with the
main one, as the calculation sees them. A line between them means that they
do not overlap. Reference orbits are drawn straight.

## Building a wall

`shinku.kosen.builder.WallBuilder` places cross-sections along the
reference orbit and gives a `Wall3D`, which goes into a scene or is written
as a synrad3d wall file, so that both programs use the same chamber:

```python
from shinku.kosen.builder import WallBuilder, circle, cut, racetrack, rectangle

race, tube = racetrack(0.045, 0.025), circle(0.03)          # half sizes [m]
w = (WallBuilder(up="-y")                                   # +y points down, see above
     .pipe(0, 10, race)
     .taper(10, 10.5, race, tube)
     .pipe(10.5, 60, tube))
# a mask 5 cm long that leaves x < 25 mm, 0.3 m ramp before it, step after it
w.modify(8.0, 8.05, lambda q: cut(q, x_max=0.025), ramp=(0.3, 0.0))
w.shift(20, 21, dx=(0, 0.004)).shift(21, 60, dx=0.004)      # move the chamber
w.insert(30, 31, [(0.1, circle(0.02)), (0.9, circle(0.02))])  # replace a part
slot = rectangle(0.03, 0.006, center=(0.055, 0))            # antechamber
tip = rectangle(0.008, 0.004, center=(0.015, 0))            # its ends, inside the pipe
w.side_chamber("ante", [(12, tip), (12.5, slot), (15, slot), (15.5, tip)])

for problem in w.check(length=60):
    print(problem)
wall = w.write("chamber.wall3d", length=60)                 # also returns the Wall3D
scene = wall.to_scene(table)
```

* **Shapes**: `circle`, `ellipse`, `rectangle` (with rounded corners),
  `racetrack`, `polygon` (either direction), and `shifted`, `cut`, `inset`
  (moved inwards all around, such as a gasket that stands out) and
  `interpolated` of any shape. Circles, ellipses and rounded corners stay
  exact; `cut` and `interpolated` between different shapes give polygons
  within `tol` (10 um; coarser if more than 99 vertices would be needed).
* **Steps**: two sections at one place, in the order of the calls. `insert`
  and `modify` keep the chamber outside their range, cutting a taper there
  if needed.
* **Checks** (`check`, also `check_wall` for a file that was read): vertices
  in the right direction, every point of the outline visible from the
  origin (the format needs it), arcs that reach their vertices, the main
  chamber covering the whole length, side chambers that do not touch the
  main one or have an end through which light can leave. `write` refuses a
  wall with errors; warnings are for the user to judge.
* `WallBuilder.from_wall(Wall3D.read(path))` continues from an existing file.

A shape whose outline is not visible from one point, such as a pipe with an
antechamber behind a slot, is built as a main chamber and side chambers
that overlap it. Perforated plates and other fine parts are added to the
scene, not to the sections.

Comparison: a wall with a taper, a ramped mask, a mask with steps, shifted
parts, an insert and an antechamber on each side was written for the invented
test ring and read by synrad3d without errors. The direct light in each of
these parts agrees within the statistics of synrad3d (three runs of 1e6 photons,
0.2 to 2% for all but the smallest areas). The narrow edge at the entrance
of the antechamber needs finer rays (`h_res` of 0.2 mm) and `tol_shape`
of 10 um to converge. The first metres differ by 3%, all from light of the
first bends, where synrad3d treats fringes that overlap a neighbouring
bend as hard edges; this does not depend on the wall.

## Cross-sections from drawings (DXF)

`shinku.kosen.dxf` (needs ezdxf, `pip install shinku-sim[cad]`) reads the
outline of a cross-section from a CAD drawing:

```python
from shinku.kosen.dxf import read_outline, read_shape

pipe = read_shape("pipe.dxf")                        # one shape, named "pipe"
jaws = read_outline("collimator.dxf", unit="mm", axis=(120, 80), layers="VACUUM",
                    seen="+s")                       # drawn looking along +s, up at the top
w.insert_pieces(32, 32.3, jaws.pieces("jaws"))       # main and side chambers
```

* Lines, arcs, circles and polylines, in any order and also in blocks, are
  joined to closed outlines and stay exact; ellipses and splines become
  lines within 1 um. If nothing closes, the error lists the open ends, and
  `join` sets the gap that is bridged (1 um). Of several outlines around the
  beam axis the innermost is taken (`which="outer"` for the other).
* The unit is the one stored in the file. Many files have none, and then
  `unit` must be given; it is not guessed.
* `axis` is the beam axis in the drawing. `seen` and `up` tell how the drawing
  lies in the lattice ("Coordinates" above). Without `seen` its x and y are
  kept, with a warning if the section is not symmetric.
  `Outline.transformed` turns, mirrors and moves.
* **Pieces.** An outline that cannot be seen as a whole from the beam axis,
  such as the narrow gap of a collimator between two wide chambers, is
  cut along vertical or horizontal lines through its corners (or given
  lines, `x=` or `y=`) into a main shape and side shapes, each visible from
  its own origin. One cut on each side of the axis is made at most.

Comparison: three invented collimators drawn as DXF were placed on the
test ring. The direct light on the faces of the steps, inside and behind
each collimator agrees with synrad3d (three runs of 1e6 photons) within
1.6 standard deviations, 1% to 4%.

## 3D models (STEP)

`shinku.kosen.step` (needs cadquery-ocp, `pip install shinku-sim[step]`)
reads solids from a STEP file:

```python
from shinku.kosen.step import read_step

part = read_step("jaws.stp", start=(0, 0, 0), end=(0, 0, 400), up=(0, 1, 0))
w.insert_profile(32, part.profile(tol=2e-5), "jaws")     # cross-sections
part.add_to_scene(scene, table, 32, tags="jaws")         # or the surfaces
```

`start` and `end` are two points of the model [mm] on the beam axis, in the
direction of s, and `up` is the direction in the model that points up in the
real chamber. The cross-sections come out in the x and y of the lattice, for
which up is -y unless `lattice_up="+y"` is given ("Coordinates" above). The
axis is straight. The solids are the vacuum, or with `kind="metal"` the
chamber around it, which must be closed around the axis. Solids that touch
are joined. Files with surfaces only are not read.

* **Cross-sections** (`profile`), for a wall that can also be written for
  synrad3d. The model is cut perpendicular to the axis at all its corners
  and at least every `max_step` (20 mm) between them, and then wherever the
  interpolation between two cuts misses the cut in the middle by more than
  `tol` (20 um). Cuts that interpolation reproduces are left out again.
  Straight edges and circles stay exact, and other smooth curves become
  arcs within 1 um. Side chambers are cut off as for DXF outlines. A change
  over less than `min_step` (0.2 mm) becomes a step, with a warning unless
  the model has a step there; use 1 mm where steps are tilted against the
  axis, as between pipes that cross at an angle. A detail without corners
  that is shorter than `max_step` can be missed. 0.25 m of a complicated
  model take from seconds to a few minutes; run long models in pieces.
  `Profile.warnings` tells where the sections are not the model:
  - pockets that pieces cannot describe (hooked slots) and objects that
    stand free in the vacuum (buttons of beam position monitors) are
    replaced by what is visible from the axis; use the surfaces there;
  - solids whose surfaces do not quite meet cannot be cut exactly. Their
    triangles are cut instead, which close, or a place up to 0.1 mm away.
* **Surfaces** (`add_to_scene`, `mesh`): the CAD faces as triangles within
  `tol`, for shapes that sections cannot describe (ports, an object that
  stands free in the vacuum). `tags` may be a function of a face's middle,
  normal and area. The plane faces at both ends of the axis are left out,
  so that the beam can pass; leave a gap in the rest of the wall for the
  part, with the same cross-section at its ends (or add the step faces as a
  mesh).

`check_wall` may warn of open ends where a side chamber of a profile begins
on a slanted wall. The opening there is a slit of the size of `tol`; the
light lost through it is in `lost_power` (1e-6 of the light in the
comparison below).

Comparison: an invented collimator with slanted jaws, drawn as STEP, was
placed at three positions of the test ring. The direct light in its mouth,
taper, gap and exit, and behind it, agrees between the sections, the CAD
surfaces (0.5% or better) and synrad3d with the same sections (three runs of
1e6 photons, within 2.0 standard deviations, 0.7% to 4%).

The sections were also compared with those of an independent tool for a real
interaction region with two crossing pipes and a damaged solid. The radii agree
to 5 to 7 um (median). The places that differ are close to steps and to the
junction of the pipes, and in the damaged solid, where a check of points against
the solids supported the sections made here.

## Beam size and narrow targets

With the beam size (`beam=` in `direct_light`), a narrow target that sees
light from a short part of the orbit (the step above) used to converge
slowly with the number of beam particles (3 % between sequences at 128 per
slice). The deterministic beam quadrature ([direct.md](direct.md)) traces every
ray displaced to several points of its displacement at the wall. With
Gauss-Hermite nodes (`beam_nodes`), the result on the step changes by 0.5 %
from 3 x 3 to 7 x 7 nodes, does not
depend on a seed, and agrees with synrad3d within its statistics; the rest
of the region agrees with the particle method to 0.1 %. The default (8
rays from a lattice, `beam_rays`) agrees with 7 x 7 nodes to 0.5 % on the step.

## Next

* Exact ruled bands between wall-file sections (ray / bilinear patch
  intersection in C++), instead of refined triangles: exact synrad3d
  surface at a fraction of the memory for whole rings.
* Curved perforated plates (screens on round chambers), staggered hole
  arrays, woven meshes.
* Surface properties per tag, used by reflections , heat load
  and pressure.
