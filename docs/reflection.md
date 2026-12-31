---
myst:
  html_meta:
    description: "Model synchrotron radiation reflections from accelerator vacuum chamber surfaces using Monte Carlo ray tracing in Shinku."
---

# Reflected light

`shinku.kosen.reflect` follows the synchrotron light that the wall reflects.
Only the light after the first reflection is Monte Carlo.

```python
from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.reflect import Surface, reflect_light

hits = direct_light(src, table, scene, current=1.0)           # docs/direct.md
copper = Reflectivity.from_layers(Layer("Cu", 8.96))          # density in g/cm^3
surface = Surface(copper, sigma=0.2e-6, corr=5.5e-6)          # roughness [m]
result = reflect_light(hits, scene, surface, n_photons=1_000_000)
power, photons = result.per_triangle(n_triangles)             # absorbed [W], [1/s]
```

`surfaces` can be a dictionary from surface tags to `Surface` objects, with
"default" for all other tags; `Surface(None)` absorbs everything.

## Reflectivity

`Reflectivity.from_layers` computes the Fresnel reflectivity of a substrate
with optional thin layers (Parratt's recursion) from the atomic scattering
factors $f_1$, $f_2$ of Henke, Gullikson and Davis, on a fine grid in energy and
grazing angle, averaged over the two polarizations. The scattering factors
are not part of this repository: they come with the package `periodictable`, which is installed with Shinku, so no
connection to the internet is needed. A file in `~/.cache/shinku/henke` (or `$SHINKU_CACHE/henke`), such as `cu.nff`
from the web site of [CXRO](https://henke.lbl.gov/optical_constants/asf.html) (LBNL), is used before those of the package. A directory
with the files, or a function, can be given instead (`factors=`).

`Reflectivity.read_synrad3d` reads synrad3d's reflectivity files. The files
distributed with synrad3d that were checked (bare Cu; 10 nm C on Al) agree
with `from_layers` to about 0.001 above 1 keV and at grazing angles up to a
few degrees. At low energies and larger angles they are lower, because they
hold the reflectivity for p polarization (the bare Cu table agrees with the p
polarization computed here within 0.002 at 30-300 eV and 1-10 degrees, where the
table has nodes).

Tables are interpolated in $\log R$ over the angle (a monotone cubic) and linearly over
the energy: they are coarse where $R$ falls steeply.

Below the lowest energy (30 eV by default) the reflectivity of that energy
is used, and above the highest one that at the same product of energy and
angle.

## Roughness

`shinku.kosen.roughness` implements the scalar Kirchhoff theory of G. Dugan
and D. Sagan, Phys. Rev. Accel. Beams 20, 020708 (2017), from the formulas
of the paper: a reflected photon is specular with the probability $e^{-g}$, $g = (4\pi\sigma \sin\theta / \lambda)^2$, and otherwise diffuse. For $g \gg 1$
the diffuse distribution is that of mirror facets with Gaussian slopes of
rms $\sqrt2\, \sigma / T$ per axis, seen by the photon with a weight
proportional to their projected area. It is sampled directly, without
tables or fits. For $g < 100$ the full series (their eq. A97) is sampled with
a short Metropolis chain. The tests compare the density with the published
formula, and moments of the sampled directions with numerical integrals.

Limits of this model, as in that paper: the reflection probability is that of
the smooth surface at the nominal grazing angle, also when the slopes of the
surface are larger than this angle; no shadowing or multiple scattering on
the surface. The facet model below includes them.

Synrad+ replaces the diffuse distribution by two Gaussian angles around the mirror
direction. At grazing angles below the slopes this gives more light far down a pipe;
[benchmarks.md](benchmarks.md), "Published curves of synrad3d and Synrad+".

## Facet model

`Surface(copper, sigma=..., corr=..., model="facet")` removes these limits
in geometrical optics (`shinku.kosen.facets`); the default stays
`model="kirchhoff"`, the model above, which is the one to use in comparisons
with synrad3d. The input is the same, $\sigma$ and $T$. A photon is specular with
the probability $e^{-g}$ as before. Otherwise it is followed on a surface of
mirror facets with Gaussian slopes of rms $a = \sqrt2\, \sigma / T$ per axis:

* the facet is chosen with its area projected on the ray, and the
  reflectivity is that at the local grazing angle on the facet;
* the reflected ray leaves or meets another facet with the probability of
  Smith's shadowing function (IEEE Trans. Antennas Propag. 15, 668 (1967)),
  in the random walk of Heitz et al. (ACM Trans. Graph. 35, 58 (2016)).

$\sigma$ and $T$ act on the diffuse light only through their ratio; $\sigma$ alone
sets the specular part. The mean reflectivity of the rough surface is
tabulated once per `Surface` (a few seconds) and used for the absorbed power
of the first hit, which stays without noise except that of the table
(absolute error of the reflectivity about 0.001). `Surface.effective(E,
angle)` gives it.

When the slopes exceed the grazing angle the mean reflectivity is much
lower than that of the smooth surface: for copper with $a = 0.1$, at 10 mrad,
0.50 instead of 0.95 at 100 eV and 0.04 instead of 0.75 at 1 keV.

Check: rays traced on seven explicit Gaussian surfaces (triangles, 8 to 32 points per $T$), $a = 0.1$, grazing
angles 10 to 200 mrad. At 100 eV the mean
reflectivity agrees within 2 %. At 1 keV that of the model is higher by 6 %
at 10 mrad, 10 % at 20 mrad and 5 % at 50 mrad (statistical error of the
traced values 2 to 3 %). Correlations between neighbouring heights and
slopes, which Smith's surface leaves out, are a likely reason.

Limits:

* Geometrical optics needs $g \gg 1$ and shadows sharper than the facets, $k T \theta^2 \gg 1$ ($k = 2\pi / \lambda$).
  Below this, at low energies and small
  angles, diffraction should make the surface act smoother than its facets,
  so that the model probably gives too little reflected light. The spread
  between the two models then shows the uncertainty.
* One pair of $\sigma$ and $T$ describes roughness on one scale. Values measured
  over a different length, or on a surface with roughness at all scales,
  give a different slope and so a different reflectivity.

Comparison with a measurement: G. F. Dugan, K. G. Sonnad, R. Cimino,
T. Ishibashi and F. Schaefers, Phys. Rev. ST Accel. Beams 18, 040704 (2015),
an extruded aluminium chamber (sample 1), 0.2 to 1.4 keV, incident angles
1.1, 2.5 and 4.3 degrees; values read by eye from their Fig. 18, a 5 nm CO
film of assumed density 1.1 g/cm³ on Al.

* The Kirchhoff model with the paper's $\sigma$ = 95 nm, $T / \sigma = 85.7$ ($a = 0.017$), fitted
  to the angular distributions, is above the measured
  reflected light in the detector by 7 to 160 times at 1.1 degrees, and
  hardly falls with the energy there while the measured one falls by 30.
* The facet model with the same roughness is above it by 7 to 75 times at
  1.1 degrees. With $a = 0.1$ instead, one free number, it is within a factor
  of 5 at all energies and angles (within 3.2 for 19 of 21 points). At 1.1
  degrees it still falls with the energy too little, by 3.6 instead of 30.
* With $a = 0.1$ the angular distribution at 150 eV is much wider than
  measured; that distribution needs $a$ of about 0.017.

So the reflectivity at the local angle can explain part of the missing light,
but no single pair of $\sigma$ and $T$ describes this surface. The paper points
to grooves from the extrusion, on a longer scale than the roughness measured
by AFM. The slopes at all scales, and their direction, matter for a wall.

## Method

* First hit: every direct ray carries the exact spectrum at its angle $X$ (two Bessel-function terms, the $\sigma$ and $\pi$ polarizations).
  The absorbed
  power and photon number are computed with the reflectivity averaged over
  this spectrum, so they have no statistical noise. The energy scale of the
  spectrum is taken from the ray's own ratio of power to photon number, so
  that both are conserved.
* Macro-photons are drawn from the reflected part: ray, polarization term
  and energy, half of them in proportion to power and half to photon number.
  The weight is the inverse of the combined density; it depends only on the
  energy.
* At each hit the fraction 1 - R of the weight is absorbed and the rest goes
  on. Below 5 % of the starting weight, Russian roulette ends the photon or
  doubles its weight.

`ReflectedLight` holds the first hits, all later hits (position, energy,
absorbed and arriving photons, order, source slice, macro-photon), and the light that left through open
ends of the geometry. `total(first_mask, later_mask)` gives the absorbed
power on a part of the wall with its statistical error.

Not included: polarization in the reflectivity, fluorescence, scattering
inside the wall.

Less noise on a part of the wall that few photons reach: `importance`, see
[Studies](research.md#less-noise-in-dark-places).

### An energy limit

`reflect_light(..., e_min=10)` follows only the reflected photons above 10 eV. Reflections do not change the
energy, so everything above the limit has the same mean values as without it, and all macro-photons
go to the light that counts. Without `e_min` nothing is left out.

- What the wall absorbs at the first hits, and its power, do not change. What it reflects below the limit is not
  followed: `cut_power` and `cut_photons` give the amount, and the later hits lack it.
- Photons are then counted above the limit everywhere (`deposits`, `per_tag`, `per_triangle`). A lower threshold in
  `deposits`, `photon_flux` or `energy_spectrum` is refused.
- In the input file of `shinku run`: `[light] reflect_above`, at most `e_min`, the energy above which photons
  are counted.

The gain is moderate. On the [ring of the tutorial](tutorials/reflections.md), 28 % of the reflected photons
but only 8 W of 2.2 kW lie below 10 eV. With 50 000 macro-photons, the statistical error of the photons above 10 eV falls by
about 10 % in the shadow of the mask and 15 % on the whole cell, in about the same time. The limit does more for a higher
threshold, or where the light is soft.

## Validation

* Invented geometries (`tests/test_reflect.py`): positions of mirror
  reflections, conservation of power and photon number in a closed box, the
  absorbed fraction at each order, energy spectra weighted with the
  reflectivity.
* Facet model (`tests/test_facets.py`): the light leaving after one
  reflection against the integral over the facets, the table and the
  importance sampling against the plain walk, the smooth limits, an explicit
  traced surface, and conservation of power in a closed box.
* synrad3d, on an interaction region of a real ring (outside the
  repository), with the same reflectivity table and roughness: absorbed power
  on the chamber upstream of the interaction point 0.4 % (1.4 standard
  deviations), on the beam pipe around it 0.1 % and on a taper 0.2 %
  (within statistics), on a small step 2 % (within statistics), and photon
  numbers on these parts within 0.3 %. On a small region lit almost only by
  reflected light: 17 % (2 standard deviations). synrad3d was run with the
  photon slopes corrected and Kosen with the bend ramps ([direct.md](direct.md)),
  and without the beam size in Kosen. With the reflectivity computed from
  the scattering factors instead of the table the power on the beam pipe
  does not change within statistics.
* synrad3d, on the interaction region of a second real ring (photons along
  +s, original photon slopes), with the beam size in both programs: the beam
  pipe around the interaction point 0.1 % (0.2 standard deviations), the
  small step 1.4 %, the chamber upstream 0.5 % (1.8), the part of the pipe
  lit mostly by reflected light 6 % (1.2). Far upstream Kosen was 0.2 % higher
  (3.6 standard deviations; without reflections 0.3 %) because of the
  lattice given to synrad3d, not of either program: see "Input orbit" in
  [direct.md](direct.md).
  Downstream of the final quadrupoles it is 1.4 % higher because synrad3d
  leaves out the extra light of the beam size in quadrupoles
  ([direct.md](direct.md)); without the beam size the direct light there agrees
  to 0.02 %.
* The numbers for the first ring were obtained with synrad3d's surface at
  the jump of the reference frame ([direct.md](direct.md)); with the step at its
  place the chamber upstream differs by 1.2 %, the beam pipe does not change.
* Time there: 1e6 macro-photons (3e6 wall hits) in 100 s on 2 threads.
