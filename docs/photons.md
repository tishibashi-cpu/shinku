# Photon flux above an energy

Photon-stimulated desorption depends on the number of photons on the wall, not on
their power, and photons of a few eV release next to nothing. Kosen gives the number
of photons above any energy, for the direct and the reflected light, along the chamber
and on every triangle of the wall. This is the input of Kiryu ([kiryu.md](kiryu.md)).

```python
from shinku.kosen.flux import photon_flux

light = direct_light(sources, table, scene, current=1.0)
result = reflect_light(light, scene, surfaces)
f = photon_flux(result, scene, sources, table, s_edges, e_min=(0, 10, 30))

f.per_length(10)                       # absorbed photons above 10 eV [1/s/m]
f.per_length(10, "arriving")           # the same, counted at every hit
f.per_area(10)                         # [1/s/m^2] on the triangles f.faces
f.per_tag(10)                          # [1/s] per surface tag
f.dose(10, ampere_hours=100)           # photons per metre after 100 A h
f.save("flux.npz"); f.write_csv("flux.csv")
```

`photon_flux` also takes the result of `direct_light`; everything is then absorbed
where it lands. Without `e_min` the threshold is 10 eV, the value in common use for
desorption; 0 counts all photons.

When only photons above one energy matter, `reflect_light(..., e_min=10)` does not follow the others
([reflection.md](reflection.md#an-energy-limit)).

For any other distribution, `deposits(..., e_min=10)` ([post.md](post.md)) keeps only the
power and the number of photons above the energy:

```python
d = deposits(result, scene, sources, table, e_min=10)
s, n, error = d.profile(s_edges, "photons")        # 1/s/m
d.around(weight="photons"); d.unrolled(s_edges, angles, "photons")
d.by_element("name")                               # .photons of each element
plot_profile(d, s_edges, weight="photons")         # shinku.kosen.plots
```

## Absorbed or arriving

* **Absorbed**: every photon counts once, at the place where the wall takes it up.
  The sum over the wall is the number of photons emitted onto it.
* **Arriving**: every photon counts at each hit, before absorption. At a constant
  reflectivity R in a closed chamber the sum is 1 / (1 - R) times larger.

For a desorption yield per photon use the absorbed number, unless the yield was
measured per arriving photon. Measurements on closed tubes usually divide the gas by
the number of photons sent into the tube; nearly all of them end up absorbed in it.

## From the flux to the gas

The gas released per metre is $q = \eta(D)\, n$, with $n$ the photon flux per metre
(`per_length`), $D$ the photons per metre so far (`dose`) and $\eta$ the yield measured at
that dose; or the same per area with the triangles. The rates are proportional to
the beam current (`at_current`). `Faces` lists object, triangle, tag and area of the
lit triangles only; the others receive no light. Yields, gas species and the pressure
are not part of Kosen. The angle of incidence, on which yields also depend, is not
passed on.

## Method

* **Direct light and first absorption** have no random numbers. A ray stands for the
  two spectra ($\sigma$ and $\pi$ polarization) at its angle to the orbit plane; the part
  above the threshold is an integral of a Bessel function, tabulated once. For the
  absorbed part, $1 - R$ is averaged over the photons above the threshold.
* **Reflected light**: every macro-photon keeps its energy, so the threshold selects
  among them. `absorbed_error` and `arriving_error` are the statistical errors, zero
  where only direct light lands.

## Limits

* Below the lowest energy of a reflectivity table (30 eV by default and in the usual
  files), R is that of this energy. Between 10 and 30 eV the places where reflected
  photons are absorbed are therefore uncertain; the number of direct photons is not. The
  difference between the thresholds 10 and 30 eV shows how much can be affected.
* The number of photons far above the critical energy (3 E_c and more) is right within
  0.3 % with the default opening angles.
* Photons that leave through open ends are not counted.
* Fluorescence, which would add photons, is not included.

## Validation

[benchmarks.md](benchmarks.md) has the tables: the number above an energy against theory (4e-4 or
better up to E_c, 0.3 % at 3 E_c), at a constant reflectivity against the geometric
series, and by region of an invented chamber against SAD's `PhotonList` and synrad3d.

In the interaction regions of the two SuperKEKB rings, with the beam size, reflection and
the same walls as synrad3d, the absorbed photons above 10 eV agree in the regions that take
most of the light within 1 % (positron ring) and 2 % (electron ring). Regions reached only by
a little scattered light differ by up to 9 % (within about 2 standard deviations). Two
differences are larger than the statistics:

- Downstream of the final quadrupoles Kosen gives more (1.3 % and 26 %): nearly all of this
  light comes from those quadrupoles. synrad3d takes the curvature from the closed orbit, so
  the light that the beam size adds in a quadrupole is missing there.
- In one region upstream of the interaction point of the electron ring Kosen gives 1.9 %
  more; 2.0 % of the photons there come from quadrupoles. The difference falls with the
  threshold, to nothing above 1 keV.
