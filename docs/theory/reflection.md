# Reflection from technical surfaces

What happens to a photon that meets the wall. How to use it: [reflected light](../reflection.md).

## A smooth surface

For photons of more than some tens of eV the refractive index of a metal is slightly below one,

$$
n = 1 - \delta + i\beta' , \qquad
\delta - i\beta' = \frac{r_e \lambda^2}{2\pi}\sum_a N_a\,(f_{1,a} - i f_{2,a}) ,
$$

where $N_a$ is the number of atoms of the element $a$ per volume, and $f_1$, $f_2$ are the scattering factors
measured and tabulated by Henke, Gullikson and Davis. Because $n < 1$, light is totally reflected below the critical angle
$\vartheta_c \approx \sqrt{2\delta}$, apart from what is absorbed. Since $\delta \propto \lambda^2$,
$\vartheta_c$ falls as $1/E$. Above it, the reflectivity falls about as $(\vartheta_c/2\vartheta)^4$.

A layer on the surface (an oxide, carbon, a coating) adds a second interface, and the waves reflected
from both interfere. Shinku computes any number of layers with Parratt's recursion from the
lowest interface up, and takes the mean of the two polarizations.

With the scattering factors printed in the paper of Henke et al., Shinku gives its table of the reflectivity of copper mirrors within
1 %.

The scattering factors treat a solid as separate atoms. This is good far from absorption edges and above
about 50 eV. Within a few eV of an edge the values also depend on the version of the tables: 3 eV below the L edge
of copper, the present files give up to 46 % less reflection than the printed table. The default lower limit is 30 eV; below, the value at the limit is used.

## When is a surface rough?

Two parts of a wave that are reflected at places whose heights differ by $\sigma$ are out of phase by
$4\pi\sigma\sin\vartheta/\lambda$. The square of this,

$$
g = \left( \frac{4 \pi \sigma \sin\vartheta}{\lambda} \right)^2 ,
$$

decides: with $g \ll 1$ the surface is a mirror, with $g \gg 1$ it scatters. The same surface can be both,
depending on the photon. The part $e^{-g}$ of the reflected light stays in the direction of the mirror
(specular), and the rest is diffuse.

![Specular part of the reflected light for a surface of 0.4 µm rms height](img/specular.png)

For a surface of σ = 0.4 µm, light of 30 eV sees a mirror below some milliradians. At 1 keV everything is
scattered: the green curve is zero at all angles shown.

## Kirchhoff theory

The surface is a Gaussian random field with the rms height $\sigma$ and the correlation length $T$. The wave on each spot is taken as if the surface were flat there (Kirchhoff). Dugan and Sagan give the
distribution of the diffuse light for this model, as a series in $g$ (their equation A97). For $g \gg 1$ it becomes a simple
picture: the surface consists of small mirrors with Gaussian slopes of the rms

$$
a = \sqrt2\,\sigma / T
$$

in each direction. The light is then spread by about $2a$ in the plane of incidence, but only by $2a\vartheta$
across it: a rough wall at grazing incidence changes mainly the angle between the
light and the wall, and turns it little to the sides.

Shinku samples this distribution directly: the mirrors for $g > 100$, the full series below.

In this model the reflection *probability* remains that of the smooth surface at the nominal angle. That
is right as long as the slopes $a$ are small against $\vartheta$.

## The facet model

At grazing angles below the slopes, it is not. The light then meets mainly the facets that are turned
towards it, at a local angle larger than $\vartheta$, where they reflect less. Other facets lie in
the shadow, and a reflected ray can hit the surface again.

`model="facet"` follows the light on such a surface:

1. A facet is chosen with a probability proportional to its area as seen by the ray.
2. It reflects with the reflectivity at the local angle.
3. The ray leaves with the probability of Smith's shadowing function, or meets another facet.

![Reflectivity of copper, smooth and as a surface of facets](img/facets.png)

With σ = 0.4 µm and T = 20 µm ($a$ = 28 mrad) the two models agree above about 100 mrad. At 10 mrad and
1 keV the facets reflect less than half as much. (At 100 eV and below a few milliradians the light sees a mirror again, which both models include.)

Which one is right? The facets need sharp shadows, $k T \vartheta^2 \gg 1$ with $k = 2\pi/\lambda$. The surface must
also have one scale of roughness, which few technical surfaces have. Comparisons with a measurement are given in
[reflected light](../reflection.md): neither model describes that surface at all energies and angles. Use the difference between them as a
measure of the uncertainty.

### Gaussian angles

Some programs scatter the photon by two independent Gaussian angles around the mirror direction. At angles
small against the slopes this gives too much light far down a pipe. [Benchmarks](../benchmarks.md)
compares with published curves.

## Following the light

The first hit is computed without random numbers: each direct ray leaves its power times $1 - R$, averaged
over its spectrum. Only the reflected part is followed with **macro-photons**:

- Each macro-photon has one energy and direction and stands for many photons (its weight $w$). Half are
  drawn in proportion to the power, half to the number of photons, so that both are known equally well.
- At each hit the share $1 - R$ of the weight is absorbed, and $wR$ goes on. No photon is lost by chance, so
  each of them contributes at many places.
- When the weight falls below 5 % of its start, the photon ends with the probability 1/2 or
  goes on with twice the weight. This is Russian roulette; it does not change the mean.

The power on a part of the wall is $\sum_i w_i$, where $w_i$ is what macro-photon $i$ leaves there in all of its
hits. Its statistical error is

$$
\Delta = \sqrt{\sum_i w_i^2 - \frac1N\Big(\sum_i w_i\Big)^2}
$$

for $N$ macro-photons. The hits of one macro-photon are added before squaring, since they are not independent.

Left out are the polarization in the reflectivity, fluorescence, and scattering inside the wall.

## Literature

- G. Dugan and D. Sagan, Phys. Rev. Accel. Beams 20, 020708 (2017),
  [doi:10.1103/PhysRevAccelBeams.20.020708](https://doi.org/10.1103/PhysRevAccelBeams.20.020708).
- B. L. Henke, E. M. Gullikson and J. C. Davis, At. Data Nucl. Data Tables 54, 181 (1993),
  [doi:10.1006/adnd.1993.1013](https://doi.org/10.1006/adnd.1993.1013).
- L. G. Parratt, Phys. Rev. 95, 359 (1954), [doi:10.1103/PhysRev.95.359](https://doi.org/10.1103/PhysRev.95.359).
- B. G. Smith, IEEE Trans. Antennas Propag. 15, 668 (1967),
  [doi:10.1109/TAP.1967.1138991](https://doi.org/10.1109/TAP.1967.1138991).
- E. Heitz, J. Hanika, E. d'Eon and C. Dachsbacher, ACM Trans. Graph. 35, 58 (2016),
  [doi:10.1145/2897824.2925943](https://doi.org/10.1145/2897824.2925943).
