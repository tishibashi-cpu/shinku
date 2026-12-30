# Synchrotron radiation

What Kosen computes for the direct light: how much is emitted, with which energies and angles, and where
it lands. How to use it is described in [sources](../sources.md) and [direct light](../direct.md).

## One electron on a circle

An electron with the Lorentz factor $\gamma$ on the radius $\rho$ radiates, per length of its path,

$$
\frac{dU}{ds} = \frac{2}{3}\,\frac{r_e m c^2 \gamma^4}{\rho^2} , \qquad
\frac{dN}{ds} = \frac{5}{2\sqrt3}\,\frac{\alpha\gamma}{\rho} .
$$

The energy grows with $\gamma^4$, the number of photons only with $\gamma$: about one photon for each
angle of $1/(\alpha\gamma)$. The scale of the photon energies is the critical energy

$$
E_c = \frac32\,\frac{\hbar c\,\gamma^3}{\rho} ,
$$

and the mean photon energy is $8 E_c / (15\sqrt3) = 0.31\,E_c$. A beam of current $I$ bent by the angle
$\theta$ radiates

$$
P = \frac23\,\frac{r_e m c^2\,\gamma^4\,\theta}{\rho}\,\frac{I}{e} ,
$$

and in a full turn, $\theta = 2\pi$, one electron loses $U_0 = \frac{4\pi}{3} r_e m c^2 \gamma^4/\rho$.

![Distribution of the power and of the photons over the photon energy](img/spectrum.png)

Half of the power is above $E_c$, but only 9 % of the photons. Many are far below: the distribution has a
long tail towards low energies. Heat therefore depends on photons near $E_c$, and desorption on many softer
ones.

## Angles

The electron moves almost at the speed of light, so its light goes forward, within about $1/\gamma$ of the
direction of motion. In the plane of the orbit this small angle is swept over and does not
matter. Out of the plane, at the angle $\psi$ with $X = \gamma\psi$, the shares of the power and of the
photons are

$$
\frac{1}{P}\frac{dP}{dX} = \frac{21}{32}\,\frac{1}{(1+X^2)^{5/2}}
\left(1 + \frac57\,\frac{X^2}{1+X^2}\right) , \qquad
\frac{1}{N}\frac{dN}{dX} = \frac{2}{5\pi}\,\frac{2 + 3X^2}{(1+X^2)^2} .
$$

The two terms are the two polarizations: $\sigma$, in the plane of the orbit, and $\pi$, across it,
which vanishes in the plane.

![Distribution of the power and of the photons over the angle out of the plane](img/opening.png)

The rms of $X$ for the power is 0.79. The photons spread much more widely, because soft photons are emitted
at larger angles. Their distribution falls only as $1/X^2$, so that its rms has no finite value.

At the angle $X$ the photon energies follow the variable

$$
\xi = \frac{E}{2E_c}\,(1+X^2)^{3/2} ,
$$

with a power per energy proportional to $\xi^2 K_{2/3}^2(\xi)$ for the $\sigma$ polarization and
to $\xi^2 K_{1/3}^2(\xi)$ for the $\pi$ polarization, where $K$ are modified Bessel functions. Light far
from the plane is thus softer. Every ray in Kosen keeps its $X$ and $E_c$. With them, the reflectivity and
the number of photons above an energy can be averaged over the exact spectrum of the ray.

Read the other way round, the variable $\xi$ gives the angle at which a photon energy ends, $\xi \approx 1$. For
photons far below $E_c$ this is

$$
\psi \approx \frac{1}{\gamma} \left( \frac{E_c}{E} \right)^{1/3} \sim \left( \frac{\lambda}{\rho} \right)^{1/3} ,
$$

which no longer depends on the beam energy, only on the wavelength $\lambda$ and the radius $\rho$. The reason is
the length of the orbit over which the waves add up. An observer at the angle $\psi$ sees the wave run ahead of
the particle. While the lead is well below a wavelength the waves add up; beyond it they cancel. Over the
length $\rho\psi$ on which the particle's own direction turns by $\psi$, the lead is about $\rho\psi^3$. A long wave
tolerates a larger one, and so a larger angle.

## Along the closed orbit

A lattice is not a circle. In each element, the closed orbit is integrated with the fields of the
lattice, and at each point the light is that of a circle with the curvature of the orbit there,

$$
\vec g = \frac{\hat t \times \vec b}{1+\delta} , \qquad \vec b = \frac{\vec B}{B\rho_0} ,
$$

where $\hat t$ is the direction of the orbit and $B\rho_0$ the magnetic rigidity. This covers

- bends, with the linear rise of the field in the fringe if the lattice gives its length;
- quadrupoles and higher multipoles, in which the orbit is off axis: a quadrupole of the gradient $k_1$ bends
  a particle at the distance $r$ with $g = k_1 r$;
- solenoids, for an orbit with an angle to the field, and the radial field at their ends.

Where fields overlap, they are added as vectors before the light is computed. The power goes with the
square of the field and the number of photons with its magnitude, so adding the light of each field
separately would be wrong.

### When a local radius is not enough

Light at the energy $E$ is formed over a length of the orbit, about $\rho/\gamma$ near $E_c$ and more below. The formulas above hold if the
field changes little over it. In our [tutorial ring](../tutorials/ring.md) $\rho/\gamma$ is 3 mm, far
shorter than any magnet. The exceptions are the soft light from magnet ends (edge radiation), very short magnets, and undulators, in
which light from many poles interferes. Kosen does not describe these.

## The size of the beam

A particle that starts at the offset $(x, y)$ with the slopes $(x', y')$ puts its light on the wall, at the
distance $L$, shifted by

$$
\vec D = (x + L x',\; y + L y') .
$$

For a Gaussian beam $\vec D$ is Gaussian with the covariance $V \Sigma V^T$, where $V$ is the matrix of the
equation above. On the wall, the heights of the opening angle and of the beam add in squares:

$$
\sigma_\mathrm{wall}^2 \approx \left(\frac{0.79\,L}{\gamma}\right)^2
+ \langle (y + L y')^2 \rangle .
$$

Kosen replaces each ray by a few that are shifted across its direction according to this
distribution, and traces each of them. So an edge is hit by the right part of the beam.

In a quadrupole with the orbit near its axis this is not enough. There the size of the beam makes the light
in the first place: on the axis there is none, and the mean over the beam is
$\langle g^2 \rangle = k_1^2 \langle x^2 + y^2 \rangle$. In such places Kosen starts the light from
sample particles of the beam, each with its own field.

## Adding up without random numbers

The direct light is an integral over the path $s$ and the angle $X$ (and the beam). Kosen uses fixed points:

- **Along the orbit** the slices are divided until neighbouring rays meet the wall closer together than `h_res`
  (2 mm).
- **Out of the plane** $X$ is cut into strata that hold equal shares of the power and of the photons, with a tail out
  to $X = 1000$. Each ray carries exactly the power and the number of photons of its stratum.

The sums over all strata are therefore exact, and the result has no noise. The error is in the places: a
feature that is smaller than the distance of the rays is resolved badly. It is found by repeating the
calculation with finer steps. For temperatures at the line of light, use `n_power` of 100 or more.

As a check, `method="montecarlo"` does the same integral with random photons.

## Finding the wall

The wall is made of triangles. A tree of nested boxes finds the first triangle that a ray meets, in
a time that grows only with the logarithm of their number.

At a grazing angle $\vartheta$, an error $\Delta$ in the position of the wall moves the place where the
light lands by $\Delta / \vartheta$. With 10 mrad, 10 µm become 1 mm. A round pipe made of flat facets has such
an error, the sagitta $a\,(1 - \cos(\pi/n))$ for the radius $a$ and $n$ facets, and the bent pipe has one
along $s$. `to_scene` chooses the sizes for a given tolerance.

## Literature

- J. Schwinger, Phys. Rev. 75, 1912 (1949), [doi:10.1103/PhysRev.75.1912](https://doi.org/10.1103/PhysRev.75.1912). The angles and the two
  polarizations are also in his earlier manuscript *On Radiation by Electrons in a Betatron* (1945),
  [doi:10.2172/1195620](https://doi.org/10.2172/1195620).
- M. Sands, *The Physics of Electron Storage Rings*, SLAC-121 (1970), [doi:10.2172/4064201](https://doi.org/10.2172/4064201):
  the power spectrum, critical energy and number of photons in section 5.1.
- J. D. Jackson, *Classical Electrodynamics*, 3rd ed. (Wiley, 1998), section 14.6: equations 14.79 to
  14.81 and 14.91. Earlier editions define the critical energy differently.
