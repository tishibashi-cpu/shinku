# Conventions and units

All quantities are in SI units, with these exceptions: photon energies are in eV, beam energies in eV
or GeV, and gas flows in Pa m³/s. Pressures are in Pa. Temperatures of a wall that is cooled by water are
given as the rise above the water, in K.

## Coordinates

Positions are given in the coordinates of the lattice, $(x, y, s)$:

- $s$ is the length along the **reference orbit**, the line on which the magnets are placed. It consists
  of straight pieces and arcs.
- $x$ and $y$ are measured from this line, across it. $(x, y, s)$ is right-handed.
- A positive bending angle bends towards $-x$, so the outer side of a ring with positive angles is at $+x$.

If the beam runs anticlockwise, seen from above, the centre of the ring is to its left, and $+x$ to its
right. The right-handed rule then makes **$+y$ point down**. This is the usual case for SAD, whose
lattices mostly have positive angles, and Shinku does not change it: turning the sign of $y$ alone would
make the system left-handed and change the signs of skew magnets and solenoids. Only the pictures
are drawn with the upper side up. [Geometry](../geometry.md) tells how to bring drawings into these
coordinates.

Light and molecules do not follow the reference orbit. For them, the wall and the starting points are
converted to global Cartesian coordinates, and results are converted back to $(x, y, s)$.

## The orbits

- The **reference orbit** ($x = y = 0$) belongs to the lattice.
- The **closed orbit** is the path of a particle that returns to its start after a turn. It differs from
  the reference orbit through steering magnets, errors, and the energy that is lost between the
  cavities. Light starts from this one.
- The **beam** is spread around the closed orbit with the matrix of second moments
  $\Sigma = \langle z z^T \rangle$ of the offsets $z = (x, x', y, y', \delta)$, where
  $\delta = \Delta p / p_0$. It is computed from the emittances of the three normal modes, so that the
  coupling and the dispersion are included.

## Rates

A beam of the current $I$ passes a place with $I/e$ particles per second. If one particle emits the
energy $U$ (in eV) there, the power is $P = U I / e$, that is, $U[\mathrm{eV}] \times I[\mathrm{A}]$ in watts.
This does not depend on the bunches. The bunches matter only for the Touschek effect, which needs the
number of particles in one bunch,

$$
N_b = \frac{I}{n_b\,e}\,\frac{C}{c} ,
$$

with $n_b$ bunches in a ring of the circumference $C$.

Pressures are those of a gas at the temperature of the wall, 293.15 K unless given: $p = n k T$ with the
density $n$. What the beam feels is $n$.

## Symbols

| Symbol | Meaning |
|---|---|
| $\gamma$ | Lorentz factor of the beam |
| $\rho$, $g = 1/\rho$ | bending radius and curvature of the orbit |
| $r_e$, $m c^2$, $\alpha$ | classical radius and rest energy of the electron, fine-structure constant |
| $E$, $E_c$, $\lambda$ | photon energy, critical energy, wavelength |
| $\psi$, $X = \gamma\psi$ | angle of the light out of the plane of the orbit |
| $\vartheta$ | grazing angle, from the surface |
| $\sigma$, $T$ | rms height and correlation length of a rough surface |
| $\beta$, $J$, $\varepsilon$ | beta function, action, emittance |
| $n$, $p$, $\bar v$ | density, pressure, mean speed $\sqrt{8kT/\pi m}$ of a gas |
| $k$, $h$ | thermal conductivity, heat transfer coefficient |

A few letters have to serve twice ($\sigma$ is also a cross section, $T$ a temperature, $k$ the
constant of Boltzmann); the text says which is meant.
