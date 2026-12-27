# Beam lifetime

How particles are lost from the beam, and how often. How to use it: [beam lifetime](../kagero.md).

## Rates add

If a particle is lost with the probability $1/\tau$ per time, the current falls as $dI/dt = -I/\tau$. Independent
processes add their rates:

$$
\frac{1}{\tau} = \frac{1}{\tau_\mathrm{gas}} + \frac{1}{\tau_\mathrm{Touschek}} .
$$

A particle at the speed of light meets $n c$ molecules per area and time. For a cross section $\sigma$ of
loss, averaged over the ring and added over the gases $g$,

$$
\frac{1}{\tau_\mathrm{gas}} = c\,\Big\langle \sum_g n_g(s)\,\sigma_g(s) \Big\rangle_s .
$$

Both factors depend on the place, so the mean pressure alone is not enough: gas at a place with a large beta function
counts more.

$\tau$ itself changes with time. The gas follows the current (photon-stimulated desorption), and the Touschek rate is
proportional to the particles in a bunch, so both lifetimes grow as the current falls, and the decay is not exponential. Always
state the current with a lifetime.

## The two limits

A particle is lost if it is kicked too far in angle or in energy.

**Aperture.** After a kick $\theta$ at a place with the beta function $\beta$, the particle oscillates with the action
$2J = \beta\theta^2$. Elsewhere, at $\beta_w$, it reaches out to $\sqrt{2J\beta_w}$. With the free distance $a$ to the wall,
the ring accepts

$$
2J_\mathrm{max} = \min_s \frac{a(s)^2}{\beta(s)} , \qquad
\theta_\mathrm{min}(s) = \sqrt{\frac{2J_\mathrm{max}}{\beta(s)}} .
$$

Kagero does this in both planes together. With coupling, the planes are replaced by the two normal modes, and the
limit is a curve in the plane of the two amplitudes: a particle is lost if any pair of phases brings it to the
wall. This assumes linear motion. If the
**dynamic aperture** is smaller than the chamber, particles are lost sooner, and tracking must find the limit.

**Momentum acceptance.** After a change of the momentum by $\delta$, the particle is lost if $|\delta|$ exceeds the height of the
RF bucket, or if the dispersive orbit $\eta\delta$ with the oscillation around it reaches the wall. The smaller limit counts.

## Scattering on nuclei

Rutherford scattering by the angle $\theta$, for small angles and with the nucleus of charge $Z$ screened by its electrons, has the cross section

$$
\frac{d\sigma}{d\Omega} = \left(\frac{2 Z r_e}{\gamma}\right)^2 \frac{1}{(\theta^2 + \theta_s^2)^2} ,
$$

with Molière's screening angle $\theta_s \approx 1.2\,\alpha Z^{1/3}/\gamma$. Added over all angles that lead to a loss,

$$
\sigma = \frac{2 Z^2 r_e^2}{\gamma^2} \int_0^{2\pi} \frac{d\varphi}{\theta_\mathrm{min}(\varphi)^2 + \theta_s^2} .
$$

With a vertical limit only and no screening, $\theta_\mathrm{min} = \sqrt{2J_y/\beta_y}/|\sin\varphi|$, and

$$
\sigma = \frac{2\pi r_e^2 Z^2}{\gamma^2}\,\frac{\beta_y}{2J_y} .
$$

So this part falls with the square of the beam energy and with the square of the gap. It is important at low energy and
with narrow gaps or collimators.

The electrons of the molecule scatter in the same way, with $Z$ in place of $Z^2$.

## Bremsstrahlung

In the field of a nucleus the particle can radiate a photon. The cross section for losing more than the fraction $\delta$ of its energy
is approximately

$$
\sigma \approx \frac{A}{N_A X_0} \left( \frac43 \ln\frac1\delta - \frac56 \right) ,
$$

with the radiation length $X_0$ (in mass per area) of the gas and its molar mass $A$. Kagero uses the formula of Tsai
with all terms.

![Cross section of bremsstrahlung against the momentum acceptance](img/bremsstrahlung.png)

It depends neither on the beam energy nor on the beta functions, and only weakly on the acceptance: a tenfold
acceptance does not even halve it. With a loss above 1 %, H₂ has 0.29 barn, CO 6.7 barn, and CO₂ 10.9 barn. One molecule
of CO thus counts as much as 23 of H₂.

## The Touschek effect

The particles of a bunch oscillate transversely and collide with each other. In the frame that moves with the bunch, these motions are slow,
but a collision can turn them into the longitudinal direction. Back in the laboratory the change of
the momentum is larger by a factor $\gamma$. If it exceeds the acceptance $\delta$, both particles are lost, one with too
much energy and one with too little.

Piwinski's result for any ratio of the sizes and with dispersion is, at each place,

$$
\frac{1}{\tau} = \frac{r_e^2\, c\, N_b}{8\pi\gamma^2\, V}\;\frac{F(\tau_m, B_1, B_2)}{\tau_m} ,
\qquad \tau_m = \beta_\mathrm{rel}^2\,\delta^2 ,
$$

averaged over the ring. This is the rate at the start: with $1/\tau$ proportional to the number of particles, a bunch that
loses particles only in this way has half of them left after the time $\tau$. $N_b$ is the number of particles in a bunch, $V$ the product of the rms sizes of the bunch
(corrected for the dispersion), $\beta_\mathrm{rel}$ the speed in units of $c$, and $F$ an integral over the transverse momenta, given by $B_1$ and $B_2$. Kagero takes $V$, $B_1$
and $B_2$ from the matrix of second moments, so that coupling is included.

What it means:

- The rate is proportional to the density of the bunch. A larger vertical size or a longer bunch helps, as do more
  bunches for the same current.
- It falls with the acceptance: with $1/\delta^2$ while $\delta$ is much smaller than $\gamma\sigma_{x'}$, the
  transverse momenta in the bunch, and faster beyond, with $1/\delta^3$ and more. In the
  [tutorial ring](../tutorials/lifetime.md), at 0.7 %, the power is 2.1. This is why the acceptance has to be known well.
- The acceptance depends on where the collision is. In a place with dispersion the particle also starts to oscillate. For a real
  ring, `[tracking]` finds the acceptance at many places by tracking in SAD.

## Comparing with a measurement

A measured lifetime contains everything: gas, Touschek, a dynamic aperture that is smaller than the chamber, and
beam-beam effects in a collider. To separate the first two, change one at a time:

- the number of bunches at a constant current changes the Touschek part only (and heating by the bunches);
- the vertical size of the beam changes the Touschek part only;
- the position of a vertical collimator changes mainly the scattering on nuclei.

## Literature

- Y.-S. Tsai, Rev. Mod. Phys. 46, 815 (1974), [doi:10.1103/RevModPhys.46.815](https://doi.org/10.1103/RevModPhys.46.815); erratum 49, 421 (1977),
  [doi:10.1103/RevModPhys.49.421](https://doi.org/10.1103/RevModPhys.49.421). The erratum does not change the formula used here.
- S. Navas et al. (Particle Data Group), Phys. Rev. D 110, 030001 (2024),
  [doi:10.1103/PhysRevD.110.030001](https://doi.org/10.1103/PhysRevD.110.030001), "Passage of particles through matter".
- A. Piwinski, *The Touschek effect in strong focusing storage rings*, DESY 98-179 (1998),
  [arXiv:physics/9903034](https://arxiv.org/abs/physics/9903034): equations 41 and 42.
- G. Molière, Z. Naturforsch. A 2, 133 (1947), [doi:10.1515/zna-1947-0302](https://doi.org/10.1515/zna-1947-0302): equation 9.3, the screening angle.
