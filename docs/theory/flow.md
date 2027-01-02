# Molecular flow

What Kiryu computes: how the gas from the wall gets to the pumps, and the density that it has on the way.
How to use it: [pressure](../kiryu.md) and [any chamber](../chambers.md).

## No collisions

At the pressures of a storage ring, a molecule flies kilometres before it meets another one, but only some
centimetres to the next wall. Molecules therefore do not know of each other. Each flies in
straight lines from wall to wall, and the flow of one gas does not depend on that of another.

Molecules of the mass $m$ and the density $n$ hit a wall at the rate, per area,

$$
\Phi = \frac{n \bar v}{4} = \frac{p}{\sqrt{2 \pi m k T}} , \qquad
\bar v = \sqrt{\frac{8 k T}{\pi m}} .
$$

The mean speed at 293 K is 1755 m/s for H₂ and 471 m/s for CO. A molecule that lands stays for a short
while and leaves again without a memory of its direction. It leaves with the **cosine distribution**: the number per
solid angle is proportional to the cosine of the angle to the normal.

## From patch to patch

Kiryu cuts the wall into patches. Let $G_{ij}$ be the area of patch $i$ times the probability that a molecule that
leaves it lands next on patch $j$. Rays with the cosine distribution give this matrix. Its
symmetry, $G_{ij} = G_{ji}$, says that without pumps a chamber has the same pressure everywhere. Shinku makes it exact.

Molecules arrive at patch $j$ at the rate $x_j$ per area. Of these, the part $c_j$ stays (pumped), and the rest
leaves again with the gas $q_j$ that the wall gives off itself. So

$$
A_j x_j = \sum_i G_{ij} \left( \frac{q_i}{A_i} + (1 - c_i)\, x_i \right) .
$$

This is one linear equation for each patch, solved once for each gas. Such a calculation (view factors, or angular
coefficients) has two advantages over following molecules one by one:

- Its only random errors are those of the matrix. Gases that are hardly pumped, whose molecules hit the wall
  many thousands of times, cost no more than others.
- The matrix depends on the shape only. Another yield, pump or gas needs only another solution.

Adding the equations of all patches shows that all gas is pumped, $\sum q_j = \sum c_j A_j x_j$. The report
prints both sides.

A pump of the speed $S$ on the area $A$ takes the part $c = 4S/(A\bar v)$ of the molecules that arrive. No pump
can take more than all, so $S \le A\bar v/4$: at most 439 m³/s per square metre for H₂, and 118 for CO.

## The pressure along the beam

The pressure on the wall is $p = 4 k T x / \bar v$. In the volume, molecules come from all directions, each
direction from the piece of wall seen there. The density at a point is

$$
n = \frac{1}{4\pi} \int \frac{4 J(\Omega)}{\bar v}\, d\Omega ,
$$

where $J$ is what leaves the wall seen in the direction $\Omega$, per area and time. Kiryu computes this on the closed
orbit. Near a pump or a strong source, it differs from the pressure on the wall beside it.

## Gas from the wall

**Photons** free $\eta$ molecules each. The yield falls with the dose $D$ [photons/m],

$$
q = \eta(D)\,\dot N , \qquad \eta = \eta_0 \left(\frac{D}{D_0}\right)^{-\alpha} \ (D > D_0) ,
$$

with $\alpha$ mostly between 0.5 and 1. Only photons above a threshold, 10 eV by default, are counted. In a steady
beam the pressure is therefore proportional to the current, and falls as the integral of the current to the power
$-\alpha$.

**Heat** also frees molecules. Their number grows with the temperature as

$$
q = q_0 \exp\left[ -\frac{E_d}{R} \left( \frac1T - \frac{1}{T_0} \right) \right]
$$

for the desorption energy $E_d$. For water with 66 kJ/mol, 20 K more give about six times the gas.

## Conductance

The flow through a pipe between two volumes is $Q = C\,(p_1 - p_2)$ with the conductance $C$. For an opening of
the area $A$ it is $A\bar v/4$. For a pipe it is this times the probability to get through. For a long round tube of
the diameter $d$ and the length $l$,

$$
C = \frac{\pi d^3}{12\, l}\,\bar v .
$$

![Transmission of a round tube against its length](img/transmission.png)

This holds only for long tubes: at $l = 10\,d$ the formula is too high by 22 %, and at $l = d$ it would let
through more than arrives. `conductance.tube` uses Berman's formula, which
agrees within 0.1 % with a numerical solution of Clausing's integral equation up to $l = 100\,d$, and `conductance.duct` gives $C\,l$ of a long pipe of any section.

A conductance in series with a pump reduces its speed:

$$
\frac{1}{S_\mathrm{eff}} = \frac1S + \frac1C .
$$

Kiryu needs none of these. The pipes are in the matrix. The formulas are for estimates, and for checking.

### A pipe with many pumps

For a pipe that gives off the gas $q$ per length, with $c = C\,l$ and pumps of the speed $S$ at the distance $L$,
the balance on a short piece is $c\,p'' = -q$. With $z$ measured from the middle between two pumps,

$$
p(z) = \frac{qL}{S} + \frac{q}{2c}\left(\frac{L^2}{4} - z^2\right) , \qquad
\bar p = qL\left(\frac1S + \frac{L}{12c}\right) .
$$

[The tutorial](../tutorials/pressure.md) compares this with Kiryu.

## The error of finite patches

Kiryu takes the gas that leaves a patch as spread evenly over it. In a pipe with a gradient of the pressure, molecules
that arrive at the upstream end of a patch also leave from the downstream end, and so gain a little way for
nothing. The pipe conducts too well, and the pressure between the pumps comes out **too low**. In a tube the transmission
is too high by 1.5 % with cells of half a radius, by 0.4 % with a quarter, and falls with the square of
the length. For cells longer than the radius the error is large; the report warns then.

## What is left out

The flow is steady, except for chambers with
[`pump_down`](../chambers.md). In the line in one dimension and in `shinku run` the wall has one temperature; for chambers see
[Walls at different temperatures](../chambers.md). Molecules take on the temperature of the wall at every hit. Pumps do not saturate. Ions and
electrons free no gas; in rings with positive beams, electron clouds can be the main source. The largest uncertainty is
mostly none of these but the yield.

## Literature

- P. Clausing, Ann. Phys. 404, 961 (1932), [doi:10.1002/andp.19324040804](https://doi.org/10.1002/andp.19324040804): the integral
  equation is his (39). The values in his table 2, still often quoted, are from an approximate solution and up to 4 % higher for tubes
  longer than their diameter.
- A. S. Berman, J. Appl. Phys. 36, 3356 (1965), [doi:10.1063/1.1702984](https://doi.org/10.1063/1.1702984); errata 37, 2930
  (1966), [doi:10.1063/1.1782171](https://doi.org/10.1063/1.1782171), and 37, 4598 (1966), [doi:10.1063/1.1708100](https://doi.org/10.1063/1.1708100). Both errata
  concern flat plates only; the second replaces the first.
