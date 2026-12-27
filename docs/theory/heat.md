# Heat and temperature

How the absorbed light becomes a temperature. How to use it: [heat and temperature](../heat.md).

## The equation

In a steady state the heat that flows into any volume flows out again. With the conductivity $k$,

$$
\nabla \cdot ( k \nabla T ) = 0
$$

inside the parts. The light enters through the surface as a flux. The heat leaves into the water with $h\,(T - T_w)$ per area,
where $T_w$ is the temperature of the water and $h$ the heat transfer coefficient. All other surfaces are insulated: in
vacuum there is no air, and radiation is weak (at 330 K, a black surface gives less than 0.3 kW/m² to surroundings
at 293 K, technical metals a tenth of that).

As long as $k$ and $h$ are constant, the equation is linear: twice the light gives twice the rise. The rise per ampere is
therefore a good number to compare with measurements.

## Boxes

`HeatModel` divides the part into boxes, in Cartesian or cylindrical coordinates, along all its edges. For two
neighbours with the common area $A$, whose centres are $d_1$ and $d_2$ from it,

$$
Q = \frac{T_1 - T_2}{R} , \qquad R = \frac{1}{A}\left( \frac{d_1}{k_1} + \frac{1}{h_c} + \frac{d_2}{k_2} \right) .
$$

$1/h_c$ is the resistance of a contact between two parts and zero inside a part. At a surface with water, $1/h$
takes its place. The sum of the flows into each box is zero. This method (finite volumes) conserves the heat exactly, whatever
the size of the boxes. So **a good balance does not show that the boxes are small enough**; it only shows that
the equations were solved. The test for the size is a second calculation with boxes twice as large, which
`solve` does by itself.

## A narrow line of light

Light lands on a line of the height $w$, some tenths of a millimetre. Around it the heat spreads as a half cylinder, and for
the heat $P'$ per length the temperature falls with the distance $r$ as

$$
T(r_1) - T(r_2) = \frac{P'}{\pi k} \ln\frac{r_2}{r_1} .
$$

The logarithm has two consequences. The peak depends only weakly on $w$, so a rough value will do; but boxes
much larger than $w$ act like a wider line and give a peak that is too low by $\frac{P'}{\pi k}$
times the logarithm of the ratio. Refine at the line until the box is a fraction of $w$.

## Water

In a channel with the hydraulic diameter $d = 4A/U$ (area $A$, wetted edge $U$) the heat transfer coefficient is $h = \mathrm{Nu}\, k_w / d$. For turbulent flow, Re > 10 000, Gnielinski gives in the VDI Heat Atlas

$$
\mathrm{Nu} = \frac{(f/8)\,\mathrm{Re}\,\mathrm{Pr}}{1 + 12.7\sqrt{f/8}\,(\mathrm{Pr}^{2/3} - 1)} ,
\qquad f = (1.8 \log_{10} \mathrm{Re} - 1.5)^{-2} ,
$$

with the Reynolds number $\mathrm{Re} = \rho_w v d/\mu$ and the Prandtl number $\mathrm{Pr} = \mu c_w / k_w$ of the water.
Between Re = 2300 and 10 000 the flow changes from laminar to turbulent. There

$$
\mathrm{Nu} = (1-\gamma)\,\mathrm{Nu}_\mathrm{lam} + \gamma\,\mathrm{Nu}(10^4) , \qquad
\gamma = \frac{\mathrm{Re} - 2300}{10^4 - 2300} ,
$$

with $\mathrm{Nu}_\mathrm{lam}$ = 3.66 for a long round channel.

![Heat transfer coefficient against the velocity of the water](img/film.png)

In turbulent flow $h$ grows almost in proportion to the velocity and hardly depends on the diameter. The formulas are for long smooth
channels; bends, inlets and rough walls raise $h$. Near the transition $h$ is uncertain by a large factor, and `water_film`
warns below Re = 3000.

Many textbooks have an older formula of Gnielinski for all flow above Re = 2300 or 3000, with $\mathrm{Re} - 1000$ in place of Re and
$f = (0.79 \ln \mathrm{Re} - 1.64)^{-2}$. From Re = 20 000 on, it agrees with the one used here within 4 %. For water at 30 °C in a long round channel
it gives 2.0 times as much at Re = 3000 and 1.4 times at 4000.

The water warms up by

$$
\Delta T_w = \frac{P}{\dot m\, c_w}
$$

for the heat $P$ taken by the mass flow $\dot m$: 1 kW warms 1 L/min by 14.4 K.

## Contacts

Two pressed surfaces touch only at the tops of their roughness. In vacuum there is no gas to help, so $h_c$ ranges from
some 10² W/m²/K (steel, light load) to more than 10⁴ (soft copper, high load). These are only orders of
magnitude. If a result depends on a contact, vary it by a factor of ten, or measure.

## What is left out

Changes in time, conductivities that depend on the temperature, thermal stress and radiation. The light is absorbed at the surface;
photons of many tens of keV go some way into the metal, which lowers the peak.

## Literature

- H. S. Carslaw and J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed. (Clarendon Press, Oxford, 1959),
  paperback 1986, ISBN 978-0-19-853368-9.
- V. Gnielinski, *Heat Transfer in Pipe Flow*, chapter G1 of the VDI Heat Atlas (Springer, 2010),
  [doi:10.1007/978-3-540-77877-6_23](https://doi.org/10.1007/978-3-540-77877-6_23): equations 26, 27, 29 and 30.
