---
myst:
  html_meta:
    description: "Longitudinal impedance of a round resistive beam pipe and the heating by bunches, with Shinku's Hamon module."
---

# Hamon: impedance of the chamber

`shinku.hamon` is about the electromagnetic fields that the bunches leave behind in the chamber: the impedance, and the power that
the beam loses to it. It is new. So far it has the resistance of a round beam pipe; it needs no SAD and is called
from Python only. Its functions may still change, and they have been tested against theory, not against measurements.

## Impedance of the wall

The image current of the bunch flows in a thin layer of the wall, whose resistance takes energy from the beam. For a
beam on the axis of a round beam pipe, at the speed of light, `wall_impedance` gives the longitudinal impedance per length:

$$
\frac{Z_\parallel}{L} = \frac{Z_s}{2\pi b}, \qquad Z_s = (1 + i) \sqrt{\frac{\omega\mu}{2\sigma}}, \qquad
\delta = \sqrt{\frac{2}{\omega\mu\sigma}}
$$

with the inner radius $b$ [m], the conductivity $\sigma$ [S/m] and the permeability $\mu$ of the wall. $Z_s$ [Ω] is the
surface impedance and $\delta$ [m] the skin depth.

```python
from shinku.hamon.impedance import frequency_range, skin_depth, wall_impedance

z = wall_impedance(1e9, 0.020, 5.8e7)              # 1 GHz, copper: 0.0657 + 0.0657i ohm/m
low, high = frequency_range(0.020, 5.8e7, 2e-3)    # where this holds to 1 %, for a wall of 2 mm
```

![Impedance per length of round beam pipes of three metals against the frequency](img/impedance.png)

| 20 mm inner radius, 2 mm wall | Skin depth at 1 GHz | Re = Im at 1 GHz | Range for 1 % |
|---|---|---|---|
| copper, 5.8 × 10⁷ S/m | 2.09 µm | 0.0657 Ω/m | 55 kHz to 133 GHz |
| aluminium, 3.5 × 10⁷ S/m | 2.69 µm | 0.0845 Ω/m | 90 kHz to 113 GHz |
| stainless steel, 1.4 × 10⁶ S/m | 13.5 µm | 0.423 Ω/m | 2.3 MHz to 39 GHz |

- **Convention:** time goes as $e^{+i\omega t}$. For $e^{-i\omega t}$ take the complex conjugate, and the same for negative frequencies. The
  real part is positive: the beam loses energy.
- **Range:** below it, the skin depth is no longer small against the wall and the radius; above it, the field in the
  beam pipe changes the current in the wall. The function gives a value outside the range too, without a warning.
- At 0 the result is 0, so that integrals over the frequency can start there. This is not the resistance for a direct
  current.
- **Not included:** coatings, roughness, steps, gaps and other shapes than round. In good conductors at high frequencies the mean free
  path of the electrons matters as well (anomalous skin effect), and `frequency_range` does not know this: in copper at room
  temperature it is 0.04 µm, a tenth of the skin depth at 29 GHz.

```bash
python3 examples/hamon/impedance.py out         # the table and the figure
```

## Power lost by the bunches

```python
from shinku.hamon.loss import bunch_heating, wall_loss_factor

k = wall_loss_factor(0.045, 6e-3)                  # V/C for each metre: radius, rms bunch length
bunch_heating(1.0, 1000, f_rev, k)                 # W/m at 1 A in 1000 bunches
```

`wall_loss_factor` is the integral of the impedance above over the spectrum of a Gaussian bunch. It takes the resistivity
$1/\sigma$; the default is that of copper. `bunch_heating` is $k I^2 / (N_b f_\mathrm{rev})$ for equal bunches, if no field
is left when the next bunch comes. It is the power that the beam loses, not where in the chamber it is absorbed. What the
warmer wall gives off: [thermal desorption](kiryu.md#thermal-desorption).

## Checks

`tests/test_hamon.py`: `wall_impedance` against the field in the beam pipe and the metal with Bessel functions, with the finite
wall: inside `frequency_range` the difference stays within the tolerance, for four pipes and three tolerances. The integral over
a Gaussian bunch gives `wall_loss_factor`, to 10⁻⁶.
