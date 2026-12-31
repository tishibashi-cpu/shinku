---
myst:
  html_meta:
    description: "Explore Shinku simulation benchmarks and comparisons with analytical theory, SAD, and synrad3d for particle accelerator vacuum systems."
---

# Benchmarks

`benchmarks/run.py` compares Kosen (Shinku's synchrotron light) with theory, with
SAD's `PhotonList` and with synrad3d. All cases are invented: a single bend, and the ring of
`examples/test_ring` with a chamber that has a mask, a taper, steps and an
antechamber. The tables below are its output (2026-12-24 to 2026-12-27, Shinku 0.1.0,
default seeds). `analytic` and `sad` were repeated on 2026-12-31 with Shinku 0.2.2 and SAD from the tag
[shinku-0.1.3](sad_build.md): all rows within their limits.

```bash
python3 benchmarks/run.py analytic
SHINKU_SAD=... python3 benchmarks/run.py sad --particles 1000
SHINKU_SAD=... python3 benchmarks/run.py synrad3d --program .../synrad3d \
    --reflectivity .../Cu_0nmCu.dat --photons 1500000 --seeds 2
python3 benchmarks/run.py published        # no other program needed
```

SAD must be a build that agrees with both checks of [sadcheck.md](sadcheck.md). synrad3d is only
run as an external program; the results are those of a build with corrections (the
sign of the photon slopes, [direct.md](direct.md)), which do not matter for this case.

"ok" means a difference within 4 standard deviations of the reference or a small
relative limit (`run.py`); a table of this length is expected to show a few rows at
2 to 3 standard deviations. "known" marks differences with a known reason.

## Summary

* **Theory:** power, photon rate and critical energy are exact; the place where the
  light lands 5e-4 or better, its height 1e-3, the spectrum 1e-3 (4e-3 for the
  photons far above the critical energy, from the finite number of opening angles).
  Photons above an energy ([photons.md](photons.md)): 4e-4 or better up to E_c, 3e-3 at 3 E_c.
* **SAD:** all rows, energies, elements and places on the wall, agree within 1.3
  standard deviations (total power 0.3 %).
* **synrad3d:** apart from the known differences, all rows agree, without
  and with reflections; the power absorbed after one and after 2 to 5 reflections
  within 1 %. The number of absorbed photons above 10, 30 and 1000 eV, by region: within
  0.5 % without reflections (0.8 % where few photons land), and with reflections within
  0.6 %, or within statistics where few photons land.

* **Published curves of synrad3d and Synrad+** (below): with a rough surface Kosen agrees with
  synrad3d within 6 % from 40 eV to 20 keV, and with the reflection model of Synrad+ put in,
  with Synrad+ within 7 % (square section; round 11 %) except where the tables of the
  reflectivities differ.

Known differences from synrad3d:

* The entrance ramp of the first bend begins inside the vertical bend in front of it.
  synrad3d then radiates these ends with a hard edge ("pipe in front of the mask", BV
  and BVN), Kosen keeps the ramps. SAD agrees with Kosen.
* The light of quadrupoles goes with the square of the small distance of the orbit
  from their axis; the closed orbit of the lattice converted for synrad3d differs by
  0.1 mm. SAD agrees with Kosen. (1e-4 of the total power.)

* The light absorbed after more than 5 reflections is 6 % lower in Kosen (2e-5 of the
  total power). The two agree up to 11 reflections; after 12 or more it is 2.5 W in
  synrad3d and 1.2 W in Kosen. The cause is that Kosen's walls are flat triangles.
  On the curved outer wall of a bend, light at less than about 1 mrad makes many tiny
  hops, but only one per triangle (some cm long) on flat ones. The same scattering code
  of Kosen on an exactly curved wall gives 2.1 times the light after 12 or more
  reflections, the ratio seen here. The total power (0.01 %) and, within statistics,
  the places where the light is absorbed do not change; only the count of reflections
  does. A smaller `tol` in `to_scene` brings the count closer, but slowly.

What the comparison corrected in Kosen: reflectivity tables were interpolated
linearly in R. The usual files have angles 1 to 5 degrees apart, where R falls
steeply, and too much light was reflected (up to 10 % more after several
reflections). `Reflectivity.from_table` and `read_synrad3d` now interpolate log R.
`from_layers`, which computes R on a fine grid, was not affected.

Comparisons on real rings are summarized in [direct.md](direct.md), [reflection.md](reflection.md)
and [heat.md](heat.md).

## Theory

### Light of one bend in a rectangular pipe

| Quantity | theory | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| power 2/3 r_e mc² γ⁴ θ/ρ · I | 4529.29 W | 4529.29 | +3.5e-14 |  | ok |
| photon rate 5α/(2√3) γθ · I/e | 3.23336e+19 1/s | 3.23336e+19 | +1.3e-14 |  | ok |
| critical energy 3/2 ħc γ³/ρ | 2839.41 eV | 2839.41 | +0.0e+00 |  | ok |
| power on the wall 1 to 2 m behind the bend | 587.513 W | 587.243 | -4.6e-04 |  | ok |
| power on the wall 2 to 4 m behind the bend | 513.594 W | 513.584 | -1.8e-05 |  | ok |
| power on the wall 4 to 8 m behind the bend | 325.703 W | 325.709 | +1.8e-05 |  | ok |
| rms height of the power at 3 m | 0.364165 mm | 0.364535 | +1.0e-03 |  | ok |

### Spectrum of the light on the wall

| Quantity | theory | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| power, 0.01 to 0.1 E_c | 166.151 W | 166.31 | +9.6e-04 |  | ok |
| photons, 0.01 to 0.1 E_c | 8.43211e+18 1/s | 8.43701e+18 | +5.8e-04 |  | ok |
| power, 0.1 to 1 E_c | 1970.2 W | 1969.79 | -2.0e-04 |  | ok |
| photons, 0.1 to 1 E_c | 1.15188e+19 1/s | 1.15168e+19 | -1.7e-04 |  | ok |
| power, 1 to 3 E_c | 1764.96 W | 1764.21 | -4.3e-04 |  | ok |
| photons, 1 to 3 E_c | 2.44255e+18 1/s | 2.44262e+18 | +2.7e-05 |  | ok |
| power, 3 to 8 E_c | 376.735 W | 377.65 | +2.4e-03 |  | ok |
| photons, 3 to 8 E_c | 2.1445e+17 1/s | 2.15367e+17 | +4.3e-03 |  | ok |
| mean energy 8/(15√3) E_c | 874.311 eV | 874.115 | -2.2e-04 |  | ok |

### Photons above an energy on the wall

| Quantity | theory | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| photons above 0.001 E_c (2.84 eV) | 2.68683e+19 1/s | 2.68792e+19 | +4.1e-04 |  | ok |
| photons above 0.003 E_c (8.52 eV) | 2.52212e+19 1/s | 2.52288e+19 | +3.0e-04 |  | ok |
| photons above 0.01 E_c (28.4 eV) | 2.26088e+19 1/s | 2.26136e+19 | +2.1e-04 |  | ok |
| photons above 0.1 E_c (284 eV) | 1.41767e+19 1/s | 1.4178e+19 | +9.2e-05 |  | ok |
| photons above 1 E_c (2.84e+03 eV) | 2.65789e+18 1/s | 2.65806e+18 | +6.4e-05 |  | ok |
| photons above 3 E_c (8.52e+03 eV) | 2.15336e+17 1/s | 2.15869e+17 | +2.5e-03 |  | ok |

### Reflected light, constant reflectivity 0.8, ring closed on itself

| Quantity | theory | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| absorbed at the first hit, 1 - R | 0.2  | 0.2 | +6.9e-16 |  | ok |
| absorbed after 1 reflections, (1 - R) R^1 | 0.16  | 0.160006 | +4.0e-05 |  | ok |
| absorbed after 2 reflections, (1 - R) R^2 | 0.128  | 0.128005 | +4.0e-05 |  | ok |
| absorbed after 5 reflections, (1 - R) R^5 | 0.065536  | 0.0655386 | +4.0e-05 |  | ok |
| absorbed after 10 reflections, (1 - R) R^10 | 0.0214748  | 0.0214757 | +4.0e-05 |  | ok |
| photons above 10 eV absorbed after 0 reflections | 0.2  | 0.2 | -4.2e-16 |  | ok |
| photons above 10 eV absorbed after 1 reflections | 0.16  | 0.160067 | +4.2e-04 |  | ok |
| photons above 10 eV absorbed after 5 reflections | 0.065536  | 0.0655633 | +4.2e-04 |  | ok |
| photons above 10 eV that arrive, 1 / (1 - R) | 5  | 5.00253 | +5.1e-04 |  | ok |
| sum of everything | 1  | 1.00004 | +4.1e-05 |  | ok |

## SAD

### SAD's PhotonList, whole ring, 1000 particles, 1 A

| Quantity | SAD | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| power | 857620 ± 2.5e+03 W | 860068 | +2.9e-03 | +1.0 | ok |
| power of B | 857270 ± 2.5e+03 W | 859736 | +2.9e-03 | +1.0 | ok |
| power of BV | 79.4645 ± 10 W | 74.3595 | -6.4e-02 | -0.5 | ok |
| power of BVN | 80.3121 ± 11 W | 74.3589 | -7.4e-02 | -0.6 | ok |
| power of QD | 103.539 ± 5.4 W | 97.0667 | -6.3e-02 | -1.2 | ok |
| power of QF | 80.1576 ± 4.6 W | 82.746 | +3.2e-02 | +0.6 | ok |
| photons per particle | 522.207 ± 0.72  | 521.645 | -1.1e-03 | -0.8 | ok |

0 of 52835 photons of SAD hit nothing

### The photons of SAD traced to the test chamber

| Quantity | SAD | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| pipe in front of the mask | 10845.4 ± 2.7e+02 W | 10647.4 | -1.8e-02 | -0.7 | ok |
| mask | 2246.53 ± 1.2e+02 W | 2242.06 | -2.0e-03 | -0.0 | ok |
| shadow and pipe behind it | 5448.83 ± 2e+02 W | 5484.43 | +6.5e-03 | +0.2 | ok |
| taper and round pipe | 2734.09 ± 1.4e+02 W | 2699.78 | -1.3e-02 | -0.2 | ok |
| antechamber | 10111.2 ± 2.8e+02 W | 9786.98 | -3.2e-02 | -1.2 | ok |
| round pipe to the step | 349.329 ± 47 W | 289.184 | -1.7e-01 | -1.3 | ok |
| pipe with a small mask | 9543.1 ± 2.6e+02 W | 9696.62 | +1.6e-02 | +0.6 | ok |
| 20 to 40 m | 43439.5 ± 5.6e+02 W | 43500.3 | +1.4e-03 | +0.1 | ok |

### Number of these photons on the wall

| Quantity | SAD | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| above 10 eV: pipe in front of the mask | 3.63193e+19 ± 4.8e+17 1/s | 3.54458e+19 | -2.4e-02 | -1.8 | ok |
| above 10 eV: mask | 8.42604e+18 ± 2.3e+17 1/s | 8.10733e+18 | -3.8e-02 | -1.4 | ok |
| above 10 eV: shadow and pipe behind it | 1.66836e+19 ± 3.2e+17 1/s | 1.69834e+19 | +1.8e-02 | +0.9 | ok |
| above 10 eV: taper and round pipe | 8.46973e+18 ± 2.3e+17 1/s | 8.36025e+18 | -1.3e-02 | -0.5 | ok |
| above 10 eV: antechamber | 3.1813e+19 ± 4.5e+17 1/s | 3.15062e+19 | -9.6e-03 | -0.7 | ok |
| above 10 eV: round pipe to the step | 1.07354e+18 ± 8.2e+16 1/s | 8.92952e+17 | -1.7e-01 | -2.2 | ok |
| above 10 eV: pipe with a small mask | 3.14385e+19 ± 4.4e+17 1/s | 3.1244e+19 | -6.2e-03 | -0.4 | ok |
| above 10 eV: 20 to 40 m | 1.38237e+20 ± 9.3e+17 1/s | 1.39258e+20 | +7.4e-03 | +1.1 | ok |
| above 30 eV: pipe in front of the mask | 3.34358e+19 ± 4.6e+17 1/s | 3.24942e+19 | -2.8e-02 | -2.1 | ok |
| above 30 eV: mask | 7.67706e+18 ± 2.2e+17 1/s | 7.39066e+18 | -3.7e-02 | -1.3 | ok |
| above 30 eV: shadow and pipe behind it | 1.5429e+19 ± 3.1e+17 1/s | 1.56869e+19 | +1.7e-02 | +0.8 | ok |
| above 30 eV: taper and round pipe | 7.87054e+18 ± 2.2e+17 1/s | 7.72181e+18 | -1.9e-02 | -0.7 | ok |
| above 30 eV: antechamber | 2.93663e+19 ± 4.3e+17 1/s | 2.90059e+19 | -1.2e-02 | -0.8 | ok |
| above 30 eV: round pipe to the step | 9.86158e+17 ± 7.8e+16 1/s | 8.25128e+17 | -1.6e-01 | -2.1 | ok |
| above 30 eV: pipe with a small mask | 2.88919e+19 ± 4.2e+17 1/s | 2.87618e+19 | -4.5e-03 | -0.3 | ok |
| above 30 eV: 20 to 40 m | 1.27389e+20 ± 8.9e+17 1/s | 1.28284e+20 | +7.0e-03 | +1.0 | ok |
| above 1000 eV: pipe in front of the mask | 1.49047e+19 ± 3.1e+17 1/s | 1.43487e+19 | -3.7e-02 | -1.8 | ok |
| above 1000 eV: mask | 3.18941e+18 ± 1.4e+17 1/s | 3.13735e+18 | -1.6e-02 | -0.4 | ok |
| above 1000 eV: shadow and pipe behind it | 7.29632e+18 ± 2.1e+17 1/s | 7.3186e+18 | +3.1e-03 | +0.1 | ok |
| above 1000 eV: taper and round pipe | 3.76363e+18 ± 1.5e+17 1/s | 3.60244e+18 | -4.3e-02 | -1.1 | ok |
| above 1000 eV: antechamber | 1.34005e+19 ± 2.9e+17 1/s | 1.32103e+19 | -1.4e-02 | -0.7 | ok |
| above 1000 eV: round pipe to the step | 4.80596e+17 ± 5.5e+16 1/s | 3.85962e+17 | -2.0e-01 | -1.7 | ok |
| above 1000 eV: pipe with a small mask | 1.30198e+19 ± 2.9e+17 1/s | 1.30889e+19 | +5.3e-03 | +0.2 | ok |
| above 1000 eV: 20 to 40 m | 5.83082e+19 ± 6e+17 1/s | 5.8656e+19 | +6.0e-03 | +0.6 | ok |

### Spectrum of these photons

| Quantity | SAD | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| power, 10 to 100 eV | 404.379 ± 4.9 W | 400.822 | -8.8e-03 | -0.7 | ok |
| photons, 10 to 100 eV | 5.6754e+19 ± 6e+17 1/s | 5.68682e+19 | +2.0e-03 | +0.2 | ok |
| power, 100 to 1000 eV | 7176.98 ± 65 W | 7124.87 | -7.3e-03 | -0.8 | ok |
| photons, 100 to 1000 eV | 1.05294e+20 ± 8.1e+17 1/s | 1.04938e+20 | -3.4e-03 | -0.4 | ok |
| power, 1000 to 10000 eV | 57627.6 ± 5.2e+02 W | 57086.6 | -9.4e-03 | -1.0 | ok |
| photons, 1000 to 10000 eV | 1.07691e+20 ± 8.2e+17 1/s | 1.07103e+20 | -5.5e-03 | -0.7 | ok |
| power, 10000 to 100000 eV | 21434.3 ± 5.9e+02 W | 21528 | +4.4e-03 | +0.2 | ok |
| photons, 10000 to 100000 eV | 9.13757e+18 ± 2.4e+17 1/s | 9.19646e+18 | +6.4e-03 | +0.2 | ok |

## synrad3d

### synrad3d, reflection off, 3.6e+06 photons, 1 A

| Quantity | synrad3d | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| power on the wall | 86402.9 ± 96 W | 86161 | -2.8e-03 | -2.5 | ok |
| pipe in front of the mask | 10850.3 ± 34 W | 10647.4 | -1.9e-02 | -6.0 | known |
| mask | 2245.64 ± 15 W | 2242.06 | -1.6e-03 | -0.2 | ok |
| shadow and pipe behind it | 5510.46 ± 24 W | 5484.43 | -4.7e-03 | -1.1 | ok |
| taper and round pipe | 2708.77 ± 17 W | 2699.78 | -3.3e-03 | -0.5 | ok |
| antechamber | 9756.89 ± 32 W | 9786.98 | +3.1e-03 | +0.9 | ok |
| round pipe to the step | 280.98 ± 5.5 W | 289.184 | +2.9e-02 | +1.5 | ok |
| pipe with a small mask | 9720.7 ± 32 W | 9696.62 | -2.5e-03 | -0.7 | ok |
| 20 to 40 m | 43509.4 ± 68 W | 43500.3 | -2.1e-04 | -0.1 | ok |
| above 10 eV: pipe in front of the mask | 3.55088e+19 ± 5.7e+16 1/s | 3.54458e+19 | -1.8e-03 | -1.1 | ok |
| above 10 eV: mask | 8.11686e+18 ± 2.7e+16 1/s | 8.10733e+18 | -1.2e-03 | -0.3 | ok |
| above 10 eV: shadow and pipe behind it | 1.69546e+19 ± 3.9e+16 1/s | 1.69834e+19 | +1.7e-03 | +0.7 | ok |
| above 10 eV: taper and round pipe | 8.35228e+18 ± 2.8e+16 1/s | 8.36025e+18 | +9.5e-04 | +0.3 | ok |
| above 10 eV: antechamber | 3.14617e+19 ± 5.4e+16 1/s | 3.15062e+19 | +1.4e-03 | +0.8 | ok |
| above 10 eV: round pipe to the step | 8.89878e+17 ± 9e+15 1/s | 8.92952e+17 | +3.5e-03 | +0.3 | ok |
| above 10 eV: pipe with a small mask | 3.11897e+19 ± 5.3e+16 1/s | 3.1244e+19 | +1.7e-03 | +1.0 | ok |
| above 10 eV: 20 to 40 m | 1.39123e+20 ± 1.1e+17 1/s | 1.39258e+20 | +9.7e-04 | +1.2 | ok |
| above 30 eV: pipe in front of the mask | 3.26206e+19 ± 5.5e+16 1/s | 3.24942e+19 | -3.9e-03 | -2.3 | ok |
| above 30 eV: mask | 7.40035e+18 ± 2.6e+16 1/s | 7.39066e+18 | -1.3e-03 | -0.4 | ok |
| above 30 eV: shadow and pipe behind it | 1.56777e+19 ± 3.8e+16 1/s | 1.56869e+19 | +5.9e-04 | +0.2 | ok |
| above 30 eV: taper and round pipe | 7.71499e+18 ± 2.7e+16 1/s | 7.72181e+18 | +8.8e-04 | +0.3 | ok |
| above 30 eV: antechamber | 2.89786e+19 ± 5.1e+16 1/s | 2.90059e+19 | +9.4e-04 | +0.5 | ok |
| above 30 eV: round pipe to the step | 8.20984e+17 ± 8.7e+15 1/s | 8.25128e+17 | +5.0e-03 | +0.5 | ok |
| above 30 eV: pipe with a small mask | 2.87193e+19 ± 5.1e+16 1/s | 2.87618e+19 | +1.5e-03 | +0.8 | ok |
| above 30 eV: 20 to 40 m | 1.28156e+20 ± 1.1e+17 1/s | 1.28284e+20 | +1.0e-03 | +1.2 | ok |
| above 1000 eV: pipe in front of the mask | 1.45739e+19 ± 3.6e+16 1/s | 1.43487e+19 | -1.5e-02 | -6.2 | known |
| above 1000 eV: mask | 3.1519e+18 ± 1.7e+16 1/s | 3.13735e+18 | -4.6e-03 | -0.9 | ok |
| above 1000 eV: shadow and pipe behind it | 7.33091e+18 ± 2.6e+16 1/s | 7.3186e+18 | -1.7e-03 | -0.5 | ok |
| above 1000 eV: taper and round pipe | 3.60605e+18 ± 1.8e+16 1/s | 3.60244e+18 | -1.0e-03 | -0.2 | ok |
| above 1000 eV: antechamber | 1.31827e+19 ± 3.5e+16 1/s | 1.32103e+19 | +2.1e-03 | +0.8 | ok |
| above 1000 eV: round pipe to the step | 3.82889e+17 ± 5.9e+15 1/s | 3.85962e+17 | +8.0e-03 | +0.5 | ok |
| above 1000 eV: pipe with a small mask | 1.30985e+19 ± 3.5e+16 1/s | 1.30889e+19 | -7.4e-04 | -0.3 | ok |
| above 1000 eV: 20 to 40 m | 5.86331e+19 ± 7.3e+16 1/s | 5.8656e+19 | +3.9e-04 | +0.3 | ok |
| power, 30 to 300 eV | 1631.48 ± 2.1 W | 1636.63 | +3.2e-03 | +2.5 | ok |
| power, 300 to 3000 eV | 23502.3 ± 24 W | 23478.3 | -1.0e-03 | -1.0 | ok |
| power, 3000 to 30000 eV | 60319.3 ± 90 W | 60136.5 | -3.0e-03 | -2.0 | ok |
| from B | 86222.9 ± 96 W | 85990.3 | -2.7e-03 | -2.4 | ok |
| from BV | 79.7004 ± 1.3 W | 74.3595 | -6.7e-02 | -4.2 | known |
| from BVN | 80.9988 ± 1.3 W | 74.3589 | -8.2e-02 | -5.2 | known |
| from QF | 7.64392 ± 0.17 W | 10.5771 | +3.8e-01 | +17.7 | known |

The rows "from ..." do not add up to the power on the wall: synrad3d gives the place of emission, and
the outer halves of the ramps of the bends lie in the drifts next to them. That light, 0.8 % of the total, is
counted to B here. The rest, 12 W, comes from the other quadrupoles and the steering bend.

### synrad3d, reflection on, 3.3e+06 photons, 1 A

| Quantity | synrad3d | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| power on the wall | 86252.9 ± 1e+02 W | 86150.1 | -1.2e-03 | -1.0 | ok |
| pipe in front of the mask | 10607.4 ± 36 W | 10437.1 | -1.6e-02 | -4.8 | known |
| mask | 2213.24 ± 15 W | 2243.39 | +1.4e-02 | +2.0 | ok |
| shadow and pipe behind it | 5420.71 ± 26 W | 5417.77 | -5.4e-04 | -0.1 | ok |
| taper and round pipe | 2825.89 ± 18 W | 2810.42 | -5.5e-03 | -0.8 | ok |
| antechamber | 9801.58 ± 34 W | 9793.81 | -7.9e-04 | -0.2 | ok |
| round pipe to the step | 246 ± 5.7 W | 253.364 | +3.0e-02 | +1.3 | ok |
| pipe with a small mask | 9630.02 ± 34 W | 9638.96 | +9.3e-04 | +0.3 | ok |
| 20 to 40 m | 43429.9 ± 72 W | 43454.7 | +5.7e-04 | +0.3 | ok |
| above 10 eV: pipe in front of the mask | 3.16251e+19 ± 9.6e+16 1/s | 3.14978e+19 | -4.0e-03 | -1.3 | ok |
| above 10 eV: mask | 6.83101e+18 ± 3.1e+16 1/s | 6.85215e+18 | +3.1e-03 | +0.7 | ok |
| above 10 eV: shadow and pipe behind it | 1.69125e+19 ± 7.2e+16 1/s | 1.69518e+19 | +2.3e-03 | +0.5 | ok |
| above 10 eV: taper and round pipe | 1.09266e+19 ± 6.3e+16 1/s | 1.09616e+19 | +3.2e-03 | +0.6 | ok |
| above 10 eV: antechamber | 3.09117e+19 ± 9.6e+16 1/s | 3.10593e+19 | +4.8e-03 | +1.5 | ok |
| above 10 eV: round pipe to the step | 1.33084e+18 ± 2.2e+16 1/s | 1.34711e+18 | +1.2e-02 | +0.7 | ok |
| above 10 eV: pipe with a small mask | 2.9949e+19 ± 9.1e+16 1/s | 3.00131e+19 | +2.1e-03 | +0.7 | ok |
| above 10 eV: 20 to 40 m | 1.38653e+20 ± 1.9e+17 1/s | 1.38933e+20 | +2.0e-03 | +1.5 | ok |
| above 30 eV: pipe in front of the mask | 2.95119e+19 ± 8.9e+16 1/s | 2.9351e+19 | -5.5e-03 | -1.8 | ok |
| above 30 eV: mask | 6.42886e+18 ± 3e+16 1/s | 6.43704e+18 | +1.3e-03 | +0.3 | ok |
| above 30 eV: shadow and pipe behind it | 1.54495e+19 ± 6.5e+16 1/s | 1.54872e+19 | +2.4e-03 | +0.6 | ok |
| above 30 eV: taper and round pipe | 9.93991e+18 ± 5.7e+16 1/s | 9.95538e+18 | +1.6e-03 | +0.3 | ok |
| above 30 eV: antechamber | 2.86339e+19 ± 8.8e+16 1/s | 2.86704e+19 | +1.3e-03 | +0.4 | ok |
| above 30 eV: round pipe to the step | 1.13879e+18 ± 2e+16 1/s | 1.16426e+18 | +2.2e-02 | +1.3 | ok |
| above 30 eV: pipe with a small mask | 2.75799e+19 ± 8.3e+16 1/s | 2.76719e+19 | +3.3e-03 | +1.1 | ok |
| above 30 eV: 20 to 40 m | 1.27918e+20 ± 1.7e+17 1/s | 1.28232e+20 | +2.5e-03 | +1.8 | ok |
| above 1000 eV: pipe in front of the mask | 1.42362e+19 ± 4e+16 1/s | 1.40816e+19 | -1.1e-02 | -3.9 | ok |
| above 1000 eV: mask | 3.21137e+18 ± 1.8e+16 1/s | 3.21515e+18 | +1.2e-03 | +0.2 | ok |
| above 1000 eV: shadow and pipe behind it | 7.0962e+18 ± 2.8e+16 1/s | 7.13479e+18 | +5.4e-03 | +1.4 | ok |
| above 1000 eV: taper and round pipe | 3.73721e+18 ± 2.2e+16 1/s | 3.72344e+18 | -3.7e-03 | -0.6 | ok |
| above 1000 eV: antechamber | 1.32475e+19 ± 3.9e+16 1/s | 1.32647e+19 | +1.3e-03 | +0.4 | ok |
| above 1000 eV: round pipe to the step | 2.74217e+17 ± 6.6e+15 1/s | 2.90851e+17 | +6.1e-02 | +2.5 | ok |
| above 1000 eV: pipe with a small mask | 1.2971e+19 ± 3.8e+16 1/s | 1.29858e+19 | +1.1e-03 | +0.4 | ok |
| above 1000 eV: 20 to 40 m | 5.85468e+19 ± 8.2e+16 1/s | 5.86135e+19 | +1.1e-03 | +0.8 | ok |
| power, 30 to 300 eV | 1631.31 ± 2.2 W | 1636.49 | +3.2e-03 | +2.4 | ok |
| power, 300 to 3000 eV | 23477.8 ± 25 W | 23478.1 | +1.2e-05 | +0.0 | ok |
| power, 3000 to 30000 eV | 60227.9 ± 95 W | 60136.5 | -1.5e-03 | -1.0 | ok |
| absorbed after 1 reflection | 6473.67 ± 14 W | 6511.76 | +5.9e-03 | +2.6 | ok |
| absorbed after 2 to 5 | 1656.27 ± 5.7 W | 1667.37 | +6.7e-03 | +1.9 | ok |
| absorbed after more | 33.015 ± 0.38 W | 31.0623 | -5.9e-02 | -5.1 | known |

## Time

The first 38 m of the test ring with the test chamber, reflections as above, one thread each
(a cloud machine of 2026; only the ratios mean something):

| | time | standard error of the total power |
|---|---|---|
| Kosen, light without reflections | 33 s | none |
| Kosen, with 100,000 macro-photons for the reflected light | 46 s | 16 W |
| synrad3d, reflection off, 360,000 photons | 6 s | 304 W |
| synrad3d, reflection on, 360,000 photons | 19 s | 303 W |

The statistical error of synrad3d is that of all the light, that of Kosen only of the part that is
reflected. For the error of Kosen in the regions above, synrad3d would need 1e7 to 1.4e8 photons,
10 minutes to 2 hours. For a quick look with an error of 1 % synrad3d is faster.

## Published curves of synrad3d and Synrad+

A. Natochii, arXiv:2408.11709v4 (2026), compares SynradG4 (Geant4 with the reflection
model of Synrad+), Synrad+, synrad3d and Geant4 in an invented copper pipe of 50 m: a
bend of 5 m and 10 mrad, 18 GeV, 1 A, a beam without size. The result is the spectrum of
the photons absorbed between 40 and 45 m, after several reflections, for a mirror (Setup-1)
and for a surface with sigma = 50 nm and T = 10 um (Setup-3).

`run.py published` repeats it with Kosen. The curves are the sums, in bands of energy, over the
bins of Fig. 8, taken from the lines of the vector figures in the arXiv source, so they have no
reading error. The aperture is read by eye from the drawing of the pipe: half size 25 mm to 20 m,
20 mm from 25 to 30 m, 10 mm from 35 m. The paper does not give the shape of the section; square
and round ones are computed. The limit of a row is 20 %. Version 4 of the paper corrected the
reflection model of SynradG4, and its curves replace those of version 3 that were used here before.

* **Mirror.** Within 4 % of synrad3d up to 8 keV and 9 % up to 13 keV; within 3 % of Synrad+ up to
  5 keV except at 800 to 1000 eV. The other bands, "known" in the table, are those where the published
  codes differ from each other as well: we take this for differences of their tables of reflectivities
  (at the L edge of copper, 933 eV, and above 5 keV), which we have not seen.
* **Rough surface.** The curve of synrad3d is met with Kosen's own distribution (Kirchhoff), that of
  Synrad+ with its Gaussian angles put into Kosen. The band of 800 to 1000 eV is 20 % off, as it
  is for the mirror.
* **Which angle.** Synrad+ gives up to three times the photons of synrad3d above 1 keV and 20 % fewer
  below 100 eV. Replacing one angle at a time by the exact one shows why: with the exact angle to the
  surface ("polar") and the Gaussian azimuth, all bands agree with the exact distribution within
  9 %; with the exact azimuth and the Gaussian polar angle nothing changes. The Gaussian
  approximation of the polar angle is the reason, not the angle out of the plane of incidence.
* **High-energy limit.** The Gaussian widths were fitted for g >> 1 ([reflection.md](reflection.md)). The exact distribution in
  that limit differs from the full one only at 40 to 100 eV, by 8 %, so this limit is not the reason
  either.

### Published pipe, square section, photons

| Quantity | figure | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| mirror, synrad3d, 40-100 eV | 1.218e+17 ± 6e+14 1/s | 1.18599e+17 | -2.6e-02 | -5.3 | ok |
| mirror, synrad3d, 100-200 eV | 1.216e+17 ± 8e+14 1/s | 1.22699e+17 | +9.0e-03 | +1.4 | ok |
| mirror, synrad3d, 200-300 eV | 8.327e+16 ± 4.5e+14 1/s | 8.40471e+16 | +9.3e-03 | +1.7 | ok |
| mirror, synrad3d, 300-500 eV | 1.2e+17 ± 3.8e+14 1/s | 1.20541e+17 | +4.5e-03 | +1.4 | ok |
| mirror, synrad3d, 500-800 eV | 1.28e+17 ± 7.2e+14 1/s | 1.29118e+17 | +8.7e-03 | +1.6 | ok |
| mirror, synrad3d, 800-1000 eV | 5.45e+16 ± 3.5e+14 1/s | 5.38904e+16 | -1.1e-02 | -1.8 | ok |
| mirror, synrad3d, 1000-1500 eV | 9.467e+16 ± 3.9e+14 1/s | 9.49352e+16 | +2.8e-03 | +0.7 | ok |
| mirror, synrad3d, 1500-2000 eV | 7.987e+16 ± 3.3e+14 1/s | 7.9765e+16 | -1.3e-03 | -0.3 | ok |
| mirror, synrad3d, 2000-3000 eV | 1.163e+17 ± 4.8e+14 1/s | 1.17816e+17 | +1.3e-02 | +3.2 | ok |
| mirror, synrad3d, 3000-5000 eV | 1.091e+17 ± 3.8e+14 1/s | 1.13156e+17 | +3.7e-02 | +10.7 | ok |
| mirror, synrad3d, 5000-8000 eV | 5.854e+16 ± 3.6e+14 1/s | 5.63405e+16 | -3.8e-02 | -6.2 | ok |
| mirror, synrad3d, 8000-13000 eV | 4.263e+16 ± 3.6e+14 1/s | 3.91084e+16 | -8.3e-02 | -9.8 | ok |
| mirror, synrad3d, 13000-20000 eV | 2.556e+16 ± 2.1e+14 1/s | 1.47412e+16 | -4.2e-01 | -50.9 | known |
| mirror, Synrad+, 40-100 eV | 1.178e+17 ± 6e+14 1/s | 1.18599e+17 | +6.8e-03 | +1.3 | ok |
| mirror, Synrad+, 100-200 eV | 1.209e+17 ± 8e+14 1/s | 1.22699e+17 | +1.5e-02 | +2.3 | ok |
| mirror, Synrad+, 200-300 eV | 8.373e+16 ± 4.5e+14 1/s | 8.40471e+16 | +3.8e-03 | +0.7 | ok |
| mirror, Synrad+, 300-500 eV | 1.21e+17 ± 3.8e+14 1/s | 1.20541e+17 | -3.8e-03 | -1.2 | ok |
| mirror, Synrad+, 500-800 eV | 1.286e+17 ± 7.2e+14 1/s | 1.29118e+17 | +4.0e-03 | +0.7 | ok |
| mirror, Synrad+, 800-1000 eV | 4.439e+16 ± 3.5e+14 1/s | 5.38904e+16 | +2.1e-01 | +27.3 | known |
| mirror, Synrad+, 1000-1500 eV | 9.412e+16 ± 3.9e+14 1/s | 9.49352e+16 | +8.7e-03 | +2.1 | ok |
| mirror, Synrad+, 1500-2000 eV | 7.917e+16 ± 3.3e+14 1/s | 7.9765e+16 | +7.5e-03 | +1.8 | ok |
| mirror, Synrad+, 2000-3000 eV | 1.154e+17 ± 4.8e+14 1/s | 1.17816e+17 | +2.1e-02 | +5.1 | ok |
| mirror, Synrad+, 3000-5000 eV | 1.127e+17 ± 3.8e+14 1/s | 1.13156e+17 | +4.0e-03 | +1.2 | ok |
| mirror, Synrad+, 5000-8000 eV | 7.537e+16 ± 3.6e+14 1/s | 5.63405e+16 | -2.5e-01 | -53.5 | known |
| mirror, Synrad+, 8000-13000 eV | 5.723e+16 ± 3.6e+14 1/s | 3.91084e+16 | -3.2e-01 | -50.3 | known |
| mirror, Synrad+, 13000-20000 eV | 2.23e+16 ± 2.1e+14 1/s | 1.47412e+16 | -3.4e-01 | -35.6 | known |
| rough, synrad3d, 40-100 eV | 1.208e+17 ± 7e+14 1/s | 1.24296e+17 | +2.9e-02 | +5.0 | ok |
| rough, synrad3d, 100-200 eV | 9.928e+16 ± 8.2e+14 1/s | 9.95331e+16 | +2.5e-03 | +0.3 | ok |
| rough, synrad3d, 200-300 eV | 6.279e+16 ± 4.6e+14 1/s | 6.32119e+16 | +6.7e-03 | +0.9 | ok |
| rough, synrad3d, 300-500 eV | 7.634e+16 ± 4.5e+14 1/s | 7.65713e+16 | +3.0e-03 | +0.5 | ok |
| rough, synrad3d, 500-800 eV | 6.165e+16 ± 7.2e+14 1/s | 6.08153e+16 | -1.4e-02 | -1.2 | ok |
| rough, synrad3d, 800-1000 eV | 1.907e+16 ± 5.1e+14 1/s | 1.95785e+16 | +2.7e-02 | +1.0 | ok |
| rough, synrad3d, 1000-1500 eV | 2.673e+16 ± 3.2e+14 1/s | 2.67488e+16 | +7.0e-04 | +0.1 | ok |
| rough, synrad3d, 1500-2000 eV | 1.889e+16 ± 4.5e+14 1/s | 1.92116e+16 | +1.7e-02 | +0.7 | ok |
| rough, synrad3d, 2000-3000 eV | 2.356e+16 ± 4.2e+14 1/s | 2.29038e+16 | -2.8e-02 | -1.6 | ok |
| rough, synrad3d, 3000-5000 eV | 2.41e+16 ± 2.9e+14 1/s | 2.41075e+16 | +3.1e-04 | +0.0 | ok |
| rough, synrad3d, 5000-8000 eV | 1.944e+16 ± 4.1e+14 1/s | 1.95932e+16 | +7.9e-03 | +0.4 | ok |
| rough, synrad3d, 8000-13000 eV | 1.525e+16 ± 3.5e+14 1/s | 1.57203e+16 | +3.1e-02 | +1.3 | ok |
| rough, synrad3d, 13000-20000 eV | 1.075e+16 ± 1.2e+14 1/s | 1.11566e+16 | +3.8e-02 | +3.4 | ok |
| rough, Synrad+, 40-100 eV | 9.804e+16 ± 6.6e+14 1/s | 9.92844e+16 | +1.3e-02 | +1.9 | ok |
| rough, Synrad+, 100-200 eV | 8.784e+16 ± 7e+14 1/s | 8.73233e+16 | -5.9e-03 | -0.7 | ok |
| rough, Synrad+, 200-300 eV | 6.128e+16 ± 7e+14 1/s | 6.26405e+16 | +2.2e-02 | +2.0 | ok |
| rough, Synrad+, 300-500 eV | 8.871e+16 ± 1.2e+15 1/s | 8.80107e+16 | -7.9e-03 | -0.6 | ok |
| rough, Synrad+, 500-800 eV | 8.813e+16 ± 8.8e+14 1/s | 8.90594e+16 | +1.1e-02 | +1.1 | ok |
| rough, Synrad+, 800-1000 eV | 2.687e+16 ± 3e+14 1/s | 3.22638e+16 | +2.0e-01 | +17.7 | known |
| rough, Synrad+, 1000-1500 eV | 5.325e+16 ± 3.9e+14 1/s | 5.4062e+16 | +1.5e-02 | +2.1 | ok |
| rough, Synrad+, 1500-2000 eV | 4.232e+16 ± 8.7e+14 1/s | 4.32642e+16 | +2.2e-02 | +1.1 | ok |
| rough, Synrad+, 2000-3000 eV | 6.004e+16 ± 7.2e+14 1/s | 6.17423e+16 | +2.8e-02 | +2.4 | ok |
| rough, Synrad+, 3000-5000 eV | 6.781e+16 ± 4.6e+14 1/s | 6.80395e+16 | +3.4e-03 | +0.5 | ok |
| rough, Synrad+, 5000-8000 eV | 4.733e+16 ± 4.3e+14 1/s | 5.05909e+16 | +6.9e-02 | +7.5 | ok |
| rough, Synrad+, 8000-13000 eV | 3.442e+16 ± 1.3e+14 1/s | 3.32181e+16 | -3.5e-02 | -9.6 | ok |
| rough, Synrad+, 13000-20000 eV | 1.988e+16 ± 1.5e+14 1/s | 1.93066e+16 | -2.9e-02 | -3.9 | ok |

### Which angle matters: Gaussian angles against the exact distribution

| Quantity | exact | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| both Gaussian, 40-100 eV | 1.24296e+17 ± 9.6e+14 1/s | 9.92844e+16 | -2.0e-01 | -26.2 | known |
| both Gaussian, 100-200 eV | 9.95331e+16 ± 1.1e+15 1/s | 8.73233e+16 | -1.2e-01 | -11.3 | ok |
| both Gaussian, 200-300 eV | 6.32119e+16 ± 8.4e+14 1/s | 6.26405e+16 | -9.0e-03 | -0.7 | ok |
| both Gaussian, 300-500 eV | 7.65713e+16 ± 1.3e+15 1/s | 8.80107e+16 | +1.5e-01 | +8.7 | ok |
| both Gaussian, 500-800 eV | 6.08153e+16 ± 1.1e+15 1/s | 8.90594e+16 | +4.6e-01 | +24.8 | known |
| both Gaussian, 800-1000 eV | 1.95785e+16 ± 5.9e+14 1/s | 3.22638e+16 | +6.5e-01 | +21.5 | known |
| both Gaussian, 1000-1500 eV | 2.67488e+16 ± 5e+14 1/s | 5.4062e+16 | +1.0e+00 | +54.2 | known |
| both Gaussian, 1500-2000 eV | 1.92116e+16 ± 9.8e+14 1/s | 4.32642e+16 | +1.3e+00 | +24.6 | known |
| both Gaussian, 2000-3000 eV | 2.29038e+16 ± 8.3e+14 1/s | 6.17423e+16 | +1.7e+00 | +46.9 | known |
| both Gaussian, 3000-5000 eV | 2.41075e+16 ± 5.4e+14 1/s | 6.80395e+16 | +1.8e+00 | +80.9 | known |
| both Gaussian, 5000-8000 eV | 1.95932e+16 ± 6e+14 1/s | 5.05909e+16 | +1.6e+00 | +51.9 | known |
| both Gaussian, 8000-13000 eV | 1.57203e+16 ± 3.7e+14 1/s | 3.32181e+16 | +1.1e+00 | +46.8 | known |
| both Gaussian, 13000-20000 eV | 1.11566e+16 ± 1.9e+14 1/s | 1.93066e+16 | +7.3e-01 | +43.0 | known |
| exact polar angle, 40-100 eV | 1.24296e+17 ± 1.6e+15 1/s | 1.24185e+17 | -9.0e-04 | -0.1 | ok |
| exact polar angle, 100-200 eV | 9.95331e+16 ± 1.5e+15 1/s | 1.01099e+17 | +1.6e-02 | +1.1 | ok |
| exact polar angle, 200-300 eV | 6.32119e+16 ± 1.2e+15 1/s | 6.16803e+16 | -2.4e-02 | -1.3 | ok |
| exact polar angle, 300-500 eV | 7.65713e+16 ± 9.9e+14 1/s | 7.74728e+16 | +1.2e-02 | +0.9 | ok |
| exact polar angle, 500-800 eV | 6.08153e+16 ± 1.4e+15 1/s | 6.27454e+16 | +3.2e-02 | +1.4 | ok |
| exact polar angle, 800-1000 eV | 1.95785e+16 ± 6.6e+14 1/s | 1.83876e+16 | -6.1e-02 | -1.8 | ok |
| exact polar angle, 1000-1500 eV | 2.67488e+16 ± 8.3e+14 1/s | 2.56905e+16 | -4.0e-02 | -1.3 | ok |
| exact polar angle, 1500-2000 eV | 1.92116e+16 ± 6.1e+14 1/s | 1.75125e+16 | -8.8e-02 | -2.8 | ok |
| exact polar angle, 2000-3000 eV | 2.29038e+16 ± 7.1e+14 1/s | 2.22473e+16 | -2.9e-02 | -0.9 | ok |
| exact polar angle, 3000-5000 eV | 2.41075e+16 ± 4.5e+14 1/s | 2.29586e+16 | -4.8e-02 | -2.5 | ok |
| exact polar angle, 5000-8000 eV | 1.95932e+16 ± 5.8e+14 1/s | 1.90194e+16 | -2.9e-02 | -1.0 | ok |
| exact polar angle, 8000-13000 eV | 1.57203e+16 ± 4.4e+14 1/s | 1.59383e+16 | +1.4e-02 | +0.5 | ok |
| exact polar angle, 13000-20000 eV | 1.11566e+16 ± 1.9e+14 1/s | 1.12606e+16 | +9.3e-03 | +0.5 | ok |
| exact azimuth, 40-100 eV | 1.24296e+17 ± 9.6e+14 1/s | 9.81289e+16 | -2.1e-01 | -27.2 | known |
| exact azimuth, 100-200 eV | 9.95331e+16 ± 1e+15 1/s | 8.78696e+16 | -1.2e-01 | -11.3 | ok |
| exact azimuth, 200-300 eV | 6.32119e+16 ± 7.9e+14 1/s | 5.95843e+16 | -5.7e-02 | -4.6 | ok |
| exact azimuth, 300-500 eV | 7.65713e+16 ± 1.6e+15 1/s | 8.52373e+16 | +1.1e-01 | +5.4 | ok |
| exact azimuth, 500-800 eV | 6.08153e+16 ± 8.7e+14 1/s | 8.68899e+16 | +4.3e-01 | +30.1 | known |
| exact azimuth, 800-1000 eV | 1.95785e+16 ± 5.7e+14 1/s | 3.1066e+16 | +5.9e-01 | +20.2 | known |
| exact azimuth, 1000-1500 eV | 2.67488e+16 ± 5.1e+14 1/s | 5.4677e+16 | +1.0e+00 | +54.6 | known |
| exact azimuth, 1500-2000 eV | 1.92116e+16 ± 6.1e+14 1/s | 4.39083e+16 | +1.3e+00 | +40.6 | known |
| exact azimuth, 2000-3000 eV | 2.29038e+16 ± 4.3e+14 1/s | 6.12706e+16 | +1.7e+00 | +90.1 | known |
| exact azimuth, 3000-5000 eV | 2.41075e+16 ± 6.6e+14 1/s | 6.89999e+16 | +1.9e+00 | +68.5 | known |
| exact azimuth, 5000-8000 eV | 1.95932e+16 ± 8e+14 1/s | 5.14449e+16 | +1.6e+00 | +40.0 | known |
| exact azimuth, 8000-13000 eV | 1.57203e+16 ± 4e+14 1/s | 3.25902e+16 | +1.1e+00 | +42.3 | known |
| exact azimuth, 13000-20000 eV | 1.11566e+16 ± 1.6e+14 1/s | 1.90653e+16 | +7.1e-01 | +50.3 | known |
| exact, high-energy limit, 40-100 eV | 1.24296e+17 ± 1.3e+15 1/s | 1.1463e+17 | -7.8e-02 | -7.4 | ok |
| exact, high-energy limit, 100-200 eV | 9.95331e+16 ± 1.3e+15 1/s | 9.93608e+16 | -1.7e-03 | -0.1 | ok |
| exact, high-energy limit, 200-300 eV | 6.32119e+16 ± 7.7e+14 1/s | 6.41052e+16 | +1.4e-02 | +1.2 | ok |
| exact, high-energy limit, 300-500 eV | 7.65713e+16 ± 1.3e+15 1/s | 7.78688e+16 | +1.7e-02 | +1.0 | ok |
| exact, high-energy limit, 500-800 eV | 6.08153e+16 ± 1.1e+15 1/s | 6.28978e+16 | +3.4e-02 | +1.9 | ok |
| exact, high-energy limit, 800-1000 eV | 1.95785e+16 ± 6.7e+14 1/s | 1.92747e+16 | -1.6e-02 | -0.5 | ok |
| exact, high-energy limit, 1000-1500 eV | 2.67488e+16 ± 6.1e+14 1/s | 2.66156e+16 | -5.0e-03 | -0.2 | ok |
| exact, high-energy limit, 1500-2000 eV | 1.92116e+16 ± 5.6e+14 1/s | 1.88959e+16 | -1.6e-02 | -0.6 | ok |
| exact, high-energy limit, 2000-3000 eV | 2.29038e+16 ± 7e+14 1/s | 2.31805e+16 | +1.2e-02 | +0.4 | ok |
| exact, high-energy limit, 3000-5000 eV | 2.41075e+16 ± 3.1e+14 1/s | 2.34142e+16 | -2.9e-02 | -2.3 | ok |
| exact, high-energy limit, 5000-8000 eV | 1.95932e+16 ± 4.9e+14 1/s | 1.93754e+16 | -1.1e-02 | -0.4 | ok |
| exact, high-energy limit, 8000-13000 eV | 1.57203e+16 ± 4.5e+14 1/s | 1.58779e+16 | +1.0e-02 | +0.4 | ok |
| exact, high-energy limit, 13000-20000 eV | 1.11566e+16 ± 3.2e+14 1/s | 1.10496e+16 | -9.6e-03 | -0.3 | ok |

### Published pipe, round section, photons

| Quantity | figure | Kosen | difference | sigma | |
|---|---|---|---|---|---|
| mirror, synrad3d, 40-100 eV | 1.218e+17 ± 4.1e+14 1/s | 1.19407e+17 | -2.0e-02 | -5.8 | ok |
| mirror, synrad3d, 100-200 eV | 1.216e+17 ± 3.6e+14 1/s | 1.21854e+17 | +2.1e-03 | +0.7 | ok |
| mirror, synrad3d, 200-300 eV | 8.327e+16 ± 8.3e+14 1/s | 8.46408e+16 | +1.6e-02 | +1.6 | ok |
| mirror, synrad3d, 300-500 eV | 1.2e+17 ± 9.7e+14 1/s | 1.20466e+17 | +3.9e-03 | +0.5 | ok |
| mirror, synrad3d, 500-800 eV | 1.28e+17 ± 7.2e+14 1/s | 1.28211e+17 | +1.7e-03 | +0.3 | ok |
| mirror, synrad3d, 800-1000 eV | 5.45e+16 ± 1.8e+14 1/s | 5.37183e+16 | -1.4e-02 | -4.2 | ok |
| mirror, synrad3d, 1000-1500 eV | 9.467e+16 ± 4.3e+14 1/s | 9.52721e+16 | +6.4e-03 | +1.4 | ok |
| mirror, synrad3d, 1500-2000 eV | 7.987e+16 ± 7.8e+14 1/s | 7.90633e+16 | -1.0e-02 | -1.0 | ok |
| mirror, synrad3d, 2000-3000 eV | 1.163e+17 ± 3.7e+14 1/s | 1.18426e+17 | +1.8e-02 | +5.8 | ok |
| mirror, synrad3d, 3000-5000 eV | 1.091e+17 ± 5.7e+14 1/s | 1.1335e+17 | +3.9e-02 | +7.5 | ok |
| mirror, synrad3d, 5000-8000 eV | 5.854e+16 ± 2e+14 1/s | 5.6228e+16 | -3.9e-02 | -11.5 | ok |
| mirror, synrad3d, 8000-13000 eV | 4.263e+16 ± 1e+14 1/s | 3.90693e+16 | -8.4e-02 | -35.8 | ok |
| mirror, synrad3d, 13000-20000 eV | 2.556e+16 ± 1.4e+14 1/s | 1.43772e+16 | -4.4e-01 | -78.9 | known |
| mirror, Synrad+, 40-100 eV | 1.178e+17 ± 4.1e+14 1/s | 1.19407e+17 | +1.4e-02 | +3.9 | ok |
| mirror, Synrad+, 100-200 eV | 1.209e+17 ± 3.6e+14 1/s | 1.21854e+17 | +7.9e-03 | +2.7 | ok |
| mirror, Synrad+, 200-300 eV | 8.373e+16 ± 8.3e+14 1/s | 8.46408e+16 | +1.1e-02 | +1.1 | ok |
| mirror, Synrad+, 300-500 eV | 1.21e+17 ± 9.7e+14 1/s | 1.20466e+17 | -4.4e-03 | -0.6 | ok |
| mirror, Synrad+, 500-800 eV | 1.286e+17 ± 7.2e+14 1/s | 1.28211e+17 | -3.0e-03 | -0.5 | ok |
| mirror, Synrad+, 800-1000 eV | 4.439e+16 ± 1.8e+14 1/s | 5.37183e+16 | +2.1e-01 | +50.5 | known |
| mirror, Synrad+, 1000-1500 eV | 9.412e+16 ± 4.3e+14 1/s | 9.52721e+16 | +1.2e-02 | +2.7 | ok |
| mirror, Synrad+, 1500-2000 eV | 7.917e+16 ± 7.8e+14 1/s | 7.90633e+16 | -1.3e-03 | -0.1 | ok |
| mirror, Synrad+, 2000-3000 eV | 1.154e+17 ± 3.7e+14 1/s | 1.18426e+17 | +2.6e-02 | +8.2 | ok |
| mirror, Synrad+, 3000-5000 eV | 1.127e+17 ± 5.7e+14 1/s | 1.1335e+17 | +5.8e-03 | +1.1 | ok |
| mirror, Synrad+, 5000-8000 eV | 7.537e+16 ± 2e+14 1/s | 5.6228e+16 | -2.5e-01 | -95.3 | known |
| mirror, Synrad+, 8000-13000 eV | 5.723e+16 ± 1e+14 1/s | 3.90693e+16 | -3.2e-01 | -182.5 | known |
| mirror, Synrad+, 13000-20000 eV | 2.23e+16 ± 1.4e+14 1/s | 1.43772e+16 | -3.6e-01 | -55.9 | known |
| rough, synrad3d, 40-100 eV | 1.208e+17 ± 6.8e+14 1/s | 1.22975e+17 | +1.8e-02 | +3.2 | ok |
| rough, synrad3d, 100-200 eV | 9.928e+16 ± 1.7e+15 1/s | 1.00296e+17 | +1.0e-02 | +0.6 | ok |
| rough, synrad3d, 200-300 eV | 6.279e+16 ± 7.7e+14 1/s | 6.35288e+16 | +1.2e-02 | +1.0 | ok |
| rough, synrad3d, 300-500 eV | 7.634e+16 ± 6.9e+14 1/s | 7.7219e+16 | +1.2e-02 | +1.3 | ok |
| rough, synrad3d, 500-800 eV | 6.165e+16 ± 2.3e+14 1/s | 6.17661e+16 | +1.9e-03 | +0.5 | ok |
| rough, synrad3d, 800-1000 eV | 1.907e+16 ± 4.6e+14 1/s | 1.87364e+16 | -1.7e-02 | -0.7 | ok |
| rough, synrad3d, 1000-1500 eV | 2.673e+16 ± 2.3e+14 1/s | 2.65564e+16 | -6.5e-03 | -0.8 | ok |
| rough, synrad3d, 1500-2000 eV | 1.889e+16 ± 2.6e+14 1/s | 1.97416e+16 | +4.5e-02 | +3.3 | ok |
| rough, synrad3d, 2000-3000 eV | 2.356e+16 ± 5.5e+14 1/s | 2.36918e+16 | +5.6e-03 | +0.2 | ok |
| rough, synrad3d, 3000-5000 eV | 2.41e+16 ± 2.3e+14 1/s | 2.46559e+16 | +2.3e-02 | +2.4 | ok |
| rough, synrad3d, 5000-8000 eV | 1.944e+16 ± 4.1e+14 1/s | 1.91619e+16 | -1.4e-02 | -0.7 | ok |
| rough, synrad3d, 8000-13000 eV | 1.525e+16 ± 1.5e+14 1/s | 1.60165e+16 | +5.0e-02 | +5.0 | ok |
| rough, synrad3d, 13000-20000 eV | 1.075e+16 ± 2.2e+14 1/s | 1.14415e+16 | +6.4e-02 | +3.2 | ok |
| rough, Synrad+, 40-100 eV | 9.804e+16 ± 1.1e+15 1/s | 9.90049e+16 | +9.8e-03 | +0.9 | ok |
| rough, Synrad+, 100-200 eV | 8.784e+16 ± 7e+14 1/s | 8.79257e+16 | +9.8e-04 | +0.1 | ok |
| rough, Synrad+, 200-300 eV | 6.128e+16 ± 9.3e+14 1/s | 6.1213e+16 | -1.1e-03 | -0.1 | ok |
| rough, Synrad+, 300-500 eV | 8.871e+16 ± 8.9e+14 1/s | 8.52169e+16 | -3.9e-02 | -3.9 | ok |
| rough, Synrad+, 500-800 eV | 8.813e+16 ± 7.3e+14 1/s | 8.89916e+16 | +9.8e-03 | +1.2 | ok |
| rough, Synrad+, 800-1000 eV | 2.687e+16 ± 5.9e+14 1/s | 3.3224e+16 | +2.4e-01 | +10.8 | known |
| rough, Synrad+, 1000-1500 eV | 5.325e+16 ± 7.2e+14 1/s | 5.54138e+16 | +4.1e-02 | +3.0 | ok |
| rough, Synrad+, 1500-2000 eV | 4.232e+16 ± 6.9e+14 1/s | 4.50394e+16 | +6.4e-02 | +4.0 | ok |
| rough, Synrad+, 2000-3000 eV | 6.004e+16 ± 1.1e+15 1/s | 6.34652e+16 | +5.7e-02 | +3.2 | ok |
| rough, Synrad+, 3000-5000 eV | 6.781e+16 ± 4.6e+14 1/s | 7.04571e+16 | +3.9e-02 | +5.8 | ok |
| rough, Synrad+, 5000-8000 eV | 4.733e+16 ± 2.5e+14 1/s | 5.23316e+16 | +1.1e-01 | +19.8 | ok |
| rough, Synrad+, 8000-13000 eV | 3.442e+16 ± 1.3e+14 1/s | 3.30232e+16 | -4.1e-02 | -11.1 | ok |
| rough, Synrad+, 13000-20000 eV | 1.988e+16 ± 3.5e+14 1/s | 1.95625e+16 | -1.6e-02 | -0.9 | ok |
