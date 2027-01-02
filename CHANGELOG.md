# Changelog

Versions follow [semantic versioning](https://semver.org). Before 1.0, interfaces may change with the
second number.

## 0.3.2 (not released yet)

- New part `shinku.hamon`, for the impedance of the chamber: `impedance`, the longitudinal impedance of a round resistive wall (`wall_impedance`,
  `surface_impedance`, `skin_depth`) and the frequencies for which it holds (`frequency_range`), and `loss` with `wall_loss_factor` and `bunch_heating`, which can still be
  imported from `shinku.kiryu.thermal`.
- Hamon: `sections`, the impedance of a ring made of sections with different radii and materials (`Ring`, `read_sections`): the share of
  each section and device, and what is not evaluated.
- Hamon: `heating.wall_heating`, the power that the bunches lose to the walls by section [W, W/m], for a fill and a shape of the bunch;
  `loss_factor` for any smooth impedance, `GaussianBunch`, `ProfileBunch`, and `line_power` with the fields of the other bunches.
- Hamon: `shape.wall_current`, the current and the heat in the wall of a pipe of any cross section and the radius of the round pipe that takes the same
  power; `walls.wall_sections`, the sections of a ring from a file of walls and a table of materials; `Heating.groups`.
- Example `examples/superkekb/impedance.py`: the power that the bunches lose to the resistance of the walls of both rings.

## 0.3.1 (2027-01-02)

- Documentation: corrected the DOI of chapter G1 of the VDI Heat Atlas (heat transfer to the cooling water).
- Kosen: faster rays in many small batches and faster tables of the reflectivity; the table of a `Reflectivity` is kept for
  the next run. Results do not change.
- Kiryu: `Line.solve_many` solves for many gas loads at once; `workers` in `patches.exchange` and `factor.run` shares the
  work among threads, with the same results. The distances in `conductance.duct` are computed in C++.
- Kagero: `touschek.loss_rate_scan`, loss rates for many acceptances and bunch charges.
- Experimental, off unless asked for: rays in 3D on a GPU (`shinku.kosen.gpu`, Metal on Apple Silicon, CUDA through
  CuPy). The GPU proposes the triangle, the CPU computes the hit in double precision, and each hit is compared with the
  CPU by default. In the tests so far it is not faster for a whole ring. The tests of Metal pass on a MacBook Air (Apple
  Silicon), where it was about as fast as the CPU or slower. CUDA has not run on an NVIDIA GPU yet. Wheels do not contain
  the Metal part, which is built with `SHINKU_BUILD_METAL=1`. See `benchmarks/gpu15.md`, `device22.md` and `device27.md`.

## 0.3.0 (2026-12-31)

- `shinku-sadcheck`: `tbende_exit_ramp` is reported as `BUG` and its patch is applied by `--fix` alone; the maintainer of
  SAD has confirmed the bug. SAD builds are checked once more after the update.
- Documentation: the comparison with the published curves of synrad3d and Synrad+ names the source of the dimensions of
  the pipe and the reason for the differences at the L edge of copper and above 5 keV.
- `shinku.kiryu.line.Line` has `outgassing`, the thermal outgassing of the wall per area, and `side`, a closed space
  beside the line behind a conductance, with its own gas and pump (`side_pressures`).
- Kiryu: walls at different temperatures for chambers (`Model.wall_temperature`, `[wall_temperature]` in the input file), with
  `density_at` and `gauge_pressure`. Results with one temperature do not change.
- Kiryu: directions of the molecules that leave a tube or any chamber (`conductance.beam`), and Clausing's formula for round
  tubes (`tube_intensity`).
- Kiryu: pressure against time in chambers (`pumpdown.pump_down`, `[pump_down]` in the input file): the gas of the volume, gas
  loads that fall (`PowerLaw`, `Diffusion`, or any function, given as `law`), the rise with closed pumps, also going on from an earlier result.
- Kiryu: water that sticks to the wall and is freed again (`Model.adsorption`, `gas.Adsorption`) and bakeouts (`gas.bake`, `temperature` of
  `pump_down`; `[[adsorption]]` and `bake` in the input file). `Diffusion` follows the temperature of the wall.
- Kiryu, chambers of several parts (`Chamber`): walls of two parts that lie on each other in the same plane count once.
  Before, both counted, so that gas loads and pumps there came out too large. Neither does an obstacle that stands on a wall
  meet gas from below any more. Chambers without such walls give the same results as before.
- `conductance`, `speed_at` and `beam`: a part of an opening or a pump that is hidden by another part no longer counts.
- `reflect_light` has an energy limit, `e_min`: reflected photons below it are not followed (`[light] reflect_above` in the
  input file of `shinku run`). Without it, results do not change.
- Eight textbook examples in `examples/chamber/` (docs/textbook.md): `orifice.py`, why the plate is thin around the hole;
  `series.py`, conductances in series and a bend; `test_dome.py`, where to put the gauge when a pumping speed is measured;
  `cavity.py`, how holes raise the pumping of a surface; `beaming.py`, the beam from a tube; `transpiration.py`, vessels at
  different temperatures; `pump_down.py`, what limits the pressure when;
  `bakeout.py`, what heating does to water and hydrogen.

## 0.2.2 (2026-12-31)

- SuperKEKB example `conditioning.py`: also a gauge next to a bellows replaced in the winter stop,
  with the days on which getters were activated.
- `shinku.research.dynamics.forecast` can have getters that fill with gas and are activated again (`getter`, `capacity`, `taken`,
  `activated`); the bellows of the SuperKEKB example shows it.
- Documentation: the comparison of temperatures at the HER masks with the light of the present version (calculated / measured
  1.33 instead of 1.32), and the dates on which the getters were activated in the winter stop.
- Documentation: the gain by importance sampling, measured with 64 runs, is a factor of 2.7 in macro-photons, not 4.
- Lifetime (`shinku-kagero`) and `shinku-kiryu factor`: gauges at the same place of the ring, also at 0 and at the
  circumference, count as one with the mean of their factors. Before, the order of the lines in the table decided. A
  pressure file with different values at 0 and at the circumference is no longer read with these two exchanged.
- Infinite gauge readings are refused, with the file and the line.
- `reconstruct`: errors and covariance come from one singular value decomposition. Before, the covariance was inexact, or
  the calculation stopped, when two readings were nearly proportional. New: `rank` and `data_condition`.
- `run_sad` with `SHINKU_SAD_SAVED`: a saved answer without one of the files asked for is not used; SAD runs again.
- `shinku run`: light kept from an earlier run is traced again when SAD gives another orbit or beam size, as another build
  may. `report.txt` names the versions of Shinku and SAD and the seed.
- `shinku-sadcheck`: an incomplete memory of results is ignored, another build is seen with several architectures too, and
  `--json` also answers when SAD cannot be started.
- `shinku.kiryu.line.Line` refuses negative or non-finite gas, speeds and ducts.
- The tests that need SAD run every week on GitHub with the recommended version of SAD.

## 0.2.1 (2026-12-31)

- SuperKEKB examples with measurements: gauges next to replaced chambers against `forecast`
  (`conditioning.py`), and partial pressures with `reconstruct` (`rga.py`).
- `reconstruct` returns the `covariance` of the parameters, for the error of a ratio, and accepts a gas
  for which every pumping speed is unknown.
- More [studies](https://tishibashi-cpu.github.io/shinku/research.html) in `shinku.research`, with the examples
  `bunch.py`, `losses.py` and `derivatives.py`:
  - emittances, bunch length and energy spread with intrabeam scattering (`ibs_growth`, `equilibrium_beam`,
    `damping_times`), and the shape of the bunch with a wake (`bunch_shape`), for Touschek lifetimes at high current;
  - where Touschek particles are lost (`loss_map`), what the lifetime depends on (`lifetime_elasticity`), and whether
    places and turns are enough (`converge`);
  - `with_tracked_acceptance`: the tracked momentum acceptance for bremsstrahlung on the gas too;
  - how a temperature depends on the heat in every cell and on the water (`temperature_sensitivity`), and a pressure in
    three dimensions on every patch and pump (`chamber_sensitivity`), from one more solution.
- `Tracking.first_loss`: the element and the turn in which SAD loses a particle.

## 0.2.0 (2026-12-31)

- New module `shinku.research` for studies around a calculation, with a
  [page](https://tishibashi-cpu.github.io/shinku/research.html) and examples
  (`examples/research`). Its functions are new and may still change:
  - gas loads and pumping speeds from gauges, partial pressures and beam loss, with what the readings do *not*
    determine (`reconstruct`), and where more gauges tell most (`select_gauges`);
  - how the beam loss depends on every pump (`sensitivity`) and the best distribution of more speed (`allocate`);
  - pressure over a history with a dose for every place, replaced chambers and stops (`forecast`);
  - the critical current of the pressure instability from ions, and the steady state with a warm wall
    (`critical_current`, `equilibrium`);
  - the spread of any result over random magnet errors (`ensemble`, `risk`);
  - patterns of known causes in measured minus calculated temperatures (`diagnose`).
- Reflected light: `importance` in `reflect_light` and `importance_from` lower the noise on a part of the wall that
  few photons reach. Without them the results are the same as before.
- `Line.matrix()`: the balance of the cells of a one-dimensional line.
- Documentation: building SAD on macOS and Linux.

## 0.1.5 (2026-12-30)

- Reflectivity without a download: the scattering factors come from the package `periodictable`, now installed with Shinku.
  Before, the first calculation with a material needed the web site of CXRO, and stopped when the site did not answer.
  Files that were downloaded before are used first. Results change only for silicon and magnesium, and negligibly:
  a few rows of the tables that are out of order or double (Si at 1839 eV) are now sorted.

## 0.1.4 (2026-12-30)

- `direct_light_in_parts` (`shinku.kosen.parts`) and `Light.in_parts`: direct light with more rays than fit into the memory.
  The rays are traced part by part, and only sums are kept; with a folder, an interrupted calculation goes on where it stopped.
- `SHINKU_SAD_SAVED` = a folder: the answers of SAD are kept there, and the same calculation later runs without SAD.
- Temperatures with `pyamg`: about 1 in 100 calculations stopped with "the linear equations did not converge", depending on
  random numbers. Shinku now goes on from there with a new start. Results that were given are not affected.
- Documentation: pressure around the interaction point of SuperKEKB,
  and where scattering on the gas costs beam in both rings; formulas as mathematics.

## 0.1.3 (2026-12-30)

Corrections that change results:

- Kagero: `scan` of a pressure given with `current` and `base`. The values are pressures at the operating current; before,
  the base pressure was scaled with the current too and the lifetimes of the scan did not match the lifetime of the report.
- `cooling.pressure_drop` and `split_flow`: between Re = 2300 and 4000 the friction factor goes in a straight line from
  laminar to turbulent. Before, it jumped at 2300, and parallel branches near it could get flows with different pressure drops.
- `shinku-kiryu scrubbing`: a stop is as long as the samples without beam. Before, one sample too many was
  counted, and with a limit of one sample every point was a restart.
- Kiryu: a pump or source at the end of a ring is at its start.

Input that gave wrong numbers or an unclear error:

- Kagero refuses pressures that are negative, not finite or zero everywhere, with the file and line.
- `fit_gauges` with `smooth` works without a circumference; gauge readings that fall into one time step are refused.
- A damaged `light.npz` is calculated again, and an interrupted run no longer leaves half of one.
- `shinku-sadcheck` ends with 2 if a check gave no answer (before: 0), and `--json` is valid JSON then.
- `match_tunes` stops if SAD finds no closed orbit or unstable optics, and calculates the tunes it reached once more.
- Emittances of a flat ring that SAD gives as zero with a rounding error below it are taken as zero.
- Areas of the wall in `cell_areas` where a ray meets no wall, and round holes at angles given as integers.

## 0.1.2 (2026-12-28)

- Several threads without OpenMP. The wheels for macOS brought an OpenMP library of their own, and with
  Anaconda's Python the program could stop ("OMP: Error #15") or hang. `OMP_NUM_THREADS` still sets the number of threads.
- Ready-built for macOS 11 or later (before: 15). Building from source needs no OpenMP on any system.
- Asks for scipy 1.12 or later, without which temperatures and pressures stopped with an error, and numpy 1.24 or
  later; the tests also run with these oldest versions.
- Cut and interpolated cross sections become the same polygon with every version of numpy; before, rounding
  could move them by about 0.02 mm.

## 0.1.1 (2026-12-28)

- On PyPI as `shinku-sim`, ready-built for Linux and for macOS with Apple silicon.
- Builds on macOS with Apple's clang and Homebrew's OpenMP library.

## 0.1.0 (2026-12-28)

First public version.

- Kosen: synchrotron radiation from SAD's closed orbit, direct and reflected light in 3D, photon
  flux, heat load and temperature, scan of flange joints.
- Kiryu: desorption and pressure in molecular flow, chambers of any kind, gauge readings.
- Kagero: beam lifetime from the residual gas and the Touschek effect.
- `shinku run`: from the lattice to the pressure with one input file.
- `import shinku`: load, change, run and plot any input file; optics of a ring, and its light on a
  piece of wall (`Lattice.light`).
- Reference of the Python modules, with a description of every public function and class.
- A tutorial from a small ring in SAD to its beam lifetime, and pages on the physics and methods.
- SuperKEKB as an example at full size: lattices and walls of both rings.
- Lattice files with commands after the rings: a named line leaves them out.
- Statistical errors as bands in the figures of light, also across the beam and for spectra of reflected
  light; bars in the figures of gauges.
- Figures: the inside of the chamber from above (`plot_outline`), bends shaded in any figure along s
  (`mark_bends`), and the cross sections of the wall file in `plot_3d`; `light.plot("chamber")`, `light.plot("3d")`.
- The light of a whole ring is compared with the energy loss of the beam in the report. A calculation that would need
  more than 8 GB of memory says so before it starts.
- Light saved by an earlier run is used again only for the same triangles of the wall. Before, a folder kept
  from an older version could give a wrong pressure.
- `shinku-errors`, `shinku-sadcheck`, `shinku-wallview`.
