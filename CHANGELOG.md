# Changelog

Versions follow [semantic versioning](https://semver.org). Before 1.0, interfaces may change with the
second number.

## 0.1.2 (not released yet)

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
