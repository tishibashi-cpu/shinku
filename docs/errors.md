# Magnet errors for a lattice

`shinku-errors` writes files of SAD commands with random magnet errors that give a ring the beta beat
and the vertical emittance you ask for, with the tunes set back. Use them wherever Shinku takes a
`setup` ([kagero.md](kagero.md)), or in SAD itself.

```bash
cd examples/lifetime
python make_wall.py
shinku-errors error_sets.toml                   # needs SAD: export SHINKU_SAD=/path/to/SAD/bin/gs
shinku-kagero touschek.toml --setup error_sets_out/errors_*.sad
```

The folder holds `errors_<seed>.sad` and `errors.csv`: beta beat, emittances, tunes, vertical
dispersion, closed orbit, the factors on the errors and the changes of the tune quadrupoles.

## Input

| Table | Entries | Default | |
|---|---|---|---|
| | `seeds` | [1] | one file for each |
| `[lattice]` | `file`, `line` | needed | SAD lattice and the name of its line |
| | `setup` | | FFS commands that come first; they go into the written files too |
| `[[error]]` | `elements` | needed | names with `*`; a later table takes over the magnets it names |
| | `dx`, `dy` | 0 | rms displacement [m] |
| | `roll` | 0 | rms rotation [rad] |
| | `k1` | 0 | rms relative error of K1 (`QUAD`, `MULT`) |
| | `without` | | places without errors, `[from, to]` in s [m] or a list of them |
| `[target]` | `beat` | | rms of the beta beat over the ring, both planes together |
| | `emittance_y` | | emittance of mode 2 [m], all of it |
| | `tolerance` | 0.05 | relative, on the beat and on the square root of the emittance |
| `[trim]` | `elements` | | quadrupoles that set the tunes back: all focusing ones by one factor, all defocusing ones by another |
| | `tolerance` | 2e-4 | on the tunes |
| `[output]` | `folder`, `workers` | , 2 | runs of SAD at the same time |

The errors are normal, cut at 3 rms, and independent from magnet to magnet; the pieces of a split
magnet move together. `dx` and `k1` are scaled by one factor to reach the beat, `dy` and `roll` by
another to reach the emittance. Without a target the errors keep the size given. When a target is
not reached after 20 runs, the closest is written, `errors.csv` says so and the command returns 1.

A real ring has larger errors and corrections against them. What is made here is the ring *after* the
corrections: small errors that leave the measured beat and emittance. The orbit, dispersion and
coupling left over have another pattern than those of a corrected ring, so use several seeds, and
take the spread as an estimate. The closed orbit is not corrected: look at its rms in `errors.csv`, and at
collimators that end up close to it (in a real ring they follow the orbit). For a ring with interaction regions, leave out the last magnets
with `without` if their errors alone reach the targets.

## Writing the commands yourself

```
DELX RANDOM 20e-6 Q*;                   ! every magnet of its own, rms 20 um
DTHETA ADD UNIFORM 1e-4 QF.3;           ! the third QF only
DK ADD UNIFORM 1e-3 QF.3;               ! K1 of the third QF, relative
```

`LINE["DX","QF.3"]=...` looks right, and `LINE` returns the new value, but **it does not last when the
lattice uses the element `QF` more than once**: at the next `CELL` or `CALC`, SAD gives all of them
the value of the first. The commands `DELX`, `DELY`, `DTHETA` and `DK` keep an error for each
magnet. With `RANDOM`, magnets that touch each other get the displacement of the first one.

To repeat a calculation for many sets of errors and see how often a limit is passed: `ensemble`, see
[Studies](research.md#spread-over-magnet-errors).

## From Python

```python
from shinku.sad.errors import Ring

ring = Ring(text, "RING", trim=["QF", "QD"])
group = dict(elements=["Q*"], dx=5e-5, dy=5e-5, roll=1e-3, k1=1e-3)
e = ring.errors([group], seed=1, beat=0.03, emittance_y=1.5e-9)
e.setup, e.beat, e.optics.emittance, e.good
```

The roll of a `BEND` or `MULT` goes to `DROTATE`. The optics and the tracking of SAD, and so Kagero,
include it; the light sources of Kosen read `ROTATE` only.

`tests/test_errors.py` compares the parameters that SAD holds after `CALC` with the drawn errors,
magnet by magnet, and calculates the written files again.

## Setting the tunes

```python
from shinku.sad.tunes import match_tunes

m = match_tunes(text, "RING", ["QF", "QD"], 4.21, 3.17)          # integer part included
m = match_tunes(text, "RING", names, 4.21, 3.17, keep="MEND")    # 6 quadrupoles or more
m.setup, m.change, m.tunes
```

This changes the named quadrupoles as little as possible. With `keep`, beta and alpha at that
element stay as they were: if all the quadrupoles lie in one section in front of it, the optics of
the rest of the ring does not change. `m.setup` is the text for `setup` of `[lattice]` in the other
tools. All magnets of one name change together.
