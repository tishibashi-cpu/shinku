# From the gauges to the beam

A gauge of a ring sits at a port, often beside a pump. It reads less than the pressure on the beam, and
in units of nitrogen. `shinku-kiryu factor` calculates by what the mean of all gauges must be
multiplied, and how well this factor is known.

```bash
shinku-kiryu factor examples/gauges/factor.toml -o out
```

There are three factors, for three questions:

| Factor | Mean of the gauges times this is |
|---|---|
| reading | the pressure on the beam as the same gauges would read it there (N2 equivalent) |
| total | the true total pressure on the beam |
| scattering | the pressure of N2 that scatters the beam as much: each gas counts with the sum of Z² of its atoms |

For the beam-gas lifetime the third one is right. It is the smallest, since H2 hardly scatters the beam.

`report.txt` gives the factors for the values of the input file, the median and the 95 % range of the
variants, what each unknown does alone, and the factors for parts of the line (`[[section]]`). `orbit.csv`
holds the pressure of each gas along the beam, `gauges.csv` the calculated readings, `variants.csv` every
variant, `factor.png` a figure. `shinku-kagero` reads the first two directly (`file` and `gauges`
together, see [kagero.md](kagero.md)), and the report prints the `range` to go with them.

## Model

One dimension (`shinku.kiryu.line`): a closed ring, or a line with closed ends, with the conductance of
the pipe, pumps at places or along it, and gas from the walls.

* **Gas.** It follows the light: $n\, (n / \bar n)^{-\alpha}$ per metre, with the photons $n$ per metre from Kosen and their mean $\bar n$. $\alpha$ is the slope
  of the yield against dose, the same for all gases here; places with
  more light are cleaner. Where hardly any light falls, `floor` keeps a small part of the mean.
* **Level.** It is free, and drops out of the factors. Absolute yields are not needed.
* **Mixture.** The partial pressures found with a residual gas analyser fix how much there is of
  each gas. State the gauges near it (`gauges`, default all) and whether they hold at the gauge or on the
  beam; "unknown" takes the case in between and draws one of the two for each variant.
* **Port.** A pump of speed S behind a port of conductance C pumps the beam pipe with C S / (C + S), and a
  gauge beside it sees C / (C + S) of the pressure there. `shinku.kiryu.port` and `shinku.kiryu.conductance`
  calculate C for a real port. The weaker the pump, the closer the gauge comes to the beam: the speed
  of ion pumps at low pressure is mostly the largest unknown.

With `[measured]` the calculated pressure is also brought to each measured gauge, as in
`shinku-kagero`. This second set of factors belongs to the mean of the gauges that were compared.
It takes real differences between sections into account.

Not included: gas that does not come from the light (heating, leaks), different alpha for different gases,
gauges off by a factor of their own.

## Input

Lengths in m, speeds in m³/s, pressures in Pa. Files are taken from the folder of the input file. A
table with one number in place of `{ H2 = ..., CO = ... }` is that of N2 and follows the speed of the
molecules. `vary = [low, high]` is a factor on the value, drawn evenly in the logarithm.

| Table | Entry | Default | |
|---|---|---|---|
| `[line]` | `length`, `ring` | needed, true | |
| | `cell` | 0.1 | |
| | `leave_out` | | `[from, to]` or a list: parts, with their gauges, that are not in the means |
| `[light]` | `file`, `column` | `photons_absorbed_per_s_m` | table with `s_m`; `light/along_s.csv` of `shinku run` fits |
| | `floor` | 0.02 | least light, as a part of the mean |
| `[[duct]]` | `s` | everywhere | later entries take the place of earlier ones |
| | `diameter`, `ellipse`, `racetrack`, `rectangle` | | `[width, height]` over all |
| | `conductance` or `file` | | conductance times length for N2 [m⁴/s]; file with `s_m`, `conductance_m4_per_s` |
| `[yield]` | `alpha` | 0.7 | `vary` is the range of alpha itself |
| `[mixture]` | `gases` | needed | partial pressures relative to each other |
| | `gauges`, `where` | all, "gauge" | where they were found: "gauge", "beam" or "unknown" |
| | `vary` | | `{ CO = [0.6, 1.7] }` |
| `[[pump]]` | `name`, `speed` | needed | speed at the pump; with `range` per metre |
| | `s`, `range` or `file` | needed | places; `[from, to]` or a list; table with `s_m` or `from_m`, `to_m`, and `factor` |
| | `port` | | conductance from the beam to the pump |
| | `vary`, `vary_port` | | |
| `[gauges]` | `file` | needed | table with `gauge` and `s_m`; a column `pump` names the pump beside each gauge |
| | `pump` | | the pump beside every gauge; without one the gauge sees the pressure of the pipe |
| | `sensitivity`, `vary` | as `gauge_factors` of `shinku run` | relative to N2 |
| `[measured]` | `file`, `column` | `p_Pa` | measured readings, by the name of the gauge |
| | `lowest`, `smooth` | 0, 0 | as in `[[pressure]]` of `shinku-kagero` |
| | `current`, `columns`, `period`, ... | | take the readings from a table logged against time, see [gauges.md](gauges.md) |
| `[[section]]` | `name`, `s` | | factors for parts of the line |
| `[output]` | `folder`, `samples`, `seed`, `figures` | 300 variants | |

## Using the factor

Use it on the mean of the same gauges, all of them clear of their lower limit: `shinku-kiryu gauges
--limit` finds those that are not. A mean that holds gauges stuck at the limit has no factor. Take the
pressure without beam off first, as the model has only what the beam makes.

`tests/test_factor.py`: a pressure that is the same everywhere against the formula, light in peaks against
the line solved by hand, measured readings that are a multiple of the calculated ones, pumps
through s = 0. For a real ring the command gives the same factors as an independent script with tabulated
ports, within a tenth.
