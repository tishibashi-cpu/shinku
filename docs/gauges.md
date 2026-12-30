# Gauges against current and time

`shinku.kiryu.gauges` turns the logged readings of the vacuum gauges of a ring into what a
calculation can be compared with.

```bash
shinku-kiryu gauges table.csv --limit 1e-8 --bunches 1200 -o out
shinku-kiryu gauges table.parquet --current-unit mA --columns "VAC:(\w+):PRES" \
    --compare ring/pressure/gauges.csv
```

The table has a column `time`, one of the beam current and one for each gauge in Pa. The command
writes `report.txt`, `gauges.csv` (one row for each gauge) and figures.

| Function | What it gives |
|---|---|
| `read_readings`, `readings` | the table on equal time steps |
| `Readings.at_limit`, `clear_of_limit` | gauges that show their lower limit |
| `beam_losses` | fall of the pressure when the beam is lost, per ampere |
| `split_current` | base, part in proportion to the current, part from heating |
| `unusual` | gauges that rose against the others for some days |
| `fit_scrubbing` | rise $\propto \mathrm{dose}^{-\alpha}$, and how far an opening set the wall back |
| `scrubbing` | dP/dI over several periods, and what keeps it from falling (below) |
| `compare` | measured against calculated, one common factor, by section |
| `beam_factor` | mean on the beam / mean of the gauges, from a calculation |
| `vary` | ranges of a result from ranges of what is not known |

## From a logged table to one reading for each gauge

`shinku-kagero` and `shinku-kiryu factor` need one reading for each gauge, at one beam current. Both take
it from the same logged tables (CSV or Parquet, `pip install "shinku-sim[parquet]"`): the median of each
gauge over all times with the wanted current. In the input file of `shinku-kagero`:

```toml
[[pressure]]
name = "ring"
file = "orbit.csv"                      # calculated pressure of each gas along the beam
readings = "gauges.csv"                 # calculated readings, with the places of the gauges
lowest = 1.2e-8                         # leave out gauges at their lower limit [Pa]
gauges = { file = "log.parquet", columns = 'VAC:(\w+):PRES', current_unit = "mA", current = [1.19, 1.21], period = ["2030-03-01", "2030-03-31"] }
```

and in that of `shinku-kiryu factor` the same entries stand in `[measured]`:

```toml
[measured]
file = "log.parquet"
columns = 'VAC:(\w+):PRES'
current_unit = "mA"
current = [1.19, 1.21]
period = ["2030-03-01", "2030-03-31"]
lowest = 1.2e-8
```

| Entry | Default | |
|---|---|---|
| `file` | needed | the table |
| `current` | needed | `[from, to]` in A, whatever the unit in the table |
| `columns` | all | regular expression for the columns of the gauges; its first group is the name. In single quotes `\w` needs no second backslash |
| `period` | the whole table | first and last day (the last one counts to its end), or times such as `"2030-03-01 08:30"` |
| `current_unit`, `current_column`, `time_column` | "A", "current", "time" | |
| `steady` | false | only times with a current that changed by less than 2 % in the ten minutes before |
| `leave_out` | | names of gauges not to be used, such as broken ones |
| `other` | | current of the other beam, below |
| `places` | | only for `gauges` without `file` in `shinku-kagero`: a table with `gauge` and `s_m` |

The report says how long the current was in the range, on how many days, how steady it was, and which gauges
varied most in that time. Look at this first: the table does not know of injection
or of a pump that is being activated. `measured.csv` in the results holds the values used;
it can stand in place of the logged table later. In Python: `read_series`, `at_current`.

**Two rings.** The gauges near the interaction point also see the gas that the other beam makes. `other`
picks the times by its current, from the table of the other ring:

```toml
gauges = { file = "a.parquet", columns = 'VAC:(\w+):PRES', current = [1.39, 1.41], other = { file = "b.parquet", current = [0, 0.01], wait = 30 } }
```

or, in `[measured]`, `other = { ... }` as a line of its own. `current` is again in A, and a range from 0 also
takes the small negative values that a monitor shows without beam. With `wait` the other current must have been in
the range for that many minutes: the pressure needs time to fall after the other beam has gone.
`current_unit`, `current_column` and `time_column` are as above; without `file` the column is one of the same
table. Without `current` nothing is left out, and the report only says what the other beam was. Times without a
logged current of the other beam are not used.

## Cleaning over the years

```bash
shinku-kiryu scrubbing 2030a=a.parquet 2030b=b.parquet 2031=c.parquet ... \
    --base 1e-8 --factor 3 --skip 40 --reference 5 -o out
```

One table for each period of operation, in the order of time. For every gauge and period this takes
the mean over time of factor $(P - \mathrm{base}) / I$ while the current is above 40 % of the highest one so
far, and prints the mean of all gauges against the total beam dose, its exponent $\alpha$ ($dP/dI \propto \mathrm{dose}^{-\alpha}$) in
the first periods (`--reference`) and in the later ones, and

- **which gauges hold the mean up**: those that lie so far above their own earlier power law that
  the excess is more than 3 % (`--share`) of the sum of all gauges, and the mean without them;
- **rises after stops** of 6 h or more (`--stop`): how many gauges rose, by how much, and how many
  were back after 25 to 60 A h.

`report.txt`, `rise.csv` (periods x gauges) and a figure are written. In Python: `period`,
`history`, `History.slope`, `.excess`, `.holding_up` and `restarts` in `shinku.kiryu.scrubbing`.

A mean that stops falling does not show that the wall stopped cleaning up. Look at these first:

- **A few gauges.** The mean belongs to the highest gauges. A section that was opened starts again and
  can carry most of the sum for one or two periods, while the median hardly moves.
- **Activated getters, and gauges switched on again.** Many gauges that rise together after a day of
  maintenance and are back after some 10 A h point to these; a few neighbours that rise much more
  and stay high for longer point to an opening. The readings alone cannot prove either.
  `--skip` leaves out the dose after each stop.
- **The current.** Where the pressure grows faster than the current, dP/dI is higher at higher
  current, and a ring that raises its current from period to period seems to stop cleaning up. Compare
  at one current with `--at 1.0,1.3`, or take the part in proportion with `split_current`.
- **The lower limit.** Gauges at the base count as 0. When most of them are there, the
  mean shows only the few others.

The mean of a period that is long against the dose before it lies a little above the value at its
mean dose; with a first period from 500 to 1200 A h this makes alpha 0.03 too large.

## What to watch for

- **Lower limit.** A cold-cathode gauge that does not discharge shows its lower limit whatever the
  pressure is. Such a reading does not say that the pressure is low. Clipped gauges also bend the
  curve against current just as heating does; `split_current` is for gauges clear of the limit.
- **The fall at a beam loss** is free of the base pressure and of an offset, but holds only the gas
  that stops at once. The default takes 15 minutes.
- **`split_current`** fits $P = P_0 + a I + b\, (I^2/N_b)^2$ ($N_b$ bunches) with a free $a$ for every few days, because
  the wall cleans up. Without the number of bunches it takes it as constant; a filling pattern that
  changed with the current ends up in $b$. A part that follows $(I^2/N_b)^2$ need not be heat:
  electron clouds also grow faster than the current.
- **One hot place** can move the mean of a section. `unusual` compares each gauge with its own usual
  level and with the middle of all gauges. It lists rises, from the largest: a leak, a hot flange, a
  failing gauge. A gauge that is high from the first day and falls is listed apart, since a section
  that was opened looks like that. Pass names to `compare(..., leave_out=...)` or `--leave-out` to
  keep them out of means and fits, and describe the place itself with a `[[gas]]` entry of
  [run.md](run.md).
- **From the gauge to the beam.** `shinku-kiryu factor` ([factor.md](factor.md)) calculates the factor and its
  range for a whole ring. For a calculation of your own, `beam_factor` multiplies the mean reading into the mean
  pressure on the beam, as N2 or as the true total. It depends on the speed of the pump beside the
  gauge at low pressure, on the gas and on the port; use `vary` to see by how much:

```python
from shinku.kiryu.gauges import vary
def factor(speed, h2):
    ...                                     # solve with these values
    return beam_factor(profile, gauges, factors)
x = vary(factor, {"speed": (0.2, 1.0), "h2": ("even", 0.40, 0.50)}, n=300)
np.percentile(x["result"], [2.5, 50, 97.5])
```
