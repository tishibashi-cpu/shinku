# sadcheck: checking the radiation of a SAD build

`shinku-sadcheck` (or `python -m shinku.sadcheck`) runs SAD on small invented
lattices and compares the radiation with analytic answers. The SAD version
number is not used: builds from different branches number their versions
differently (e.g. 1.5.2k64 and 1.4.8k64), and old builds stay in use after a
change.

Results are remembered per SAD binary (SHA-256 of `obj/<arch>/sad1.exe`, of all of them if several
architectures were built) in `~/.cache/shinku/sadcheck.json`; rebuilding SAD triggers a new check, and
so does an incomplete entry in this file. If only a script and no binary can be found, nothing is
remembered. `--no-cache` repeats the checks in any case.

| Exit code | Meaning |
|---|---|
| 0 | all checks agree with theory |
| 1 | at least one does not |
| 2 | SAD was not found or could not be run, or a check gave no answer (`unknown`); `--fix` then applies nothing |

`--json` prints one object in all three cases, here shortened:

```json
{"sad": "/path/to/SAD/bin/gs", "fingerprint": "v5-3a6e...",
 "results": [{"name": "tphrec_direction", "status": "ok", "value": 0.9957, "expected_ok": 1.0, "expected_bug": 2.0}]}
```

`value` is `null` for a check without an answer. If SAD could not even be started, `results` is empty and
`error` says why.

## Checks

| Check | Test | Theory | Builds that differ |
|---|---|---|---|
| `tphrec_direction` | 4 GeV beam with y' = 1e-3 through a horizontal bend (θ = 0.02); median vertical angle of the `PhotonList` directions divided by y' | 1 | 2 |
| `tbende_exit_ramp` | FODO ring of 80 bends (θ = π/40, L = 2 m); U0 drop from a 0.3 m fringe ramp (`FB2`) at the exit only, divided by the drop from the same ramp at the entrance (`FB1`). The entrance drop is also checked against g²F/6 per edge | 1 | 2.87 (in this ring) |

- **`tphrec_direction`: a bug, reported as `BUG`** (`tphrec` in `src/photons.f`).
  `gv1 = tforbitgeo(gv, cod)` is already rotated along the particle; multiplying it by
  (px, py, pz) applied the beam angles again. Photon directions get twice the beam
  angle and twice the opening angle. The maintainer of SAD has fixed it (2026-12-18,
  `dpa = dp*gv1(:,3)`, equivalent to the patch here); builds without the fix remain in
  use.
- **`tbende_exit_ramp`: a bug, reported as `BUG`** (`tbende` in
  `src/tbende.f`). For a bend with ANGLE ≠ 0 and K1 = 0, `Emittance[]` gives a smaller
  U0 and less quantum excitation with a ramp at the exit than with the same ramp at the
  entrance. The high-field slice of the exit ramp is called with
  `enarad = .false.`. Tracking (`tbend.f`), bends with K1 and zero-angle bends do not show the
  difference. The maintainer of SAD has confirmed it (2026-12-31) and will change it as the patch here does, in
  a coming version of the `devel` branch.

## What this changes in Shinku

- **Light (Kosen): the PhotonList is not used.** The sources are computed from the closed orbit
  and the fields ([sources.md](sources.md)). SAD's `PhotonList` serves only for comparisons
  (`shinku.sad.photons`, `benchmarks/run.py`), so `tphrec_direction` changes no result.
- **Emittances:** unless they are given in the input, they come from `Emittance[]`, and
  `tbende_exit_ramp` changes them: the horizontal emittance by 0.2 % to 1.5 % in the rings tried.
  They set the beam size, which the Touschek lifetime (Kagero) and the light that the beam size adds
  in quadrupoles depend on. The closed orbit moves by less than 1 µm, and the light of
  the bends does not change noticeably.

## Patches

`--fix [SRC]` applies the patches for what the checks found to the SAD source tree
SRC (default: the tree that holds `bin/gs`), after a dry run. It reports when
a patch is already applied (then SAD was not rebuilt) or does not apply (the
source differs from the version the patch was made for; fix by hand from the
patch). Rebuild SAD afterwards (`make all`). Nothing is changed without
`--fix`; `--fix --dry-run` only tests the patches. The patches are SAD code under
KEK's BSD 3-Clause license.

| Patch | For | Applied with |
|---|---|---|
| `tphrec_direction.patch` | `tphrec_direction` | `--fix` |
| `tbende_exit_ramp.patch` | `tbende_exit_ramp` | `--fix` |

Both changes are confirmed by the maintainer of SAD. `--experimental` is for patches that are only proposals; at present
there is none.

## Usage notes printed with every report

`RADCOD` off by default; OFFSET markers carrying radiation; `EX` vs `PEX`;
element names for `Element[...]`. See `python/shinku/sadcheck/notes.py`.
