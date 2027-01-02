# SuperKEKB

Both rings of SuperKEKB (KEK, Japan) as an example at full size. The results are explained in
[docs/results/superkekb.md](../../docs/results/superkekb.md).

| File | |
|---|---|
| `sler_1802_60_1.sad`, line `ASC` | lattice of the positron ring (LER), 4 GeV |
| `sher_5781_60_1.sad`, line `ASCE` | lattice of the electron ring (HER), 7 GeV, written against the beam |
| `sler_1802_60_1.wall3d`, `sher_5781_60_1.wall3d` | their vacuum chambers, from [SKEKB_Layout](https://github.com/tishibashi-cpu/SKEKB_Layout) (`synrad3d/wall`), without the comments |
| `ring.py` | light on the walls of both whole rings |
| `arc.toml`, `arc.py` | light and pressure in one arc cell of the LER |
| `ir.py` | light with reflections around the interaction point |
| `impedance.py` | power that the bunches lose to the resistance of the walls, as far as it can be evaluated |
| `ler_materials.csv` | materials of the beam pipes of the LER, from the types of the bellows in SKEKB_Layout; conductivities and thickness assumed |
| `conditioning.py` | gauges next to places opened in the shutdown of 2025: forecast from the first six weeks; the same for a bellows replaced in the winter after it |
| `rga.py` | what a residual gas analyser says about the gas from the walls |
| `data/ler_gauges.csv`, `data/ler_gauges_winter.csv`, `data/ler_rga.csv` | measured: eight and three vacuum gauges of the LER, October 2024 to June 2026; partial pressures, 2019 |

The lattices are as SAD wrote them, without the comments and the commands after the ring. The chambers are a model for calculations: the places of some ducts are estimated.
