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

The lattices are as SAD wrote them, without the comments and the commands after the ring. The chambers are a model for calculations: the places of some ducts are estimated.
