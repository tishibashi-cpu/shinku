"""Invented test lattices for the checks (not a real machine)."""

# 4 GeV ring of 40 FODO cells with 80 identical bends (theta = pi/40, L = 2 m).
# Format template: {fb1}, {fb2}.
FODO_RING = """MOMENTUM = 4e9;
MARK   M0 =();
DRIFT  L1 =(L=1.2);
BEND   B  =(L=2 ANGLE=0.0785398163 F1=0 FB1={fb1} FB2={fb2} FRINGE=1);
QUAD   QF =(L=0.4 K1= 0.36) QD =(L=0.4 K1=-0.36);
CAVI   C1 =(L=0 VOLT=5e6 HARM=1000);
LINE   CELL1=(QF L1 B L1 QD L1 B L1);
LINE   RING=(M0 C1 40*CELL1);
FFS USE=RING;
CELL;
"""
FODO_BEND_LENGTH = 2.0

# Transport line with one weak bend, for photon directions.
PHOTON_LINE = """MOMENTUM = 4e9;
MARK   M0 =();
DRIFT  L1 =(L=1);
BEND   B1 =(L=2 ANGLE=0.02);
LINE   RING=(M0 L1 B1 L1);
FFS USE=RING;
INS; CALC;
"""
