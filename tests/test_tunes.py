"""Tunes set with chosen quadrupoles, checked with a separate run of SAD."""
import os
from pathlib import Path

import numpy as np
import pytest

from shinku.sad.errors import linear_optics
from shinku.sad.tunes import match_tunes

TEXT = (Path(__file__).parents[1] / "examples" / "test_ring" / "test_ring.sad").read_text()
sad = pytest.mark.skipif(not os.environ.get("SHINKU_SAD"), reason="SAD not found")


def test_input():
    with pytest.raises(ValueError, match="2 or more"):
        match_tunes(TEXT, "RING", ["QF"], 1, 1)
    with pytest.raises(ValueError, match="6 or more"):
        match_tunes(TEXT, "RING", ["QF", "QD"], 1, 1, keep="X")


@sad
def test_tunes():
    a = linear_optics(TEXT, "RING")
    goal = a.tunes + [0.013, -0.008]
    m = match_tunes(TEXT, "RING", ["QF", "QD"], *goal)
    b = linear_optics(TEXT, "RING", m.setup)
    assert np.allclose(b.tunes, goal, atol=3e-6) and np.allclose(m.tunes, goal, atol=1e-6)
    assert m.change["QF"] > 0 > m.k1["QD"]
    with pytest.raises(ValueError, match="not in the line"):
        match_tunes(TEXT, "RING", ["QF", "QNONE"], *goal)


@sad
def test_keep():
    """Six quadrupoles of a section: beta and alpha behind it, and so the rest, stay."""
    from shinku.sad.runner import run_sad
    cell = " ".join(f"QA{i} L1 QB{i} L1" for i in (1, 2, 3))
    text = (TEXT[:TEXT.index("LINE")]
            + "QUAD " + " ".join(f"QA{i}=(L=0.4 K1=0.25) QB{i}=(L=0.4 K1=-0.25)" for i in (1, 2, 3))
            + ";\nMARK MB=() ME=() IPX=(BX=3 BY=3 DP=0.001);\n"
            + "QUAD Q1=(L=0.4 K1=0.25) Q2=(L=0.4 K1=-0.25);\n"
            + f"LINE T=(IPX MB {cell} ME {'Q1 L1 Q2 L1 ' * 9});\n")
    names = [f"Q{a}{i}" for i in (1, 2, 3) for a in "AB"]
    what = ["NX", "NY", *(f"{p}{q}" for q in "XY" for p in "BA")]
    ask = "".join(f'Print["RES {w} ",Twiss["{w}","{"$$$" if w[0] == "N" else "ME"}"]];' for w in what)

    def optics(setup):
        r = run_sad(f"{text}\nFFS USE=T;\nCELL; CALC;\n{setup}\n{ask}\nabort;\n")
        return np.array([r.float(w) / (2 * np.pi if w[0] == "N" else 1) for w in what])

    a = optics("")
    m = match_tunes(text, "T", names, *(a[:2] + [0.01, 0.005]), keep="ME")
    b = optics(m.setup)
    assert np.allclose(b[:2] - a[:2], [0.01, 0.005], atol=1e-5)
    assert np.allclose(b[2:], a[2:], atol=2e-3, rtol=2e-3)
