"""Files with the 3D temperature: VTK and the HTML page."""

import base64
import json
import re

import numpy as np
import pytest

from shinku.kosen.heat import HeatModel  # noqa: E402


def block(kind="box"):
    if kind == "box":
        m = HeatModel("box", cell=5e-3, mirror=1)
        m.add("body", 390.0, (0, 0.04), (0, 0.02), (0, 0.03))
        m.add("fin </script>", 200.0, (0.04, 0.05), (0, 0.01), (0, 0.03))
        m.heat([[0.0, 0.01, 0.015]], [10.0], tol=6e-3)
        m.cool(1000.0, 2, 0.03, name="water")
    else:
        m = HeatModel("cylinder", cell=(5e-3, 0.2, 5e-3))
        m.add("ring", 390.0, (0.04, 0.05), (0, 2 * np.pi), (0, 0.03))
        m.heat([[0.04, 1.0, 0.015]], [10.0], tol=1e-2)
        m.cool(1000.0, 2, 0.03, name="water")
    return m.solve(check=False)


def read_vtk(path):
    raw = path.read_bytes()
    n = [int(v) for v in re.search(rb"DIMENSIONS (\d+) (\d+) (\d+)", raw).groups()]
    head = re.search(rb"POINTS (\d+) float\n", raw)
    points = np.frombuffer(raw, ">f4", 3 * int(head[1]), head.end()).reshape(-1, 3)
    out = {}
    for name, t in (("T", ">f4"), ("part", ">i4")):
        h = re.search(rb"SCALARS " + name.encode() + rb" \w+ 1\nLOOKUP_TABLE default\n", raw)
        out[name] = np.frombuffer(raw, t, int(np.prod([v - 1 for v in n])), h.end())
    return n, points, out


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_vtk(tmp_path, kind):
    r = block(kind)
    r.write_vtk(tmp_path / "t.vtk")
    n, points, cells = read_vtk(tmp_path / "t.vtk")
    assert n == [len(e) for e in r.edges]
    shape = [v - 1 for v in n]
    np.testing.assert_allclose(cells["T"].reshape(shape, order="F"), r.T, rtol=1e-6)
    np.testing.assert_array_equal(cells["part"].reshape(shape, order="F"), r.part)
    p = points.reshape(*n, 3, order="F")[1, 2, 3]
    a, b, c = (e[i] for e, i in zip(r.edges, (1, 2, 3)))
    want = (a, b, c) if kind == "box" else (a * np.cos(b), a * np.sin(b), c)
    np.testing.assert_allclose(p, want, rtol=1e-6)


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_html(tmp_path, kind):
    r = block(kind)
    r.write_html(tmp_path / "t.html", title="a < b", scale=2.0, offset=1.0, unit="K/A",
                 marks={"sensor": (0.01, 0.01, 0.01)})
    text = (tmp_path / "t.html").read_text()
    assert "a &lt; b" in text and "__DATA__" not in text and text.count("</script>") == 1
    data = json.loads(re.search(r"const D=(\{.*\});\n", text)[1])
    q = np.frombuffer(base64.b64decode(data["T"]), "<u2").reshape(r.T.shape)
    ok = r.part >= 0
    assert np.all(q[~ok] == 65535)
    t = data["lo"] + (data["hi"] - data["lo"]) * q[ok] / 65534
    np.testing.assert_allclose(t, (r.T[ok] - 1.0) * 2.0, atol=(data["hi"] - data["lo"]) / 1e5)
    assert data["names"] == r.names and data["around"] == (kind == "cylinder")
    assert data["mirror"] == (1 if kind == "box" else None)
