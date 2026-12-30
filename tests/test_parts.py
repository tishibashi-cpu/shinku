"""Direct light in parts: the same rays as in one go, also after an interruption."""

import numpy as np
import pytest

from shinku.kosen.direct import direct_light
from shinku.kosen.heat import WallLoad
from shinku.kosen.parts import direct_light_in_parts
from shinku.kosen.sources import build_sources
from test_beam import _beam, _far_wall
from test_sources import _table

EDGES = np.linspace(-1.5, 1.5, 61)
OPTIONS = dict(h_res=2e-2, n_power=12, n_number=12, chunk=10_000)


@pytest.fixture(scope="module")
def case():
    """A bend and a quadrupole: slices of both kinds, closed orbit and particles of the beam."""
    t = _table([("BEND", {"L": 2.0, "ANGLE": 0.05}), ("DRIFT", {"L": 0.5}),
                ("QUAD", {"L": 1.0, "K1": 0.5})])
    t.geometry[:, 0] = t.s
    src, _ = build_sources(t)
    return src, t, _far_wall(), dict(OPTIONS, beam=_beam(len(src.s), 1e-3, 1e-4, 5e-4, 5e-5))


def profile(hits):
    return {"y": np.histogram(hits.point[:, 1], EDGES, weights=hits.power)[0], "n": len(hits),
            "piece": WallLoad(*hits.point[hits.point[:, 1] > 0.5].T,
                              hits.power[hits.point[:, 1] > 0.5])}


def same(a, b):
    # not to the last digit: with some versions of numpy it depends on where an array lies in the memory
    assert (a.rays, a.parts) == (b.rays, b.parts)
    assert (a.power, a.lost_power) == pytest.approx((b.power, b.lost_power), rel=1e-12)
    for k in ("y", "n"):
        np.testing.assert_allclose(a.value[k], b.value[k], rtol=1e-12)
    np.testing.assert_allclose(a.value["piece"].power, b.value["piece"].power, rtol=1e-12)


def test_same_rays_as_in_one_go(case):
    src, t, wall, options = case
    whole, parts = direct_light(src, t, wall, 0.5, **options), []
    a = direct_light_in_parts(profile, src, t, wall, 0.5, progress=lambda i, n: parts.append((i, n)),
                              **options)
    b = profile(whole)
    assert a.parts > 5 and parts == [(i + 1, a.parts) for i in range(a.parts)]
    assert a.rays == a.value["n"] == len(whole)
    np.testing.assert_allclose(a.value["y"], b["y"], rtol=1e-12)
    np.testing.assert_allclose(a.value["piece"].s, b["piece"].s, rtol=1e-12)
    np.testing.assert_allclose(a.value["piece"].power, b["piece"].power, rtol=1e-12)
    assert a.power == pytest.approx(whole.power.sum(), rel=1e-12)
    assert a.photons == pytest.approx(whole.photons.sum(), rel=1e-12)
    assert a.lost_power == pytest.approx(whole.lost_power, abs=1e-12 * a.power)


def test_goes_on_after_an_interruption(case, tmp_path):
    src, t, wall, options = case
    folder, calls = tmp_path / "parts", []

    def slow(hits):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return profile(hits)

    def run(f=slow, **new):
        calls.clear()
        return direct_light_in_parts(f, src, t, wall, 0.5, folder=folder, **options | new)

    with pytest.raises(KeyboardInterrupt):
        run()
    assert len(list(folder.glob("part_*.npz"))) == 3
    calls.clear()
    whole = direct_light_in_parts(profile, src, t, wall, 0.5, **options)
    again = direct_light_in_parts(lambda h: calls.append(1) or profile(h), src, t, wall, 0.5,
                                  folder=folder, **options)
    same(again, whole)
    assert len(calls) == whole.parts - 2            # the first again, to compare, and the missing ones
    # a damaged part is traced again, the finished result is there at once
    path = sorted(folder.glob("part_*.npz"))[2]
    path.write_bytes(path.read_bytes()[:100])
    same(run(), whole)
    assert len(calls) == 2
    same(run(), whole)
    assert len(calls) == 1
    # other inputs, another function
    with pytest.raises(ValueError, match="another calculation"):
        run(h_res=3e-2)
    with pytest.raises(ValueError, match="something else"):
        run(lambda h: dict(profile(h), y=2 * profile(h)["y"]))
    with pytest.raises(ValueError, match="something else"):
        run(lambda h: h.power.sum())
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        direct_light_in_parts(profile, src, t, wall, folder=tmp_path / "mine", **options)


def test_what_the_function_may_return(case):
    src, t, wall, options = case

    def run(f, **new):
        return direct_light_in_parts(f, src, t, wall, **options | new)

    a = run(lambda h: h.power.sum())
    assert a.value == pytest.approx(a.power, rel=1e-12)
    piece = run(lambda h: WallLoad(*h.point.T, h.power)).value
    assert isinstance(piece, WallLoad) and len(piece) == a.rays
    with pytest.raises(TypeError, match=r"take \[0\]"):
        run(lambda h: np.histogram(h.power, 5))
    with pytest.raises(TypeError, match="NoneType"):
        run(lambda h: None)
    with pytest.raises(ValueError, match="same shape"):
        run(lambda h: h.power)
    with pytest.raises(ValueError, match="montecarlo"):
        run(profile, method="montecarlo")
    none = run(lambda h: np.histogram(h.power, EDGES)[0], select=np.zeros(len(src.s), dtype=bool))
    assert none.rays == 0 and none.value.shape == (60,) and none.power == 0
