import numpy as np

from shinku.kosen import post


def test_missing_wall_corner(monkeypatch):
    radius = np.array([[np.inf, 1.0, 1.0], [1.0, 1.0, 1.0]])
    monkeypatch.setattr(post, "aperture", lambda *args: radius)
    with np.errstate(invalid="raise"):
        area = post.cell_areas(None, None, [0, 1], [0, 90, 180])
    assert np.isnan(area[0, 0])
    np.testing.assert_allclose(area[0, 1], np.sqrt(2))
