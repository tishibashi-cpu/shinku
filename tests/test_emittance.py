import numpy as np
import pytest

from shinku.kagero.optics import Optics
from shinku.sad.emittance import clean_emittances


def test_roundoff_in_flat_ring():
    raw = np.array([1.18887744e-7, -1.99961828e-37, 8.22457996e-6])
    assert clean_emittances(raw)[1] == 0
    assert raw[1] < 0
    optics = object.__new__(Optics)
    optics.inverse = np.eye(6)[None]
    assert optics.sizes(raw)[0, 1] == 0
    for bad in ([1e-7, -1e-14, 1e-5], [1e-7, 0, -1e-40], [1e-7, np.nan, 1e-5]):
        with pytest.raises(ValueError):
            optics.sizes(bad)
