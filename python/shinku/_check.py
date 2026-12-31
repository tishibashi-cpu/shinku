"""Checks of numbers that a user gives."""

import numpy as np


def array(x, shape=None, positive=False):
    """x as an array of finite numbers, 0 or above, or above 0 with positive; ValueError otherwise."""
    a = np.asarray(x, dtype=float)
    if shape is not None:
        a = np.broadcast_to(a, shape)
    if not np.isfinite(a).all() or np.any(a <= 0 if positive else a < 0):
        raise ValueError("expected finite physical data in range")
    return a
