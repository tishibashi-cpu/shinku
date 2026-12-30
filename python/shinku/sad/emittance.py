"""Numerical roundoff in SAD normal-mode emittances."""
import numpy as np


def clean_emittances(values):
    """Allow at most one relative machine epsilon of transverse roundoff."""
    em = np.array(values, dtype=float, copy=True)
    if np.isfinite(em[:2]).all():
        tol = np.finfo(float).eps * max(0.0, *em[:2])
        em[:2] = np.where((em[:2] < 0) & (em[:2] >= -tol), 0.0, em[:2])
    return em
