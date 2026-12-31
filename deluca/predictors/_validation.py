"""Input validation shared by online predictors."""
import numpy as np


def _array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _vector(value, size, name):
    vector = _array(value, name)
    if vector.shape not in ((size,), (size, 1)):
        raise ValueError(f"{name} must have shape ({size},) or ({size}, 1)")
    return vector
