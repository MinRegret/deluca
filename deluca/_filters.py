"""Fixed Hankel filter banks for online prediction and control."""
from functools import lru_cache
from numbers import Integral, Real

import numpy as np


def spectral_filters(m, h, gamma=None):
    """Return h rows of length m, ordered from newest to oldest lag.

    With gamma omitted use the prediction kernel. For control, integrate
    geometric sequences up to 1 - gamma instead. Each row includes the
    fourth root of its eigenvalue.
    """
    if (any(not isinstance(i, Integral) or isinstance(i, bool) for i in (m, h))
            or not 1 <= h <= m):
        raise ValueError("m and h must be integers with 1 <= h <= m")
    if gamma is not None and (not isinstance(gamma, Real) or not 0 <= gamma < 1):
        raise ValueError("gamma must be in [0, 1)")
    return _bank(m, h, gamma).copy()


@lru_cache(maxsize=32)
def _bank(m, h, gamma):
    # These spectra decay rapidly. Diagonalize once in double precision
    # and return each caller a separate copy of the cached bank.
    i = np.arange(1, m + 1, dtype=np.float64)
    s = i[:, None] + i
    if gamma is None:
        H = 2 / (s**3 - s)
    else:
        H = (1 - gamma) ** (s - 1) / (s - 1)
    values, vectors = np.linalg.eigh(H)
    rows = vectors[:, -h:][:, ::-1].T
    # Fix the arbitrary sign for reproducible coefficients.
    signs = np.sign(rows[np.arange(h), np.argmax(np.abs(rows), axis=1)])
    scales = np.maximum(values[-h:][::-1], 0) ** 0.25
    return rows * (scales * signs)[:, None]
