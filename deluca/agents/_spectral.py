"""Fixed Hankel filter banks for online prediction and control."""
import math
from functools import lru_cache
from numbers import Integral, Real

import jax.numpy as jnp
import numpy as np

from deluca.agents._steps import step_size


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
    return jnp.asarray(_bank(m, h, gamma))


@lru_cache(maxsize=32)
def _bank(m, h, gamma):
    # These spectra decay rapidly. Diagonalize once in double precision
    # on the host, caching only NumPy arrays so JAX tracers cannot escape.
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


def _vector(value, size, name, dtype):
    value = jnp.asarray(value, dtype=dtype)
    if value.shape not in ((size,), (size, 1)):
        raise ValueError(f"{name} must have shape ({size},) or ({size}, 1)")
    return value


def check_step(lr_scale, radius):
    if not math.isfinite(lr_scale) or lr_scale < 0:
        raise ValueError("lr_scale must be finite and nonnegative")
    if radius is not None and (not math.isfinite(radius) or radius <= 0):
        raise ValueError("radius must be finite and positive")


def projected_step(M, gradient, grad_sq, lr_scale, decay, t, radius):
    lr, grad_sq = step_size(gradient, grad_sq, lr_scale, decay, t)
    M = M - lr * gradient
    if radius is not None:
        M *= radius / jnp.maximum(radius, jnp.linalg.norm(M))
    return M, grad_sq
