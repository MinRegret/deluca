"""Validation and projected updates for spectral controllers."""
import math

import numpy as np

from deluca._filters import spectral_filters
from deluca.agents._steps import step_size


def _vector(value, size, name, dtype):
    value = np.asarray(value, dtype=dtype)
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
        M *= radius / np.maximum(radius, np.linalg.norm(M))
    return M, grad_sq
