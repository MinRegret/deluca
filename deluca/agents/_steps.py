"""Shared scalar step sizes for online gradient updates."""

import numpy as np


def step_size(gradient, grad_sq, scale, decay, t):
    """Return the step and the accumulated squared Frobenius norms."""
    if decay is not None:
        # Both explicit boolean values retain their original meaning.
        return scale / (t + 1 if decay else 1), grad_sq
    grad_sq = grad_sq + np.sum(gradient**2)
    # Floor the squared norm before sqrt, including for an initial zero gradient.
    return scale / np.sqrt(np.maximum(grad_sq, 1e-16)), grad_sq
