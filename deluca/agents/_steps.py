"""Shared scalar step sizes for online gradient updates."""

import jax.numpy as jnp


def step_size(gradient, grad_sq, scale, decay, t):
    """Return the step and the accumulated squared Frobenius norms."""
    if decay is not None:
        # Both explicit boolean values retain their original meaning.
        return scale / jnp.where(decay, t + 1, 1), grad_sq
    grad_sq = grad_sq + jnp.sum(gradient**2)
    # Floor the squared norm before sqrt, including for an initial zero gradient.
    return scale / jnp.sqrt(jnp.maximum(grad_sq, 1e-16)), grad_sq
