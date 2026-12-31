"""Online prediction by spectral filtering (Hazan, Singh and Zhang, 2017)."""
from numbers import Integral, Real
from typing import Optional

import jax.numpy as jnp

from deluca.agents._spectral import _vector, check_step, projected_step, spectral_filters
from deluca.agents.core import Agent


class SpectralFiltering(Agent):
    """Predict y[t] given x[t] and all earlier input/output pairs.

    Algorithm 1 of *Learning Linear Dynamical Systems via Spectral Filtering*,
    with h leading filters over the last m inputs. For a known horizon T, use
    m=T and decay=False for the paper's filter bank and constant step size.
    Shorter windows discard older inputs. Missing history starts at zero.

    By default lr_scale multiplies the AdaGrad-Norm step. Set decay=True for
    lr_scale / (t + 1) or False for a constant step. After each squared-error
    update, project the weight matrix onto a Frobenius ball of the given
    radius. Set radius=None to disable projection.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        m: int = 32,
        h: int = 6,
        lr_scale: Real = 0.1,
        decay: Optional[bool] = None,
        radius: Optional[Real] = 10.0,
    ) -> None:
        for n in (input_dim, output_dim):
            if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
                raise ValueError("input_dim and output_dim must be positive integers")
        check_step(lr_scale, radius)
        self.filters = spectral_filters(m, h)
        self.history = jnp.zeros((m, input_dim))
        self.previous_y = jnp.zeros(output_dim)
        self.M = jnp.zeros((output_dim, (h + 2) * input_dim + output_dim))
        self.grad_sq = jnp.zeros((), dtype=self.M.dtype)
        self.t = 0

    def _predict(self, x):
        x = _vector(x, self.history.shape[1], "x", self.M.dtype)
        # The convolution starts at x[t-1]. Only the direct term sees x[t].
        filtered = self.filters @ self.history
        features = jnp.concatenate(
            (filtered.ravel(), self.history[0], x.ravel(), self.previous_y)
        )
        prediction = self.M @ features
        if x.ndim == 2:
            prediction = prediction[:, None]
        return x.ravel(), features, prediction

    def predict(self, x):
        """Read a prediction without advancing time, preserving vector/column form."""
        return self._predict(x)[2]

    __call__ = predict

    def update(self, x, y):
        """Learn from one pair and return the prediction made before observing y."""
        x, features, prediction = self._predict(x)
        y = _vector(y, self.M.shape[0], "y", self.M.dtype).ravel()
        # Differentiate the squared loss in line 7. Line 8 prints the opposite sign.
        gradient = 2 * jnp.outer(prediction.ravel() - y, features)
        self.M, self.grad_sq = projected_step(
            self.M, gradient, self.grad_sq, self.lr_scale, self.decay, self.t, self.radius
        )
        self.history = jnp.concatenate((x[None, :], self.history[:-1]))
        self.previous_y = y
        self.t += 1
        return prediction
