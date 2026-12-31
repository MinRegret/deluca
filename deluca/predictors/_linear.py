"""Online linear prediction with raw or spectrally filtered histories."""

from numbers import Integral, Real

import numpy as np

from deluca._filters import spectral_filters
from deluca.core import Object

from ._validation import _vector


def _push(history, value):
    """Keep the newest observation in row zero. A zero-length history is valid."""
    if len(history):
        history[1:] = history[:-1]
        history[0] = value


def _finite(value):
    return isinstance(value, Real) and np.isfinite(value)


class _LinearPredictor(Object):
    """Fit a linear map on features fixed before the current target arrives."""

    def __init__(self, input_dim, output_dim, m, optimizer, lr_scale, radius, ridge, decay=None):
        for n in (input_dim, output_dim):
            if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
                raise ValueError("input_dim and output_dim must be positive integers")
        if not isinstance(m, Integral) or isinstance(m, bool) or m < 0:
            raise ValueError("m must be a nonnegative integer")
        if optimizer not in ("adagrad", "vaw"):
            raise ValueError("optimizer must be 'adagrad' or 'vaw'")
        if not _finite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        if not _finite(lr_scale) or lr_scale < 0:
            raise ValueError("lr_scale must be finite and nonnegative")
        if radius is not None and (not _finite(radius) or radius <= 0):
            raise ValueError("radius must be finite and positive")
        self.input_dim, self.output_dim, self.m = input_dim, output_dim, m
        self.optimizer, self.ridge = optimizer, ridge
        self.lr_scale, self.radius, self.decay = lr_scale, radius, decay
        self.history = np.zeros((m, input_dim))
        self.t = 0

    def _init_weights(self, width):
        self.M = np.zeros((self.output_dim, width))
        self.grad_sq = 0.
        if self.optimizer == "vaw":
            self._inverse = np.eye(width) / self.ridge

    def _step(self, x, y=None):
        x = _vector(x, self.input_dim, "x")
        f = self._features(x.ravel())
        fitted = self.M @ f
        if self.optimizer == "vaw":
            # The current feature contributes to the Gram matrix before
            # prediction. Only past labels contribute to the numerator.
            v = self._inverse @ f
            denominator = 1 + f @ v
            prediction = fitted / denominator
            if y is not None:
                # Sherman-Morrison and recursive least squares. M stores
                # the ridge fit on all labeled pairs seen so far.
                self._inverse -= np.outer(v, v) / denominator
                self.M += np.outer(y - fitted, v) / denominator
        else:
            prediction = fitted
            if y is not None:
                grad = 2 * np.outer(prediction - y, f)
                if self.decay is None:
                    self.grad_sq += np.sum(grad**2)
                    rate = self.lr_scale / np.sqrt(max(self.grad_sq, 1e-16))
                else:
                    rate = self.lr_scale / (self.t + 1 if self.decay else 1)
                self.M -= rate * grad
                if self.radius is not None:
                    self.M *= self.radius / max(self.radius, np.linalg.norm(self.M))
        if y is not None:
            _push(self.history, x.ravel())
            self._remember_y(y)
            self.t += 1
        return prediction if x.ndim == 1 else prediction[:, None]

    def predict(self, x):
        """Predict without advancing time, preserving vector or column form."""
        return self._step(x)

    __call__ = predict

    def update(self, x, y):
        """Learn from one pair and return the prediction made before observing y."""
        return self._step(x, _vector(y, self.output_dim, "y").ravel())


class OnlineRegression(_LinearPredictor):
    """Regress y[t] on x[t], then the last m inputs and the last m outputs.

    Histories are newest first and initially zero. Use m=0 for ordinary
    online linear regression. The default step is AdaGrad-Norm on squared
    loss, with Frobenius projection unless radius is None. With optimizer
    'vaw', use Vovk-Azoury-Warmuth prediction with ridge regularization.
    VAW includes today's features in the Gram matrix, ignores lr_scale and
    radius, and uses only targets from earlier rounds.
    """

    def __init__(self, input_dim, output_dim, m=4, *, optimizer="adagrad",
                 lr_scale=.1, radius=10., ridge=1.):
        super().__init__(input_dim, output_dim, m, optimizer, lr_scale, radius, ridge)
        self.output_history = np.zeros((m, output_dim))
        self._init_weights((m + 1) * input_dim + m * output_dim)

    def _features(self, x):
        return np.concatenate((x, self.history.ravel(), self.output_history.ravel()))

    def _remember_y(self, y):
        _push(self.output_history, y)


class SpectralFiltering(_LinearPredictor):
    """Predict y[t] using Algorithm 1 of Hazan, Singh and Zhang (2017).

    The h leading filters act on the last m inputs, with direct terms for
    x[t-1], x[t] and y[t-1]. Missing history starts at zero. For the paper's
    filter bank and constant step over a known horizon T, use m=T and
    decay=False. Set decay=True for lr_scale / (t + 1), or leave it unset
    for AdaGrad-Norm. Use radius=None to disable Frobenius projection.

    With optimizer='vaw', ridge controls regularization. This alternative
    uses the same features and ignores lr_scale, decay and radius.
    """

    def __init__(self, input_dim, output_dim, m=32, h=6, lr_scale=.1, decay=None,
                 radius=10., *, optimizer="adagrad", ridge=1.):
        super().__init__(input_dim, output_dim, m, optimizer, lr_scale, radius, ridge, decay)
        if not isinstance(h, Integral) or isinstance(h, bool) or not 1 <= h <= m:
            raise ValueError("h must be an integer with 1 <= h <= m")
        self.h = h
        self.filters = spectral_filters(m, h)
        self.previous_y = np.zeros(output_dim)
        self._init_weights((h + 2) * input_dim + output_dim)

    def _features(self, x):
        filtered = self.filters @ self.history
        return np.concatenate((filtered.ravel(), self.history[0], x, self.previous_y))

    def _remember_y(self, y):
        self.previous_y = y.copy()
