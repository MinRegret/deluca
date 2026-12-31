"""Causal Chebyshev preconditioning for online predictors."""

from numbers import Integral

import numpy as np

from ._kalman import KalmanFilter
from ._linear import _push
from ._validation import _vector


class Preconditioned:
    """Learn the transformed target y[t] + sum_j c[j] y[t-j].

    The coefficients [1, c[1], ..., c[d]] are the descending powers of
    the monic Chebyshev polynomial of degree d on [-1, 1]. We subtract
    the known history term from the inner prediction. Thus the original
    and transformed prediction errors agree on every round. Missing
    targets are zero. Degrees zero and one leave the targets unchanged.

    A Kalman filter models the original observations, so only the two
    identity transformations are valid for that predictor.

    The supplied predictor is updated in place. Keep this wrapper across
    batches to retain the history of original, untransformed observations.
    """

    def __init__(self, predictor, degree=5):
        if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        inner = predictor
        while isinstance(inner, Preconditioned):
            inner = inner.predictor
        if degree >= 2 and isinstance(inner, KalmanFilter):
            raise ValueError(
                "KalmanFilter models the original observations. Use it directly "
                "or precondition OnlineRegression or SpectralFiltering instead."
            )
        self.predictor, self.degree = predictor, degree
        self.input_dim, self.output_dim = predictor.input_dim, predictor.output_dim
        basis = np.polynomial.Chebyshev.basis(degree)
        powers = basis.convert(kind=np.polynomial.Polynomial).coef
        self.coefficients = powers[::-1] / powers[-1]
        self.history = np.zeros((degree, self.output_dim))

    @property
    def t(self):
        return self.predictor.t

    def predict(self, x):
        """Predict in the original coordinates without updating either history."""
        offset = self.coefficients[1:] @ self.history
        prediction = self.predictor.predict(x)
        return prediction - offset.reshape(prediction.shape)

    __call__ = predict

    def update(self, x, y):
        """Train the inner predictor and return the pre-update prediction of y."""
        y = _vector(y, self.output_dim, "y")
        offset = self.coefficients[1:] @ self.history
        prediction = self.predictor.update(x, y + offset.reshape(y.shape))
        _push(self.history, y.ravel())
        return prediction - offset.reshape(prediction.shape)
