"""Chebyshev lag order, original-target history and preservation of errors."""

import pickle

import numpy as np
import pytest

from deluca.predictors import KalmanFilter, OnlineRegression, Preconditioned, SpectralFiltering


@pytest.mark.parametrize("degree", [0, 2, 3, 5])
@pytest.mark.parametrize("cls", [OnlineRegression, SpectralFiltering])
def test_transformed_error_and_continuation(degree, cls):
    predictor = Preconditioned(cls(2, 3, optimizer="vaw"), degree)
    reference = cls(2, 3, optimizer="vaw")
    # Explicit coefficients in order of increasing lag, starting at lag zero.
    c = {0: [1], 2: [1, 0, -.5], 3: [1, 0, -.75, 0], 5: [1, 0, -1.25, 0, .3125, 0]}
    np.testing.assert_array_equal(predictor.coefficients, c[degree])
    rng = np.random.default_rng(42)
    xs, ys = rng.normal(size=(24, 2)), rng.normal(size=(24, 3))
    for t, (x, y) in enumerate(zip(xs, ys)):
        target = sum(a * ys[t-j] for j, a in enumerate(c[degree]) if j <= t)
        expected = reference.update(x, target)
        before = predictor.predict(x)
        np.testing.assert_array_equal(predictor(x[:, None]), before[:, None])
        assert predictor.t == t
        result = predictor.update(x[:, None], y)
        np.testing.assert_array_equal(result, before[:, None])
        np.testing.assert_allclose(before - y, expected - target, atol=1e-12)
        np.testing.assert_allclose(predictor.predictor.M, reference.M, atol=1e-12)
        if degree == 0:
            np.testing.assert_array_equal(before, expected)
        if t == 8:
            predictor = pickle.loads(pickle.dumps(predictor))


def test_validation_and_history_ownership():
    model = OnlineRegression(1, 1)
    for degree in [-1, True, 1.5]:
        with pytest.raises(ValueError):
            Preconditioned(model, degree)
    wrapped = Preconditioned(model)
    y = np.array([[4.]])
    wrapped.update([1], y)
    y[:] = 0.
    np.testing.assert_array_equal(wrapped.history[0], [4.])
    with pytest.raises(ValueError):
        wrapped.update([1], [2, 3])
    assert wrapped.t == model.t == 1
    np.testing.assert_array_equal(wrapped.history[0], [4.])


@pytest.mark.parametrize("degree", [0, 1])
def test_kalman_identity_only(degree):
    params = ([[.9]], [[1.]], [[1.]], [[.01]], [[.2]])
    reference = KalmanFilter(*params)
    model = Preconditioned(KalmanFilter(*params), degree)
    for t in range(12):
        x, y = [t / 3], [(-1.)**t]
        np.testing.assert_array_equal(model.predict(x), reference.predict(x))
        np.testing.assert_array_equal(model.update(x, y), reference.update(x, y))

    for inner in (model.predictor, model):
        for d in (2, 5):
            with pytest.raises(ValueError, match="KalmanFilter models the original"):
                Preconditioned(inner, d)
    assert model.t == 12
