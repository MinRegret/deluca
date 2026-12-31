"""Kalman timing, exact observations and stability of the estimation error."""

import numpy as np
import pytest

from deluca.predictors import KalmanFilter


def test_scalar_prediction_before_correction():
    # s' = 2s + x + w, y = s + 3x + v. Initial mean 1 and variance 2.
    kf = KalmanFilter([[2]], [[1]], [[1]], [[1]], [[2]], D=[[3]],
                      initial_mean=[[1]], initial_cov=[[2]])
    np.testing.assert_array_equal(kf([2]), [7])
    np.testing.assert_array_equal(kf.predict([[2]]), [[7]])
    assert kf.t == 0
    # K = 1/2. The posterior has mean 3 and variance 1.
    np.testing.assert_array_equal(kf.update([[2]], [11]), [[7]])
    np.testing.assert_allclose(kf.mean, [8])
    np.testing.assert_allclose(kf.cov, [[5]])
    # K = 5/7. The posterior has mean 13 and variance 10/7.
    np.testing.assert_array_equal(kf.update([-1], [[12]]), [5])
    np.testing.assert_allclose(kf.mean, [25])
    np.testing.assert_allclose(kf.cov, [[47/7]])
    assert kf.t == 2


def test_known_zero_initial_state_and_noiseless_dynamics():
    kf = KalmanFilter([[.5]], [[2, -1]], [[1]], [[0]], [[0]])
    np.testing.assert_array_equal(kf.update([3, 1], [0]), [0])
    np.testing.assert_array_equal(kf.update([[0], [0]], [5]), [[5]])
    np.testing.assert_array_equal(kf.predict([0, 0]), [2.5])
    np.testing.assert_array_equal(kf.cov, [[0]])


def test_redundant_noiseless_sensors():
    kf = KalmanFilter(np.eye(2), [[1], [0]], [[1, 0], [2, 0]],
                      np.zeros((2, 2)), np.zeros((2, 2)), initial_cov=np.eye(2))
    np.testing.assert_array_equal(kf.update([[1]], [3, 6]), [[0], [0]])
    np.testing.assert_allclose(kf.mean, [4, 0])
    np.testing.assert_allclose(kf.cov, np.diag([0., 1.]), atol=1e-14)
    np.testing.assert_allclose(kf.predict([0]), [4, 8])


def test_observed_unstable_mode_has_bounded_error():
    a, q, r = 1.1, .0625, .25
    kf = KalmanFilter([[a]], [[0]], [[1]], [[q]], [[r]], initial_mean=[1])
    state = 1.
    errors = []
    for w, v in np.random.default_rng(23).normal(size=(200, 2)):
        y = state + np.sqrt(r) * v
        prediction = kf.update([0], [y])
        errors.append(state - prediction[0])
        assert 0 <= kf.cov[0, 0] <= a**2 * r + q
        state = a * state + np.sqrt(q) * w

    # The state grows, while the error covariance converges to the positive
    # solution of P = a^2 P r / (P + r) + q.
    assert abs(state) > 1e7
    assert np.mean(np.square(errors)) < 1
    b = r * (1 - a**2) - q
    np.testing.assert_allclose(kf.cov[0, 0], (np.sqrt(b**2 + 4*q*r) - b) / 2)


@pytest.mark.parametrize("name, value", [
    ("Q", [[-1]]),
    ("R", [[1, .2], [.5, 1]]),
    ("R", [[1, 2], [2, 1]]),
    ("D", [[0]]),
    ("initial_mean", [0, 1]),
    ("initial_cov", [[np.nan]]),
])
def test_invalid_parameters(name, value):
    params = dict(A=[[1]], B=[[1]], C=[[1], [1]], Q=[[1]], R=np.eye(2))
    params[name] = value
    with pytest.raises(ValueError, match=name):
        KalmanFilter(**params)


def test_invalid_observation_does_not_advance():
    kf = KalmanFilter([[1]], [[1]], [[1]], [[1]], [[1]])
    with pytest.raises(ValueError, match="y"):
        kf.update([3], [1, 2])
    assert kf.t == 0
    np.testing.assert_array_equal(kf.predict([3]), [0])
