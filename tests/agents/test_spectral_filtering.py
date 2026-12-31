"""Reference predictions and updates for online spectral filtering."""

import jax
import numpy as np
import pytest

from deluca.agents import SpectralFiltering


@pytest.mark.parametrize("decay, radius", [(False, None), (True, 0.1), (None, 0.1)])
def test_online_updates_match_explicit_convolution(decay, radius):
    agent = SpectralFiltering(2, 3, m=3, h=2, lr_scale=0.08, decay=decay, radius=radius)
    # Z[i,j] = integral_0^1 (1-a)^2 a^(i+j) da for zero-based i,j.
    indices = np.arange(1, 4)
    s = np.add.outer(indices, indices)
    values, vectors = np.linalg.eigh(2 / (s**3 - s))
    top = np.argsort(values)[-2:][::-1]
    filters = values[top, None] ** 0.25 * vectors[:, top].T
    # Eigenvector signs are arbitrary. Align them to compare the weights too.
    filters *= np.sign((filters * np.asarray(agent.filters)).sum(axis=1))[:, None]

    rng = np.random.default_rng(17)
    xs, ys = rng.normal(size=(8, 2)), rng.normal(size=(8, 3))
    weights = np.zeros((3, 11))
    grad_sq = 0
    for t, (x, y) in enumerate(zip(xs, ys)):
        filtered = np.zeros((2, 2))
        for lag in range(1, min(t, 3) + 1):
            filtered += np.outer(filters[:, lag - 1], xs[t - lag])
        previous_x = xs[t - 1] if t else np.zeros(2)
        previous_y = ys[t - 1] if t else np.zeros(3)
        features = np.r_[filtered.ravel(), previous_x, x, previous_y]
        expected = weights @ features
        np.testing.assert_allclose(agent.predict(x), expected, atol=1e-6)
        np.testing.assert_allclose(agent(x[:, None]), expected[:, None], atol=1e-6)
        assert agent.t == t
        np.testing.assert_allclose(agent.update(x, y), expected, atol=1e-6)

        gradient = 2 * np.outer(expected - y, features)
        grad_sq += np.linalg.norm(gradient) ** 2
        divisor = np.sqrt(grad_sq) if decay is None else (t + 1 if decay else 1)
        weights -= 0.08 * gradient / divisor
        if radius is not None and np.linalg.norm(weights) > radius:
            weights *= radius / np.linalg.norm(weights)
        np.testing.assert_allclose(agent.M, weights, atol=1e-6)


def test_jitted_scan_learns_from_columns_after_zero_gradient():
    def step(agent, pair):
        prediction = agent.update(*pair)
        return agent, prediction

    xs = np.random.default_rng(0).normal(size=(256, 1, 1))
    xs[0] = 0
    ys = 0.7 * xs
    scan = jax.jit(lambda agent, data: jax.lax.scan(step, agent, data))
    trained, predictions = scan(SpectralFiltering(1, 1), (xs, ys))
    assert trained.t == len(xs)
    assert predictions.shape == ys.shape
    losses = (predictions - ys) ** 2
    assert losses[-32:].mean() < 0.01 * losses[:32].mean()


def test_invalid_shapes_do_not_advance_time():
    agent = SpectralFiltering(2, 3)
    with pytest.raises(ValueError, match="x must have shape"):
        agent.predict([[1, 2]])
    with pytest.raises(ValueError, match="y must have shape"):
        agent.update([1, 2], [3])
    assert agent.t == 0


@pytest.mark.parametrize(
    "kwargs", [dict(input_dim=0), dict(output_dim=1.5), dict(radius=0), dict(lr_scale=-1)]
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SpectralFiltering(**{"input_dim": 1, "output_dim": 1, **kwargs})
