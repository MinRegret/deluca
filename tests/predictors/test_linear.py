"""Independent checks of features, prediction timing and online linear updates."""

import pickle

import numpy as np
import pytest

from deluca.predictors import OnlineRegression, SpectralFiltering


def test_scalar_vaw_uses_the_current_input():
    model = OnlineRegression(1, 1, m=0, optimizer="vaw")
    np.testing.assert_array_equal(model.update([1], [1]), [0])
    # The denominator is ridge + x[0]^2 + x[1]^2. Past-only ridge gives 1/2.
    np.testing.assert_allclose(model.predict([1]), [1 / 3])
    np.testing.assert_allclose(model.update([2], [-1]), [2 / 6])


@pytest.mark.parametrize("spectral", [False, True])
@pytest.mark.parametrize("optimizer", ["adagrad", "vaw"])
def test_matches_explicit_history_and_batch_solve(spectral, optimizer):
    rng = np.random.default_rng(7)
    xs, ys = rng.normal(size=(20, 2)), rng.normal(size=(20, 3))
    options = dict(optimizer=optimizer, ridge=.7, lr_scale=.05, radius=.08)
    model = (SpectralFiltering(2, 3, 4, 2, **options) if spectral
             else OnlineRegression(2, 3, 4, **options))
    width = 11 if spectral else 22
    gram = .7 * np.eye(width)
    cross, weights = np.zeros((2, 3, width))
    grad_sq = 0.
    for t, (x, y) in enumerate(zip(xs, ys)):
        past_x = np.vstack((xs[:t][::-1], np.zeros((4, 2))))[:4]
        past_y = np.vstack((ys[:t][::-1], np.zeros((4, 3))))[:4]
        if spectral:
            filtered = model.filters @ past_x
            f = np.r_[filtered.ravel(), past_x[0], x, past_y[0]]
        else:
            f = np.r_[x, past_x.ravel(), past_y.ravel()]
        if optimizer == "vaw":
            gram += np.outer(f, f)
            expected = cross @ np.linalg.solve(gram, f)
            cross += np.outer(y, f)
            weights = np.linalg.solve(gram, cross.T).T
        else:
            expected = weights @ f
            grad = 2 * np.outer(expected - y, f)
            grad_sq += np.sum(grad**2)
            weights -= .05 * grad / np.sqrt(grad_sq)
            weights /= max(1., np.linalg.norm(weights) / .08)

        np.testing.assert_allclose(model.predict(x), expected, atol=1e-12)
        np.testing.assert_allclose(model(x[:, None]), expected[:, None], atol=1e-12)
        assert model.t == t
        result = model.update(x[:, None], y)
        np.testing.assert_allclose(result, expected[:, None], atol=1e-12)
        np.testing.assert_allclose(model.M, weights, atol=1e-12)
        assert model.t == t + 1
        if t == 7:
            model = pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize("cls", [OnlineRegression, SpectralFiltering])
def test_invalid_inputs_leave_state_unchanged(cls):
    for options in [dict(optimizer="invalid"), dict(m=-1), dict(ridge=0), dict(ridge=np.inf)]:
        with pytest.raises(ValueError):
            cls(2, 3, **options)
    model = cls(2, 3, optimizer="vaw")
    model.update([1, 2], [1, 2, 3])
    snapshot = pickle.dumps(model)
    for x, y in [([[1, 2]], [1, 2, 3]), ([0, 1], [1, 2]), ([np.nan, 0], [0, 1, 2])]:
        with pytest.raises(ValueError):
            model.update(x, y)
    assert pickle.dumps(model) == snapshot


def test_legacy_spectral_import_and_factory(tmp_path):
    from deluca import make_agent
    from deluca.agents import SpectralFiltering as legacy

    assert legacy is SpectralFiltering
    model = make_agent("SpectralFiltering", 1, 1)
    assert isinstance(model, SpectralFiltering)
    model.update([1], [3])
    path = tmp_path / "model.pkl"
    model.save(path)
    np.testing.assert_array_equal(legacy.load(path).predict([2]), model.predict([2]))
