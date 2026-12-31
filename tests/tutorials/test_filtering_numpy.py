"""Check the scalar spectral filtering example, including prediction timing."""

import numpy as np
import pytest

from deluca.agents import SpectralFiltering
from tests.tutorials import definitions


@pytest.mark.parametrize("h", [0, 6])
def test_prediction_before_update(h):
    ns = definitions("agents/spectral_filtering.ipynb")
    bank = ns["spectral_filters"](32, 6)[:h]
    learner = SpectralFiltering(1, 1)
    if h:
        np.testing.assert_allclose(bank, learner.filters, atol=1e-7)
    else:
        learner.filters = np.zeros_like(learner.filters)

    x = np.random.default_rng(7).normal(size=200)
    y = ns["outputs"](x)
    lags = np.arange(len(x))
    np.testing.assert_allclose(y, np.convolve(x, .98**lags - .5**lags)[:len(x)], atol=1e-12)
    predictions, weights = ns["predict"](x, y, bank)
    expected = [learner.update(np.array([a]), np.array([b]))[0] for a, b in zip(x, y)]
    np.testing.assert_allclose(predictions, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(weights, learner.M[0, -len(weights):], rtol=3e-6, atol=3e-6)
