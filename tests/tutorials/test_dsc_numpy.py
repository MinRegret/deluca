"""Check the single-sensor lesson against the library's two-stage implementation."""

import numpy as np
import pytest

from deluca.agents import DRC, DSC
from deluca.core import jacobian
from tests.tutorials import definitions


NOTEBOOK = "agents/double_spectral_control.ipynb"


def test_gradient_through_past_actions():
    ns = definitions(NOTEBOOK)
    rng = np.random.default_rng(17)
    M, features, response = rng.normal(size=(3, 16))
    natural = .7

    def loss(weights):
        return (natural + response @ weights)**2 + (features @ weights)**2

    gradient = ns["loss_gradient"](M, features, natural, response)
    np.testing.assert_allclose(gradient, jacobian(loss, M), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("replay", [None, 3])
def test_noisy_output_feedback(replay):
    ns = definitions(NOTEBOOK)
    A = np.array([[.8, .1], [.1, .8]])
    B = np.array([[.2], [.8]])
    C = np.array([[.8, -.3]])
    rng = np.random.default_rng(30)
    W, V = rng.normal(size=(100, 2)), .2 * rng.normal(size=(100, 1))
    if replay is None:
        agent = DSC(A, B, C, m=12, h=3)
        bank = ns["double_filters"]()
    else:
        agent = DRC(A, B, C, m=25, h=replay)
        agent.M = np.zeros_like(agent.M)
        bank = np.eye(25)

    x, uncontrolled = np.zeros(2), np.zeros(2)
    expected = []
    for w, v in zip(W, V):
        y = C @ x + v
        u = agent(y)
        natural = C @ uncontrolled + v
        expected.append([y @ y + u @ u, y[0], natural[0], u[0]])
        x = A @ x + B @ u + w
        uncontrolled = A @ uncontrolled + w

    records, weights = ns["rollout"](A, B, C, W, V, bank, replay)
    np.testing.assert_allclose(records, np.array(expected).T, rtol=4e-6, atol=4e-6)
    np.testing.assert_allclose(weights, agent.M.ravel(), rtol=3e-6, atol=3e-6)
