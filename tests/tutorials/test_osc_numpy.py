"""Compare the standalone OSC notebook with DeLuca's control policies."""

import numpy as np
import pytest

from deluca.agents import GPC, OSC
from deluca.core import jacobian
from tests.tutorials import definitions


NOTEBOOK = "agents/online_spectral_control.ipynb"


def test_cost_gradient():
    ns = definitions(NOTEBOOK)
    rng = np.random.default_rng(10)
    M, phi = rng.normal(size=(2, 8))
    z, k = rng.normal(size=(2, 2))
    S = rng.normal(size=(2, 8))

    def loss(weights):
        y = z + S @ weights
        v = phi @ weights - k @ y
        return y @ y + v**2

    gradient = ns["cost_gradient"](M, phi, z, S, k)
    np.testing.assert_allclose(gradient, jacobian(loss, M), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("replay", [None, 3])
def test_actions_costs_and_weights(replay):
    ns = definitions(NOTEBOOK)
    A = np.array([[.8, .1], [.1, .8]])
    B = np.array([[.2], [.8]])
    K = np.array([[.1, .25]])
    W = np.random.default_rng(7).normal(size=(100, 2))
    m = 8
    if replay is None:
        agent = OSC(A, B, K=K, m=m, h=4, gamma=.2)
        filters = ns["spectral_filters"](m, 4, gamma=.2)
        np.testing.assert_allclose(filters, agent.filters, atol=1e-7)
    else:
        # Small HH makes an off-by-one error in the truncated replay visible.
        agent = GPC(A, B, K=K, H=m, HH=replay, radius=1.)
        filters = np.eye(m)[::-1]

    x = np.zeros(2)
    costs, actions = [], []
    for w in W:
        u = agent(x)
        costs.append(x @ x + u @ u)
        actions.append(u[0])
        x = A @ x + B @ u + w

    actual = ns["rollout"](A, B, W, filters, K, replay)
    for result, expected in zip(actual, (costs, actions, agent.M.ravel()), strict=True):
        np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)
