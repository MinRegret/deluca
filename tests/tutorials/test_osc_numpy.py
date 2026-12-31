"""Compare the standalone OSC notebook with DeLuca's autodifferentiated policies."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import GPC, OSC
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
    np.testing.assert_allclose(gradient, jax.grad(loss)(M), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("replay", [None, 3])
def test_actions_costs_and_weights(replay):
    ns = definitions(NOTEBOOK)
    A = jnp.array([[.8, .1], [.1, .8]])
    B = jnp.array([[.2], [.8]])
    K = jnp.array([[.1, .25]])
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

    def step(carry, w):
        policy, x = carry
        u = policy(x)
        return (policy, A @ x + B @ u + w), (x @ x + u @ u, u[0])

    (final, _), (costs, actions) = jax.lax.scan(step, (agent, jnp.zeros(2)), jnp.asarray(W))
    actual = ns["rollout"](np.asarray(A), np.asarray(B), W, filters, np.asarray(K), replay)
    for result, expected in zip(actual, (costs, actions, final.M.ravel())):
        np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)
