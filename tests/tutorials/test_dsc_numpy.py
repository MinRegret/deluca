"""Check the single-sensor lesson against the library's two-stage implementation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import DRC, DSC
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
    np.testing.assert_allclose(gradient, jax.grad(loss)(M), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("replay", [None, 3])
def test_noisy_output_feedback(replay):
    ns = definitions(NOTEBOOK)
    A = jnp.array([[.8, .1], [.1, .8]])
    B = jnp.array([[.2], [.8]])
    C = jnp.array([[.8, -.3]])
    rng = np.random.default_rng(30)
    W, V = rng.normal(size=(100, 2)), .2 * rng.normal(size=(100, 1))
    if replay is None:
        agent = DSC(A, B, C, m=12, h=3)
        bank = ns["double_filters"]()
    else:
        agent = DRC(A, B, C, m=25, h=replay)
        agent.M = jnp.zeros_like(agent.M)
        bank = np.eye(25)

    def step(carry, noise):
        policy, x, uncontrolled = carry
        w, v = noise
        y = C @ x + v
        u = policy(y)
        natural = C @ uncontrolled + v
        record = jnp.stack([y @ y + u @ u, y[0], natural[0], u[0]])
        return (policy, A @ x + B @ u + w, A @ uncontrolled + w), record

    initial = agent, jnp.zeros(2), jnp.zeros(2)
    (final, _, _), expected = jax.lax.scan(step, initial, (jnp.asarray(W), jnp.asarray(V)))
    records, weights = ns["rollout"](
        np.asarray(A), np.asarray(B), np.asarray(C), W, V, bank, replay
    )
    np.testing.assert_allclose(records, expected.T, rtol=4e-6, atol=4e-6)
    np.testing.assert_allclose(weights, final.M.ravel(), rtol=3e-6, atol=3e-6)
