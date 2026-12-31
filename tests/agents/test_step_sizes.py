"""Check controller step sizes against gradients known in closed form."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import DRC, GPC


def linear_agent(cls, **kwargs):
    # A = B = K = 0 and one memory slot give u = M x. For cost u, g = x.
    A, B = jnp.zeros((2, 2)), jnp.zeros((2, 1))
    memory = dict(H=1, HH=1) if cls is GPC else dict(m=1, h=1)
    agent = cls(A, B, K=B.T, cost_fn=lambda x, u: u.sum(), **memory, **kwargs)
    agent.M = jnp.zeros_like(agent.M)
    return agent


@pytest.mark.parametrize("cls, scale", [(GPC, 0.03), (DRC, 0.01)])
def test_adagrad_norm_and_projection(cls, scale):
    radius = 1.1 * scale
    agent = linear_agent(cls, **({"radius": radius} if cls is GPC else {"RM": radius}))
    agent(jnp.zeros(2))
    np.testing.assert_array_equal(agent.M, 0)

    # The cumulative norms are 5 and 13. Neither update hits the boundary.
    agent(jnp.array([3., 4.]))
    expected = -scale * np.array([3., 4.]) / 5
    np.testing.assert_allclose(agent.M.ravel(), expected, atol=1e-8)
    agent(jnp.array([0., -12.]))
    expected += scale * np.array([0., 12.]) / 13
    np.testing.assert_allclose(agent.M.ravel(), expected, atol=1e-8)

    agent(jnp.array([12., 0.]))
    expected -= scale * np.array([12., 0.]) / np.hypot(13, 12)
    expected *= radius / np.linalg.norm(expected)
    np.testing.assert_allclose(agent.M.ravel(), expected, atol=1e-8)


@pytest.mark.parametrize("cls, scale", [(GPC, 0.005), (DRC, 0.01)])
@pytest.mark.parametrize("decay", [True, False])
def test_legacy_step_sizes(cls, scale, decay):
    start = 3 if cls is GPC else 0
    kwargs = {"start_time": start} if cls is GPC else {}
    agent = linear_agent(cls, decay=decay, **kwargs)
    agent(jnp.array([1., 0.]))
    agent(jnp.array([0., 1.]))
    steps = scale / (start + np.array([1., 2.])) if decay else np.full(2, scale)
    np.testing.assert_allclose(agent.M.ravel(), -steps, atol=1e-8)


@pytest.mark.parametrize("cls", [GPC, DRC])
def test_default_policy_invariant_to_noise_scale(cls):
    A = jnp.array([[.8, .5], [0., .8]])
    B = jnp.array([[0.], [.8]])

    def step(carry, w):
        agent, x = carry
        u = agent(x)
        return (agent, A @ x + B @ u + w), agent.M

    def rollout(noise):
        return jax.lax.scan(step, (cls(A, B), jnp.zeros(2)), noise)[1]

    noise = jnp.asarray(np.random.default_rng(0).normal(size=(50, 2)))
    base, scaled = jax.vmap(rollout)(jnp.stack([noise, 10 * noise]))
    assert np.isfinite(scaled).all()
    np.testing.assert_allclose(scaled, base, atol=1e-6)
