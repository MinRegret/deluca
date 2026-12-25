"""Regression tests for controller updates and the CPU test environment."""

import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import Adaptive, BPC, DRC, Deep, GPC
from deluca.envs import Acrobot


@pytest.mark.parametrize("cls", [GPC, BPC])
def test_disturbance_uses_previous_action(cls):
    A, B = jnp.eye(2) * 0.5, jnp.ones((2, 1))
    agent = cls(A, B, K=jnp.array([[0.2, 0.3]]))
    x = jnp.array([[2.0], [1.0]])
    extra = (0.0,) if cls is BPC else ()
    action = agent(x, *extra)
    disturbance = jnp.array([[0.125], [-0.25]])
    next_state = A @ x + B @ action + disturbance
    agent(next_state, *extra)
    np.testing.assert_allclose(agent.noise_history[-1], disturbance, atol=1e-6)
    np.testing.assert_allclose(agent.noise_history[-2], x)
    assert agent.t == 2


@pytest.mark.parametrize("H, HH", [(1, 3), (3, 1), (3, 2)])
def test_gpc_rollout_matches_direct_simulation(H, HH):
    A, B, K = jnp.array([[0.5]]), jnp.array([[2.0]]), jnp.array([[0.1]])
    agent = GPC(A, B, K=K, H=H, HH=HH)
    noise = jnp.arange(1.0, H + HH + 1).reshape(-1, 1, 1)
    M = jnp.arange(1.0, H + 1).reshape(-1, 1, 1) / 10
    x = 0.0
    for i in range(HH + 1):
        u = -0.1 * x + sum(M[k, 0, 0] * noise[i + k, 0, 0] for k in range(H))
        if i < HH:
            x = 0.5 * x + 2 * u + noise[i + H, 0, 0]
    np.testing.assert_allclose(agent.policy_loss(M, noise), x**2 + u**2, rtol=1e-5)


def test_adaptive_updates_initial_and_new_experts_through_horizon():
    A, B = jnp.eye(1) * 0.5, jnp.eye(1)
    agent = Adaptive(4, GPC, A, B, expert_density=2)
    x = jnp.ones((1, 1))
    for _ in range(4):
        action = agent(x, A, B)
        x = A @ x + B @ action
    assert set(agent.learners) == {0, 2}
    assert agent.learners[0].t == 4
    assert agent.learners[2].t == 2
    np.testing.assert_allclose(agent.w[-1], 0, atol=1e-6)
    np.testing.assert_allclose(agent.learners[2].noise_history[-2:], 0, atol=1e-6)


def test_drc_constant_learning_rate():
    agent = DRC(jnp.eye(1), jnp.eye(1), h=2, m=2, lr_scale=0.025, decay=False)
    x = jnp.ones((1, 1))
    before = agent.M
    agent.update_noise(x)
    gradient = agent.grad(before, agent.G, agent.y_nat, agent.us)
    agent.update_params(x, agent.get_action(x))
    np.testing.assert_allclose(agent.M, before - 0.025 * gradient, atol=1e-7)


def test_deep_discounted_returns():
    agent = Deep(1, jnp.arange(2), gamma=0.5, learning_rate=0.1)
    x = jnp.ones(1)
    for reward in (1.0, -2.0):
        agent(x)
        agent.feed(reward)
    # The first return is 1 + 0.5 * (-2) = 0. Only the second step contributes.
    expected = agent.W - 0.2 * agent.episode_grads[1]
    agent.update()
    np.testing.assert_allclose(agent.W, expected, atol=1e-6)
    assert agent.current_episode_length == 0


def test_acrobot_zero_torque_equilibrium():
    env = Acrobot()
    state = jnp.zeros(4)
    np.testing.assert_allclose(env.dynamics(state, 0.0), state, atol=1e-6)


@pytest.mark.parametrize("cls", [GPC, BPC])
def test_first_available_disturbance_enters_action_once(cls):
    matrix = jnp.ones((1, 1))
    agent = cls(matrix, matrix, K=jnp.zeros_like(matrix), H=1)
    agent.M = jnp.ones((1, 1, 1))
    x = 3 * matrix
    np.testing.assert_allclose(agent.get_action(x), x)
    np.testing.assert_allclose(agent.noise_history, 0)
    agent.update(x, x, *(() if cls is GPC else (0.0,)))
    np.testing.assert_allclose(agent.get_action(x + x), 0, atol=1e-6)


def test_adaptive_rollout_carries_simulated_noise_and_preserves_agent():
    matrix = jnp.ones((1, 1))
    agent = Adaptive(4, GPC, matrix, matrix, expert_density=2, HH=2, life_lower_bound=1)
    controller = GPC(matrix, matrix, K=jnp.zeros_like(matrix), H=1)
    controller.M = jnp.ones((1, 1, 1))
    w = jnp.array([[[2.0]], [[3.0]]])
    # States 1 -> 4 -> 9, with actions 1, 2 and 3 respectively.
    loss = agent.policy_loss(controller, matrix, matrix, matrix, w)
    np.testing.assert_allclose(loss, 9**2 + 3**2)
    np.testing.assert_allclose(controller.noise_history, 0)
    for _ in range(4):
        assert jnp.isfinite(agent(matrix, matrix, matrix)).all()
