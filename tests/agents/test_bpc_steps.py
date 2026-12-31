"""Step sizes in the presence of delayed bandit feedback."""

import numpy as np
import pytest

from deluca.agents import BPC


A = np.array([[.8, .5], [0., .8]])
B = np.array([[0.], [.8]])


@pytest.mark.parametrize("decay, scale", [(None, .01), (True, .005), (False, .005)])
def test_step_uses_only_estimates_due_by_this_round(decay, scale):
    H, delta, start = 3, .1, 7
    policy = BPC(A, B, H=H, delta=delta, decay=decay, start_time=start)
    center = np.zeros_like(policy.center)
    directions, estimates = [], {}
    grad_sq = 0.
    for t, cost in enumerate([2., 3., 1., 0., .2, .3, 5., .5, .1, 0.]):
        directions.append(policy.eps[-1].copy())
        if t >= H:
            estimates[t] = center.size / delta * cost * sum(directions[-H:])
        g = estimates.get(t - H + 1, np.zeros_like(center))
        if decay is None:
            grad_sq += (g**2).sum()
            rate = scale / np.sqrt(max(grad_sq, 1e-16))
        else:
            rate = scale / (start + t + 1)**.75 if decay else scale
        center -= rate * g
        center *= .9 / max(.9, np.linalg.norm(center))
        policy.update(np.ones(2), np.zeros(1), cost)
        np.testing.assert_allclose(policy.grad_sq, grad_sq, rtol=1e-6)
        np.testing.assert_allclose(policy.center, center, atol=2e-7)


def test_previous_cost_and_immediate_feedback_match_with_projection():
    def policy():
        return BPC(A, B, H=2, lr_scale=.2, delta=.01, radius=.08)

    delayed, immediate = policy(), policy()
    previous = 0.
    projected = False
    for x in np.random.default_rng(7).normal(size=(20, 2)):
        u = delayed(x, previous)
        np.testing.assert_allclose(u, immediate.get_action(x), atol=1e-7)
        np.testing.assert_allclose(delayed.grad_sq, immediate.grad_sq)
        np.testing.assert_allclose(delayed.center, immediate.center)
        previous = x @ x + u @ u
        immediate.update(x, u, previous)
        projected |= np.isclose(np.linalg.norm(immediate.center), .07)
        assert np.linalg.norm(immediate.M) <= .080001
    assert projected


def test_scaled_disturbances_and_exploration_without_learning():
    def run(w, scale):
        agent = BPC(A, B, lr_scale=scale)
        x = np.zeros(2)
        actions, centers, policies = [], [], []
        for disturbance in w:
            u = agent.get_action(x)
            agent.update(x, u, x @ x + u @ u)
            actions.append(u)
            centers.append(agent.center.copy())
            policies.append(agent.M.copy())
            x = A @ x + B @ u + disturbance
        return np.array(actions), np.array(centers), np.array(policies)

    noise = np.random.default_rng(0).normal(size=(50, 2))
    actions, centers, policies = run(noise, None)
    scaled_actions, scaled_centers, _ = run(10 * noise, None)
    np.testing.assert_allclose(scaled_actions / 10, actions, atol=1e-6)
    np.testing.assert_allclose(scaled_centers, centers, atol=1e-6)
    _, frozen, exploration = run(noise, 0.)
    np.testing.assert_array_equal(frozen, 0)
    np.testing.assert_allclose(exploration, policies - centers, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(exploration.reshape(50, -1), axis=1), .01,
                               atol=1e-7)
