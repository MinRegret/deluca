"""Reusing a NumPy buffer must not rewrite an earlier control round."""

import numpy as np
import pytest

from deluca.agents import Adaptive, BPC, Deep, GPC, ILQR, PID, Zero
from deluca.agents._ilqr import rollout


@pytest.mark.parametrize("rc", [0., .5])
def test_pid_derivative_with_reused_error(rc):
    fresh, reused = (PID((0, 0, 1), RC=rc, dt=1.) for _ in range(2))
    error = np.zeros(1)
    for value in [1., 3., 2., -1.]:
        error[:] = value
        np.testing.assert_array_equal(reused(error), fresh(error.copy()))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("overwrite", ["state", "action"])
def test_bpc_preserves_previous_transition(split, overwrite):
    A, B = np.array([[.6]]), np.array([[.3]])
    fresh, reused = (BPC(A, B, H=2, seed=11) for _ in range(2))
    buffer = np.zeros(1)
    for t, value in enumerate([2., 1., -1., 3., .5, 0.]):
        buffer[:] = value
        x = buffer if overwrite == "state" else buffer.copy()
        if split:
            expected = fresh.get_action(x)
            u = reused.get_action(x)
            fresh.update(x.copy(), expected, t + 1)
            reused.update(x, u, t + 1)
        else:
            expected = fresh(x.copy(), t)
            u = reused(x, t)
        np.testing.assert_array_equal(u, expected)
        np.testing.assert_array_equal(reused.noise_history, fresh.noise_history)
        if overwrite == "action":
            u[:] = 0.


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
def test_adaptive_preserves_switches_and_expert_history(shape):
    A, B, x = np.array([[.6]]), np.array([[.3]]), np.zeros(shape)
    fresh = Adaptive(4, GPC, A.copy(), B.copy(), expert_density=1, HH=2)
    reused = Adaptive(4, GPC, A, B, expert_density=1, HH=2)
    for a, b, state in [(.6, .3, 2.), (.9, .3, 1.), (.9, .5, -1.), (.5, .4, 3.)]:
        A[:], B[:], x[:] = a, b, state
        expected = fresh(x.copy(), A.copy(), B.copy())
        u = reused(x, A, B)
        np.testing.assert_array_equal(u, expected)
        u[:] = 0.
        np.testing.assert_array_equal(reused.u, fresh.u)
        np.testing.assert_array_equal(reused.w, fresh.w)
        for i, learner in fresh.learners.items():
            other = reused.learners[i]
            np.testing.assert_array_equal(other.action, learner.action)
            np.testing.assert_array_equal(other.noise_history, learner.noise_history)


def test_deep_preserves_state_until_reward_arrives():
    fresh, reused = (Deep(2, [0, 1], seed=17) for _ in range(2))
    x = np.array([1., -1.])
    assert fresh(x.copy()) == reused(x)
    x[:] = 0.
    fresh.feed(1.)
    reused.feed(1.)
    np.testing.assert_array_equal(reused.episode_grads[0], fresh.episode_grads[0])


class InPlaceIntegrator:
    H = 3

    def reset(self):
        self.state = np.zeros(1)
        return self.state

    def step(self, u):
        self.state += u
        return self.state, 0.

    def c(self, x, u):
        return x.item() ** 2


@pytest.mark.parametrize("initial", [None, np.array([2.])])
def test_ilqr_saves_each_state_before_the_simulator_reuses_it(initial):
    env = InPlaceIntegrator()
    start = 0. if initial is None else initial.item()
    controls = np.ones((3, 1))
    states, actions, cost = rollout(env, controls, initial_state=initial)
    controls[:] = 0.
    env.state[:] = -1.
    expected = start + np.arange(4)
    np.testing.assert_array_equal(np.ravel(states), expected)
    np.testing.assert_array_equal(np.ravel(actions), np.ones(3))
    assert cost == np.sum(expected[:-1] ** 2)
    if initial is not None:
        assert initial.item() == start


def test_ilqr_replay_is_independent_of_returned_actions():
    agent = ILQR()
    agent.U = np.array([[2.], [3.]])
    agent(None)[:] = 9.
    agent.reset()
    np.testing.assert_array_equal(agent(None), [2.])


def test_zero_returns_independent_actions():
    agent = Zero((1,))
    agent(None)[:] = 7.
    np.testing.assert_array_equal(agent(None), [0.])
