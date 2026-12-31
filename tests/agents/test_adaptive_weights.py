"""Numerical checks for the live expert pool in Adaptive."""

import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import Adaptive, GPC


def test_common_loss_shifts_preserve_relative_weights():
    policy = Adaptive(3, GPC, jnp.eye(1), jnp.eye(1))
    weights = np.array([1., .5, .1])
    losses = np.array([4., 1., 3.])
    expected = weights * np.exp(-policy.eta * losses)
    expected /= expected.max()
    for offset in (0., 1e6, -1e6):
        updated = policy._updated_weights(weights, losses + offset)
        np.testing.assert_allclose(updated, expected)


def test_floor_weight_expert_can_take_the_lead():
    A, B, x = jnp.eye(1) / 2, jnp.eye(1), jnp.zeros((1, 1))
    policy = Adaptive(6, GPC, A, B, expert_density=2, life_lower_bound=4)
    for _ in range(2):
        policy(x, A, B)
    assert policy.weights[2] == policy.eps
    # Make the new expert's action distinguishable from the incumbent's.
    policy.learners[2].get_action = lambda x: jnp.ones_like(x)
    policy.policy_loss = lambda learner, *_: 1e6 + 100 * (learner is policy.learners[0])
    np.testing.assert_array_equal(policy(x, A, B), 0)
    np.testing.assert_array_equal(policy.weights, [policy.eps, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(policy(x, A, B), 1)
    assert set(policy.learners) == {2, 4}
    np.testing.assert_array_equal(policy.weights, [0, 0, 1, 0, policy.eps, 0])


def test_invalid_weight_update_inputs():
    one = jnp.eye(1)
    with pytest.raises(ValueError, match="eta"):
        Adaptive(1, GPC, one, one, eta=-.5)
    policy = Adaptive(1, GPC, one, one)
    with pytest.raises(FloatingPointError, match="expert loss"):
        policy._updated_weights(np.ones(1), np.array([np.nan]))
