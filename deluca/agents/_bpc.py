# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""deluca.agents._bpc"""
from numbers import Real

import jax
import jax.numpy as jnp

from deluca.agents._lqr import LQR
from deluca.agents.core import Agent


def generate_uniform(shape, norm=1.0, key=None):
    """A single isotropic direction, scaled to the specified norm."""
    if key is None:
        # Preserve the standalone helper's NumPy random-state behavior.
        import numpy as np

        v = np.random.normal(size=shape)
        return norm * v / np.linalg.norm(v)
    v = jax.random.normal(key, shape)
    return norm * v / jnp.linalg.norm(v)


@jax.jit
def _advance(t, cost, center, directions, gradients, key, lr, decay, radius, delta, start_time=0):
    """Algorithm 2 of Gradu, Hallman and Hazan (2020), after playing round t."""
    H = directions.shape[0]
    estimate = center.size / delta * jnp.asarray(cost).reshape(()) * directions.sum(axis=0)
    gradients = jnp.roll(gradients, -1, axis=0).at[-1].set(jnp.where(t >= H, estimate, 0))
    rate = lr / jnp.where(decay, (start_time + t + 1) ** 0.75, 1)
    center = center - rate * gradients[0]  # g_{t-H+1}
    limit = radius - delta
    center *= limit / jnp.maximum(limit, jnp.linalg.norm(center))
    key, sample = jax.random.split(key)
    direction = generate_uniform(center.shape, key=sample)
    directions = jnp.roll(directions, -1, axis=0).at[-1].set(direction)
    return center, directions, gradients, key


class BPC(Agent):
    """Bandit perturbation controller with a Frobenius ball constraint.

    Call agent(x_t, cost_{t-1}), passing a dummy zero on the first round.
    Alternatively use get_action(x_t), followed by update(x_t, u_t, cost_t).
    """

    def __init__(
        self,
        A: jnp.ndarray,
        B: jnp.ndarray,
        Q: jnp.ndarray = None,
        R: jnp.ndarray = None,
        K: jnp.ndarray = None,
        start_time: int = 0,
        H: int = 5,
        lr_scale: Real = 0.005,
        decay: bool = False,
        delta: Real = 0.01,
        radius: Real = 1.0,
        seed: int = 0,
    ) -> None:
        if H < 1 or not 0 < delta < radius:
            raise ValueError("Require H >= 1 and 0 < delta < radius")
        if start_time < 0:
            raise ValueError("start_time must be nonnegative")
        self.d_state, self.d_action = B.shape
        self.t = 0
        self.K = K if K is not None else LQR(A, B, Q, R).K
        self.center = jnp.zeros((H, self.d_action, self.d_state))
        self.key, sample = jax.random.split(jax.random.PRNGKey(seed))
        self.eps = jnp.zeros((H,) + self.center.shape)
        self.gradients = jnp.zeros_like(self.eps)
        self.eps = self.eps.at[-1].set(generate_uniform(self.center.shape, key=sample))
        self.M = self.center + delta * self.eps[-1]
        self.noise_history = jnp.zeros((H, self.d_state, 1))
        self.state = jnp.zeros((self.d_state, 1))
        self.action = jnp.zeros((self.d_action, 1))

    def __call__(self, state, cost):
        self._observe(self.t - 1, cost)
        action = self.get_action(state)
        self._record(state, action)
        return action

    def _observe(self, t, cost):
        current = self.center, self.eps, self.gradients, self.key
        updated = _advance(t, cost, *current, self.lr_scale, self.decay, self.radius, self.delta, self.start_time)
        self.center, self.eps, self.gradients, self.key = (
            jnp.where(t >= 0, new, old) for new, old in zip(updated, current)
        )
        self.M = jnp.where(t >= 0, self.center + self.delta * self.eps[-1], self.M)

    def _record(self, state, action):
        self.noise_history = self._next_history(state)
        self.state = jnp.asarray(state).reshape(-1, 1)
        self.action = jnp.asarray(action).reshape(-1, 1)
        self.t += 1

    def update(self, state, action, cost):
        self._observe(self.t, cost)
        self._record(state, action)

    def _next_history(self, state):
        noise = jnp.asarray(state).reshape(-1, 1) - self.A @ self.state - self.B @ self.action
        return jnp.roll(self.noise_history, -1, axis=0).at[-1].set(noise)

    def get_action(self, state):
        return self._action_from_history(state, self._next_history(state))

    def _action_from_history(self, state, history):
        state = jnp.asarray(state)
        u = -self.K @ state.reshape(-1, 1) + jnp.sum(self.M @ history, axis=0)
        return u.ravel() if state.ndim == 1 else u
