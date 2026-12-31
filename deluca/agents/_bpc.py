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
from typing import Optional

import numpy as np

from deluca.agents._lqr import LQR
from deluca.agents._steps import step_size
from deluca.agents.core import Agent


def generate_uniform(shape, norm=1.0, key=None):
    """A single isotropic direction, scaled to the specified norm."""
    rng = np.random if key is None else np.random.default_rng(key)
    v = rng.normal(size=shape)
    return norm * v / np.linalg.norm(v)


class BPC(Agent):
    """Bandit perturbation controller with a Frobenius ball constraint.

    Call agent(x_t, cost_{t-1}), passing a dummy zero on the first round.
    Alternatively use get_action(x_t), followed by update(x_t, u_t, cost_t).

    The default uses AdaGrad-Norm with multiplier lr_scale=0.01 on the
    delayed bandit estimates. Set decay=False for a constant step or
    decay=True for lr_scale / (start_time + t + 1)**0.75. Both legacy
    schedules default to lr_scale=0.005. Set lr_scale=0 to keep exploring
    around the initial gain without learning a correction.
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray = None,
        R: np.ndarray = None,
        K: np.ndarray = None,
        start_time: int = 0,
        H: int = 5,
        lr_scale: Optional[Real] = None,
        decay: Optional[bool] = None,
        delta: Real = 0.01,
        radius: Real = 1.0,
        seed: int = 0,
    ) -> None:
        if H < 1 or not 0 < delta < radius:
            raise ValueError("Require H >= 1 and 0 < delta < radius")
        if start_time < 0:
            raise ValueError("start_time must be nonnegative")
        if lr_scale is None:
            lr_scale = 0.01 if decay is None else 0.005
        self.lr_scale = lr_scale
        self.d_state, self.d_action = B.shape
        self.t = 0
        self.K = K if K is not None else LQR(A, B, Q, R).K
        self.center = np.zeros((H, self.d_action, self.d_state))
        self.grad_sq = np.zeros((), dtype=self.center.dtype)
        self.key = np.random.default_rng(seed)
        self.eps = np.zeros((H,) + self.center.shape)
        self.gradients = np.zeros_like(self.eps)
        self.eps[-1] = generate_uniform(self.center.shape, key=self.key)
        self.M = self.center + delta * self.eps[-1]
        self.noise_history = np.zeros((H, self.d_state, 1))
        self.state = np.zeros((self.d_state, 1))
        self.action = np.zeros((self.d_action, 1))

    def __call__(self, state, cost):
        self._observe(self.t - 1, cost)
        action = self.get_action(state)
        self._record(state, action)
        return action

    def _observe(self, t, cost):
        if t < 0:
            return
        # Delayed bandit feedback. Normalize the estimate leaving the queue.
        H = self.H
        self.gradients = np.roll(self.gradients, -1, axis=0)
        self.gradients[-1] = 0
        if t >= H:
            estimate = self.center.size / self.delta * np.asarray(cost).item()
            self.gradients[-1] = estimate * self.eps.sum(axis=0)
        gradient = self.gradients[0]
        if self.decay is None:
            rate, self.grad_sq = step_size(gradient, self.grad_sq, self.lr_scale, None, t)
        else:
            rate = self.lr_scale / ((self.start_time + t + 1)**.75 if self.decay else 1)
        center = self.center - rate * gradient
        limit = self.radius - self.delta
        self.center = center * (limit / max(limit, np.linalg.norm(center)))
        self.eps = np.roll(self.eps, -1, axis=0)
        self.eps[-1] = generate_uniform(center.shape, key=self.key)
        self.M = self.center + self.delta * self.eps[-1]

    def _record(self, state, action):
        self.noise_history = self._next_history(state)
        self.state = np.asarray(state).reshape(-1, 1)
        self.action = np.asarray(action).reshape(-1, 1)
        self.t += 1

    def update(self, state, action, cost):
        self._observe(self.t, cost)
        self._record(state, action)

    def _next_history(self, state):
        noise = np.asarray(state).reshape(-1, 1) - self.A @ self.state - self.B @ self.action
        return np.concatenate((self.noise_history[1:], noise[None]))

    def get_action(self, state):
        return self._action_from_history(state, self._next_history(state))

    def _action_from_history(self, state, history):
        state = np.asarray(state)
        u = -self.K @ state.reshape(-1, 1) + np.sum(self.M @ history, axis=0)
        return u.ravel() if state.ndim == 1 else u
