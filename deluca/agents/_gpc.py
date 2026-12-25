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
"""deluca.agents._gpc"""
from functools import partial
from numbers import Real
from typing import Callable

import jax
import jax.numpy as jnp

from deluca.agents._lqr import LQR
from deluca.agents.core import Agent


def quad_loss(x: jnp.ndarray, u: jnp.ndarray, Q=None, R=None) -> Real:
    """Weighted stage cost with identity defaults for both terms."""
    Qx = x if Q is None else Q @ x
    Ru = u if R is None else R @ u
    return jnp.sum(x * Qx) + jnp.sum(u * Ru)


def _action(K, M, state, history):
    return -K @ state + jnp.sum(M @ history[-M.shape[0] :], axis=0)


class GPC(Agent):
    def __init__(
        self,
        A: jnp.ndarray,
        B: jnp.ndarray,
        Q: jnp.ndarray = None,
        R: jnp.ndarray = None,
        K: jnp.ndarray = None,
        start_time: int = 0,
        cost_fn: Callable[[jnp.ndarray, jnp.ndarray], Real] = None,
        H: int = 3,
        HH: int = 2,
        lr_scale: Real = 0.005,
        decay: bool = True,
        radius: Real = None,
    ) -> None:
        """
        Description: Initialize the dynamics of the model.

        Args:
            A (jnp.ndarray): system dynamics
            B (jnp.ndarray): system dynamics
            Q (jnp.ndarray): cost matrices (i.e. cost = x^TQx + u^TRu)
            R (jnp.ndarray): cost matrices (i.e. cost = x^TQx + u^TRu)
            K (jnp.ndarray): Starting policy (optional). Defaults to LQR gain.
            start_time (int):
            cost_fn (Callable[[jnp.ndarray, jnp.ndarray], Real]):
            H (postive int): history of the controller
            HH (positive int): history of the system
            lr_scale (Real):
            radius (Real): optional Frobenius norm bound for M.
            decay (Real):
        """

        if H < 1 or HH < 0 or (radius is not None and radius <= 0):
            raise ValueError("Require H >= 1, HH >= 0, and positive radius")
        cost_fn = cost_fn or partial(quad_loss, Q=Q, R=R)

        d_state, d_action = B.shape  # State & Action Dimensions

        self.A, self.B = A, B  # System Dynamics

        if start_time < 0:
            raise ValueError("start_time must be nonnegative")
        self.t = start_time  # Time counter for the learning rate

        self.H, self.HH = H, HH

        self.lr_scale, self.decay = lr_scale, decay

        # Model Parameters
        # initial linear policy and perturbation contributions
        self.K = K if K is not None else LQR(self.A, self.B, Q, R).K

        self.M = jnp.zeros((H, d_action, d_state))

        # Past H + HH noises ordered increasing in time
        self.noise_history = jnp.zeros((H + HH, d_state, 1))

        # past state and past action
        self.state, self.action = jnp.zeros((d_state, 1)), jnp.zeros((d_action, 1))

        def last_h_noises():
            """Get noise history"""
            return jax.lax.dynamic_slice_in_dim(self.noise_history, -H, H)

        self.last_h_noises = last_h_noises

        def policy_loss(M, w, A, B, K):
            """Surrogate cost function"""

            def action(state, h):
                """Action function"""
                return _action(K, M, state, jax.lax.dynamic_slice_in_dim(w, h, H))

            def evolve(state, h):
                """Evolve function"""
                return A @ state + B @ action(state, h) + w[h + H], None

            final_state, _ = jax.lax.scan(evolve, jnp.zeros_like(w[0]), jnp.arange(HH))
            return cost_fn(final_state, action(final_state, HH))

        gradient = jax.jit(jax.grad(policy_loss))
        self.policy_loss = lambda M, w: policy_loss(M, w, self.A, self.B, self.K)
        self.grad = lambda M, w: gradient(M, w, self.A, self.B, self.K)

    def __call__(self, state: jnp.ndarray) -> jnp.ndarray:
        """
        Description: Return the action based on current state and internal parameters.

        Args:
            state (jnp.ndarray): current state

        Returns:
           jnp.ndarray: action to take
        """

        action = self.get_action(state)
        self.update(state, action)
        return action

    def update(self, state, u):
        self.noise_history = self._next_history(state)
        delta_M = self.grad(self.M, self.noise_history)
        lr = self.lr_scale / jnp.where(self.decay, self.t + 1, 1)
        self.M -= lr * delta_M
        if self.radius is not None:
            self.M *= self.radius / jnp.maximum(self.radius, jnp.linalg.norm(self.M))
        self.state = jnp.asarray(state).reshape(-1, 1)
        self.action = jnp.asarray(u).reshape(-1, 1)
        self.t += 1

    def _next_history(self, state):
        """Include the disturbance observed on arrival, without mutating the agent."""
        noise = jnp.asarray(state).reshape(-1, 1) - self.A @ self.state - self.B @ self.action
        return jnp.roll(self.noise_history, -1, axis=0).at[-1].set(noise)

    def get_action(self, state):
        """Choose the current action without advancing the controller."""
        return self._action_from_history(state, self._next_history(state))

    def _action_from_history(self, state, history):
        state = jnp.asarray(state)
        u = _action(self.K, self.M, state.reshape(-1, 1), history)
        return u.ravel() if state.ndim == 1 else u
