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
"""Disturbance-response control (Simchowitz, Singh and Hazan, 2020)."""
from numbers import Real
from typing import Callable

import jax
import jax.numpy as jnp

from deluca.agents.core import Agent
from deluca.utils import Random

def quad_loss(x: jnp.ndarray, u: jnp.ndarray) -> Real:
    """
    Quadratic loss.

    Args:
        x (jnp.ndarray):
        u (jnp.ndarray):

    Returns:
        Real
    """
    return jnp.sum(x.T @ x + u.T @ u)


class DRC(Agent):
    def __init__(
        self,
        A: jnp.ndarray,
        B: jnp.ndarray,
        C: jnp.ndarray = None,
        K: jnp.ndarray = None,
        cost_fn: Callable[[jnp.ndarray, jnp.ndarray], Real] = None,
        m: int = 10,
        h: int = 50,
        lr_scale: Real = 0.03,
        decay: bool = True,
        RM: int = 1000,
        seed: int = 0
    ) -> None:
        """
        Use m nature observations per action and h transitions per surrogate.
        The optional feedback gain adds -K y to the learned response. RM
        bounds the Frobenius norm of the stacked response matrices.
        """
        if m < 1 or h < 1 or RM <= 0:
            raise ValueError("m, h and RM must be positive")
        cost_fn = cost_fn or quad_loss
        n, d = B.shape
        self.C = jnp.eye(n) if C is None else C
        p = self.C.shape[0]
        self.K = K if K is not None else jnp.zeros((d, p))
        self.t = 0
        self.random = Random(seed)
        initial = lr_scale * jax.random.normal(self.random.generate_key(), (m, d, p))
        self.M = initial * (RM / jnp.maximum(RM, jnp.linalg.norm(initial)))

        # z is the exact contribution of all past controls to the state.
        # Only the counterfactual loss truncates the impulse response.
        self.z = jnp.zeros((n, 1))
        self.y_nat = jnp.zeros((m + h, p, 1))  # newest first
        self.us = jnp.zeros((h, d, 1))
        closed_loop = A - B @ self.K @ self.C

        def markov(power, _):
            return closed_loop @ power, self.C @ power

        _, self.G = jax.lax.scan(markov, jnp.asarray(B, dtype=closed_loop.dtype), None, h)

        def loss(M, G, y_nat, gain):
            # Algorithm 1 of Improper Learning for Non-Stochastic Control.
            # Differentiate through the past h actions under *this* M.
            windows = jnp.arange(h + 1)[:, None] + jnp.arange(m)
            responses = jnp.einsum("mai,tmij->taj", M, y_nat[windows])
            inputs = responses[1:] - gain @ y_nat[1 : h + 1]
            y = y_nat[0] + jnp.sum(G @ inputs, axis=0)
            return cost_fn(y, responses[0] - gain @ y)

        # Retain the historical four-argument call. Realized actions only
        # enter via z, never as constants in the counterfactual rollout.
        gradient = jax.jit(jax.grad(loss))
        self.policy_loss = lambda M, G, y_nat, us: loss(M, G, y_nat, self.K)
        self.grad = lambda M, G, y_nat, us: gradient(M, G, y_nat, self.K)

    def __call__(self, obs):
        self.update_noise(obs)
        action = self.get_action(obs)
        self.update_params(obs, action)
        return action

    def get_action(self, obs):
        obs = jnp.asarray(obs)
        history = self.y_nat[: self.M.shape[0]]
        u = -self.K @ obs.reshape(-1, 1) + jnp.sum(self.M @ history, axis=0)
        return u.ravel() if obs.ndim == 1 else u

    def update(self, obs, u):
        self.update_noise(obs)
        self.update_params(obs, u)

    def update_noise(self, obs):
        y_nat = jnp.asarray(obs).reshape(-1, 1) - self.C @ self.z
        self.y_nat = jnp.roll(self.y_nat, 1, axis=0).at[0].set(y_nat)

    def update_params(self, obs, u):
        delta_M = self.grad(self.M, self.G, self.y_nat, self.us)
        lr = self.lr_scale / jnp.where(self.decay, self.t + 1, 1)
        M = self.M - lr * delta_M
        self.M = M * (self.RM / jnp.maximum(self.RM, jnp.linalg.norm(M)))
        u = jnp.asarray(u).reshape(-1, 1)
        self.z = self.A @ self.z + self.B @ u
        self.us = jnp.roll(self.us, 1, axis=0).at[0].set(u)
        self.t += 1
