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
from typing import Callable, Optional

import numpy as np

from deluca.agents._steps import step_size
from deluca.agents._gpc import quad_loss, stage_gradient
from deluca.agents.core import Agent
from deluca.utils import Random


class DRC(Agent):
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray = None,
        K: np.ndarray = None,
        cost_fn: Callable[[np.ndarray, np.ndarray], Real] = None,
        m: int = 10,
        h: int = 50,
        lr_scale: Real = 0.01,
        decay: Optional[bool] = None,
        RM: Real = 1.0,
        seed: int = 0
    ) -> None:
        """
        Learn an additive correction v to the baseline u = -K y + v.

        Supply a gain K that stabilizes F = A - B K C. With K omitted, the
        plant itself should be stable. The correction uses the last m outputs
        of the baseline-only system, reconstructed from the observed outputs
        and applied inputs. Only the counterfactual loss truncates the impulse
        response to h transitions. See Simchowitz et al. (2020), Appendix G.2,
        specialized to static output feedback.

        With K=0 this is the Gradient Response Controller of Chapter 15,
        Algorithm 9, with m coefficients including the current observation.
        Set decay=False and h >= T-1 for constant steps and full replay.

        By default AdaGrad-Norm uses lr_scale as its multiplier. Set decay=True
        for lr_scale / (t + 1) or False for a constant step. As before, lr_scale
        also sets the random initialization scale. RM bounds the stacked
        Frobenius norm.
        """
        if m < 1 or h < 1 or RM <= 0:
            raise ValueError("m, h and RM must be positive")
        self.cost_fn = cost_fn or quad_loss
        n, d = B.shape
        self.C = np.eye(n) if C is None else C
        p = self.C.shape[0]
        self.K = K if K is not None else np.zeros((d, p))
        self.t = 0
        self.random = Random(seed)
        initial = lr_scale * self.random.rng.normal(size=(m, d, p))
        self.M = initial * (RM / np.maximum(RM, np.linalg.norm(initial)))
        self.grad_sq = np.zeros((), dtype=self.M.dtype)

        # z = actual state minus the state under baseline feedback alone.
        self.z = np.zeros((n, 1))
        self.y_nat = np.zeros((m + h, p, 1))  # newest first
        self.us = np.zeros((h, d, 1))
        self.closed_loop = A - B @ self.K @ self.C

        self.G = np.empty((h, p, d))
        power = B
        for i in range(h):
            self.G[i] = self.C @ power
            power = self.closed_loop @ power

    def _replay(self, M, G, y_nat):
        # Each row contains one window of m natural observations, newest first.
        windows = np.lib.stride_tricks.sliding_window_view(y_nat[:, :, 0], len(M), axis=0)
        corrections = np.einsum("map,tpm->ta", M, windows)
        y = y_nat[0] + np.einsum("tpa,ta->p", G, corrections[1:])[:, None]
        return y, corrections[0, :, None] - self.K @ y, windows

    def policy_loss(self, M, G, y_nat, us):
        """Only reconstructed observations enter the loss. Keep us for compatibility."""
        y, u, _ = self._replay(M, G, y_nat)
        return self.cost_fn(y, u)

    def grad(self, M, G, y_nat, us):
        y, u, windows = self._replay(M, G, y_nat)
        dy, du = stage_gradient(self.cost_fn, y, u)
        # The immediate correction changes u directly. Older ones change
        # the observation through C (A - B K C)^i B and thus also change u.
        previous = np.einsum("tpa,p->ta", G, (dy - self.K.T @ du).ravel())
        return np.einsum("ta,tpm->map", np.vstack((du.T, previous)), windows)

    def __call__(self, obs):
        self.update_noise(obs)
        action = self.get_action(obs)
        self.update_params(obs, action)
        return action

    def get_action(self, obs):
        """Read the action after update_noise(obs). Call agent(obs) for a full round."""
        obs = np.asarray(obs)
        history = self.y_nat[: self.M.shape[0]]
        u = -self.K @ obs.reshape(-1, 1) + np.sum(self.M @ history, axis=0)
        return u.ravel() if obs.ndim == 1 else u

    def update(self, obs, u):
        """Record a whole round when the applied input is given externally."""
        self.update_noise(obs)
        self.update_params(obs, u)

    def update_noise(self, obs):
        y_nat = np.asarray(obs).reshape(-1, 1) - self.C @ self.z
        self.y_nat = np.concatenate((y_nat[None], self.y_nat[:-1]))

    def update_params(self, obs, u):
        delta_M = self.grad(self.M, self.G, self.y_nat, self.us)
        lr, self.grad_sq = step_size(delta_M, self.grad_sq, self.lr_scale, self.decay, self.t)
        M = self.M - lr * delta_M
        self.M = M * (self.RM / np.maximum(self.RM, np.linalg.norm(M)))
        u = np.asarray(u).reshape(-1, 1)
        # Recover the actual additive input, even for externally supplied u.
        v = u + self.K @ np.asarray(obs).reshape(-1, 1)
        self.z = self.closed_loop @ self.z + self.B @ v
        self.us = np.concatenate((u[None], self.us[:-1]))
        self.t += 1
