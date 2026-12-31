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
"""Gradient perturbation control with exact linear replay derivatives."""
from functools import partial
from numbers import Real
from typing import Callable, Optional

import numpy as np

from deluca.agents._lqr import LQR
from deluca.agents._steps import step_size
from deluca.agents.core import Agent
from deluca.core import jacobian


def quad_loss(x: np.ndarray, u: np.ndarray, Q=None, R=None) -> Real:
    """Weighted stage cost with identity defaults for both terms."""
    Qx = x if Q is None else Q @ x
    Ru = u if R is None else R @ u
    return np.sum(x * Qx) + np.sum(u * Ru)


def stage_gradient(cost, x, u):
    """Differentiate a scalar stage cost with respect to its two arguments."""
    if cost is quad_loss:
        return 2 * x, 2 * u
    if isinstance(cost, partial) and cost.func is quad_loss:
        Q, R = cost.keywords.get("Q"), cost.keywords.get("R")
        dx = 2 * x if Q is None else (Q + np.transpose(Q)) @ x
        du = 2 * u if R is None else (R + np.transpose(R)) @ u
        return dx, du
    # Only the stage cost needs numerical differentiation for a smooth
    # custom callback. The dynamics and policy derivatives remain exact.
    dx = jacobian(lambda z: np.asarray(cost(z, u)).reshape(()), x)
    du = jacobian(lambda v: np.asarray(cost(x, v)).reshape(()), u)
    return dx, du


def _corrections(M, history):
    """Pair every replay slot with its H disturbances, oldest first."""
    windows = np.lib.stride_tricks.sliding_window_view(history[..., 0], len(M), axis=0)
    windows = windows.swapaxes(1, 2)  # (round, lag, state)
    return windows, np.einsum("han,thn->ta", M, windows)


def _action(K, M, state, history):
    return -K @ state + np.sum(M @ history[-M.shape[0] :], axis=0)


class GPC(Agent):
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray = None,
        R: np.ndarray = None,
        K: np.ndarray = None,
        start_time: int = 0,
        cost_fn: Callable[[np.ndarray, np.ndarray], Real] = None,
        H: int = 3,
        HH: int = 2,
        lr_scale: Optional[Real] = None,
        decay: Optional[bool] = None,
        radius: Real = None,
    ) -> None:
        """
        Learn a disturbance-action correction to a baseline controller.

        Args:
            A (np.ndarray): system dynamics
            B (np.ndarray): system dynamics
            Q (np.ndarray): cost matrices (i.e. cost = x^TQx + u^TRu)
            R (np.ndarray): cost matrices (i.e. cost = x^TQx + u^TRu)
            K (np.ndarray): Starting policy (optional). Defaults to LQR gain.
            start_time (int): initial round counter for inverse-time decay.
            cost_fn: stage cost, defaulting to the quadratic cost with Q and R.
            H (positive int): history of the controller
            HH (nonnegative int): history of the system
            lr_scale: AdaGrad-Norm multiplier (0.03), or the initial step
                for either legacy schedule (0.005).
            decay: None uses AdaGrad-Norm. True uses lr_scale / (t + 1)
                and False uses a constant step. Both can require retuning
                when the disturbance or cost scale changes.
            radius (Real): optional Frobenius norm bound for M.
        """

        if H < 1 or HH < 0 or (radius is not None and radius <= 0):
            raise ValueError("Require H >= 1, HH >= 0, and positive radius")
        self.cost_fn = cost_fn or partial(quad_loss, Q=Q, R=R)

        d_state, d_action = B.shape  # State & Action Dimensions

        self.A, self.B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)

        if start_time < 0:
            raise ValueError("start_time must be nonnegative")
        self.t = start_time  # Time counter for the learning rate

        self.H, self.HH = H, HH

        if lr_scale is None:
            lr_scale = 0.03 if decay is None else 0.005
        self.lr_scale, self.decay = lr_scale, decay

        # Model Parameters
        # initial linear policy and perturbation contributions
        self.K = np.asarray(K, dtype=float) if K is not None else LQR(self.A, self.B, Q, R).K

        self.M = np.zeros((H, d_action, d_state))
        self.grad_sq = np.zeros((), dtype=self.M.dtype)

        # Past H + HH noises ordered increasing in time
        self.noise_history = np.zeros((H + HH, d_state, 1))

        # past state and past action
        self.state, self.action = np.zeros((d_state, 1)), np.zeros((d_action, 1))

        self._closed_loop = None

    def last_h_noises(self):
        return self.noise_history[-self.H:]

    def _replay(self, M, w):
        """Replay HH transitions starting at zero, then compute today's action."""
        F = self.A - self.B @ self.K
        if not np.array_equal(F, self._closed_loop):
            # The first correction propagates for HH - 1 more steps, the
            # last for zero. Adaptive may change the plant between rounds.
            self._closed_loop = F
            self._powers = np.empty((self.HH, *F.shape))
            power = np.eye(len(F))
            for slot in self._powers[::-1]:
                slot[:] = power
                power = F @ power

        w = np.asarray(w).reshape(self.H + self.HH, len(F), 1)
        windows, corrections = _corrections(M, w)
        drives = w[self.H:, :, 0] + corrections[:-1] @ self.B.T
        x = np.einsum("tij,tj->i", self._powers, drives)
        u = corrections[-1] - self.K @ x
        return x[:, None], u[:, None], windows

    def policy_loss(self, M, w):
        x, u, _ = self._replay(M, w)
        return self.cost_fn(x, u)

    def grad(self, M, w):
        """Apply the chain rule through the closed-loop replay."""
        x, u, windows = self._replay(M, w)
        dx, du = stage_gradient(self.cost_fn, x, u)
        # The final action depends on x through -K x. A correction j steps
        # earlier influences x through F^(j-1) B.
        adjoint = dx - self.K.T @ du
        earlier = (self._powers.transpose(0, 2, 1) @ adjoint)[..., 0] @ self.B
        derivatives = np.vstack((earlier, du.T))
        return np.einsum("ta,thn->han", derivatives, windows)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        """
        Description: Return the action based on current state and internal parameters.

        Args:
            state (np.ndarray): current state

        Returns:
           np.ndarray: action to take
        """

        action = self.get_action(state)
        self.update(state, action)
        return action

    def update(self, state, u):
        self.noise_history = self._next_history(state)
        delta_M = self.grad(self.M, self.noise_history)
        lr, self.grad_sq = step_size(delta_M, self.grad_sq, self.lr_scale, self.decay, self.t)
        self.M = self.M - lr * delta_M
        if self.radius is not None:
            self.M *= self.radius / np.maximum(self.radius, np.linalg.norm(self.M))
        self.state = np.array(state, dtype=float).reshape(-1, 1)
        self.action = np.array(u, dtype=float).reshape(-1, 1)
        self.t += 1

    def _next_history(self, state):
        """Include the disturbance observed on arrival, without mutating the agent."""
        noise = np.asarray(state).reshape(-1, 1) - self.A @ self.state - self.B @ self.action
        return np.concatenate((self.noise_history[1:], noise[None]))

    def get_action(self, state):
        """Choose the current action without advancing the controller."""
        return self._action_from_history(state, self._next_history(state))

    def _action_from_history(self, state, history):
        state = np.asarray(state)
        u = _action(self.K, self.M, state.reshape(-1, 1), history)
        return u.ravel() if state.ndim == 1 else u
