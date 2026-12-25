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
"""Finite-horizon full-state H-infinity control."""

from numbers import Integral

import jax.numpy as jnp
import numpy as np

from deluca.agents.core import Agent


class Hinf(Agent):
    """Minimize sum x'Qx + u'Ru - gamma^2 w'w against additive disturbances.

    The terminal value is zero. K and W use u = -Kx and w = Wx respectively.
    If gamma is omitted, search for a feasible attenuation by bisection.
    """

    def __init__(self, A, B, T, Q=None, R=None, gamma=None):
        self.Q = np.eye(B.shape[0]) if Q is None else Q
        self.R = np.eye(B.shape[1]) if R is None else R
        self.requested_gamma = gamma
        self.train(A, B, T)

    def train(self, A, B, T):
        self.K, self.W, self.gamma = _solve(A, B, self.Q, self.R, T, self.requested_gamma)
        self.A, self.B, self.T = A, B, T
        self.t = 0

    def __call__(self, state):
        if isinstance(self.t, Integral) and self.t >= len(self.K):
            raise IndexError("Hinf horizon exhausted")
        action = -self.K[self.t] @ state
        self.t += 1
        return action


def _solve(A, B, Q, R, T, gamma=None, gamma_range=(0.1, 10.8)):
    A, B, Q, R = (np.asarray(v, dtype=float) for v in (A, B, Q, R))
    n, m = B.shape
    if T < 1 or int(T) != T:
        raise ValueError("T must be a positive integer")
    if not np.allclose(Q, Q.T) or np.linalg.eigvalsh(Q).min() < -1e-12:
        raise ValueError("Q must be positive semidefinite")
    if not np.allclose(R, R.T) or np.linalg.eigvalsh(R).min() <= 0:
        raise ValueError("R must be positive definite")
    T = int(T)

    def backward(bound):
        # Eliminate w before minimizing in u. Strict concavity in w is
        # required at every stage, even if the Riccati inverse would exist.
        P = np.zeros((n, n))
        K = np.empty((T, m, n))
        W = np.empty((T, n, n))
        for t in reversed(range(T)):
            D = bound**2 * np.eye(n) - P
            if np.linalg.eigvalsh(D).min() <= 0:
                return None
            response = np.linalg.solve(D, P)
            S = P + P @ response
            K[t] = np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
            F = A - B @ K[t]
            W[t] = response @ F
            P = Q + K[t].T @ R @ K[t] + F.T @ S @ F
            P = (P + P.T) / 2
            if not np.isfinite(P).all():
                return None
        return K, W

    if gamma is not None:
        bound = float(gamma)
        result = backward(bound) if 0 < bound < np.inf else None
        if result is None:
            raise ValueError("Infeasible gamma for this horizon")
    else:
        low, bound = map(float, gamma_range)
        if not 0 <= low < bound < np.inf:
            raise ValueError("Expected 0 <= gamma_low < gamma_high < infinity")
        # The historical upper endpoint is only an initial guess. Never
        # return the partially computed gains of an infeasible trial.
        result = backward(bound)
        for _ in range(64):
            if result is not None:
                break
            low, bound = bound, bound * 2
            result = backward(bound)
        if result is None:
            raise ValueError("Could not bracket a feasible gamma")
        while bound - low > 0.01:
            middle = (low + bound) / 2
            if middle in (low, bound):
                break
            candidate = backward(middle)
            if candidate is None:
                low = middle
            else:
                bound, result = middle, candidate
    return jnp.asarray(result[0]), jnp.asarray(result[1]), bound


def solve_hinf(A, B, Q, R, T, gamma_range=(0.1, 10.8), *, gamma=None):
    """Return controller and worst-case disturbance gains for each stage."""
    return _solve(A, B, Q, R, T, gamma, gamma_range)[:2]


def is_psd(P, gamma):
    """Legacy predicate for the strict feasibility condition P < gamma² I."""
    return jnp.all(jnp.linalg.eigvalsh(P) < gamma**2)
