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
"""Iterative LQR with a zero terminal cost and forward line search."""
import time
from numbers import Integral

import numpy as np

from deluca.agents.core import Agent


def iLQR_loop(env, U_initial, T, log=None):
    """Fit a trajectory using at most T trial rollouts after initialization."""
    X, U, c = rollout(env, U_initial)
    k, K = None, None
    attempts = 0
    while attempts < T:
        F, C = f_at_x(env, X, U)
        k, K = LQR(F, C)
        for alpha in 0.5 ** np.arange(10):
            if attempts >= T:
                break
            attempts += 1
            XC, UC, trial = rollout(env, U, k, K, X, alpha, initial_state=X[0])
            if log is not None:
                log.append((attempts, float(min(c, trial)), getattr(env, "nsamples", None)))
            if trial < c:
                X, U, c = XC, UC, trial
                break
        else:
            break
    return X, U, k, K, c


def LQR(F, C):
    """Backward pass. Optional fifth cost derivative is d²c/(du dx)."""
    H, d = len(C), C[0][0].shape[0]
    K, k = [None] * H, [None] * H
    V_x, V_xx = np.zeros(d), np.zeros((d, d))
    for h in reversed(range(H)):
        f_x, f_u = (np.asarray(v, dtype=float) for v in F[h])
        c_x, c_u, c_xx, c_uu, *mixed = (np.asarray(v, dtype=float) for v in C[h])
        Q_x = c_x + f_x.T @ V_x
        Q_u = c_u + f_u.T @ V_x
        Q_xx = c_xx + f_x.T @ V_xx @ f_x
        Q_ux = f_u.T @ V_xx @ f_x + (mixed[0] if mixed else 0)
        Q_uu = c_uu + f_u.T @ V_xx @ f_u
        Q_uu = (Q_uu + Q_uu.T) / 2

        # Regularize flat / indefinite control curvature. Keep the full
        # value update because cancellation requires an unregularized solve.
        floor = 1e-8 * max(1.0, np.linalg.norm(Q_uu))
        damping = max(0.0, floor - np.linalg.eigvalsh(Q_uu).min())
        gains = -np.linalg.solve(
            Q_uu + damping * np.eye(len(Q_uu)), np.column_stack((Q_u, Q_ux))
        )
        k[h], K[h] = gains[:, 0], gains[:, 1:]
        V_x = Q_x + Q_ux.T @ k[h] + K[h].T @ (Q_u + Q_uu @ k[h])
        V_xx = Q_xx + Q_ux.T @ K[h] + K[h].T @ (Q_ux + Q_uu @ K[h])
        V_xx = (V_xx + V_xx.T) / 2
    return np.asarray(k), np.asarray(K)


def rollout(
    env, U_old, k=None, K=None, X_old=None, alpha=1.0, render=False, initial_state=None
):
    X, U = [None] * (env.H + 1), [None] * env.H
    cost = 0.0
    # A randomized reset must not change the objective during line search.
    if initial_state is None:
        X[0] = np.copy(env.reset())
    else:
        X[0] = np.copy(initial_state)
        env.reset()
        env.state = X[0].copy()
    stage_cost = getattr(env, "c", None)
    for h in range(env.H):
        if k is None:
            U[h] = np.copy(U_old[h])
        else:
            U[h] = U_old[h] + alpha * k[h] + K[h] @ (X[h] - X_old[h])
        # Differentiate and evaluate the same c(x_t, u_t). The simulator
        # may report a reward or a post-transition metric instead.
        next_state, reported, *_ = env.step(U[h])
        X[h + 1] = np.copy(next_state)
        cost += stage_cost(X[h], U[h]) if stage_cost is not None else reported
        if render:
            env.render()
            time.sleep(0.01)
    return X, U, cost


def f_at_x(env, X, U):
    F, C = [], []
    for x, u in zip(X, U):
        F.append((env.f_x(x, u), env.f_u(x, u)))
        cost = (env.c_x(x, u), env.c_u(x, u), env.c_xx(x, u), env.c_uu(x, u))
        if hasattr(env, "c_ux"):
            cost += (env.c_ux(x, u),)
        C.append(cost)
    return F, C


class ILQRInner:
    def __init__(self, env):
        self.env = env

    def train(self, T):
        self.log = []
        U = np.zeros((self.env.H, self.env.action_dim))
        _, U, _, _, _ = iLQR_loop(self.env, U, T, self.log)
        return U


class ILQR(Agent):
    """Optimize in simulation, then replay the nominal action sequence."""

    def __init__(self):
        self.reset()

    def train(self, sim, train_steps):
        self.U = np.asarray(ILQRInner(sim).train(train_steps))
        self.reset()

    def reset(self):
        self.t = 0

    def __call__(self, state):
        if not hasattr(self, "U"):
            raise RuntimeError("Train ILQR before requesting actions")
        if isinstance(self.t, Integral) and self.t >= len(self.U):
            raise IndexError("ILQR horizon exhausted. Call reset() to replay.")
        action = self.U[self.t].copy()
        self.t += 1
        return action
