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
"""Adaptive control with a growing set of experts."""
from numbers import Real
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from deluca.agents._gpc import GPC, _action, quad_loss
from deluca.agents.core import Agent


def lifetime(x, lower_bound):
    if x <= 0:
        raise ValueError("Expert index must be positive")
    length = 4
    while x % 2 == 0:
        length *= 2
        x //= 2
    return max(lower_bound, length + 1)


class Adaptive(Agent):
    """DeLuca's deterministic highest-weight expert variant.

    Experts share observed disturbances and are evaluated by truncated
    rollouts. Each update uses losses relative to the best live expert.
    The randomized sampling guarantee of MARC does not apply.
    """

    def __init__(
        self,
        T: int,
        base_controller,
        A: jnp.ndarray,
        B: jnp.ndarray,
        cost_fn: Callable[[jnp.ndarray, jnp.ndarray], Real] = None,
        HH: int = 10,
        eta: Real = 0.5,
        eps: Real = 1e-6,
        inf: Real = 1e6,
        life_lower_bound: int = 100,
        expert_density: int = 64,
    ) -> None:
        if min(T, HH, expert_density) < 1 or not 0 < eps <= inf:
            raise ValueError("Invalid horizon, expert density or weight bounds")
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("eta must be finite and nonnegative")
        self.n, self.m = B.shape
        self.cost_fn = cost_fn = cost_fn or quad_loss
        self.t = 0
        self.x, self.u = jnp.zeros((self.n, 1)), jnp.zeros((self.m, 1))
        self.w = jnp.zeros((HH, self.n, 1))
        self.weights = np.zeros(T)
        self.weights[0] = 1.0
        self.alive = np.zeros(T, dtype=bool)
        self.alive[0] = True
        self.tod = np.full(T, T)
        # Keep each expert at least until its successor has been initialized.
        self.tod[0] = max(life_lower_bound, expert_density)
        for i in range(expert_density, T, expert_density):
            self.tod[i] = i + max(expert_density, lifetime(i, life_lower_bound))
        self.learners = {0: base_controller(A, B, cost_fn=cost_fn)}

        @jax.jit
        def gpc_loss(K, M, history, A, B, x, w):
            # Passing arrays explicitly lets all experts reuse the same
            # compiled scan without freezing their changing parameters.
            def advance(carry, disturbance):
                state, history = carry
                action = _action(K, M, state, history)
                state = A @ state + B @ action + disturbance
                history = jnp.roll(history, -1, axis=0).at[-1].set(disturbance)
                return (state, history), None

            (state, history), _ = jax.lax.scan(advance, (x, history), w)
            return cost_fn(state, _action(K, M, state, history))

        def policy_loss(controller, A, B, x, w):
            if isinstance(controller, GPC):
                history = controller._next_history(x)
                return gpc_loss(controller.K, controller.M, history, A, B, x, w)

            def evolve(x, disturbance):
                return A @ x + B @ controller.get_action(x) + disturbance, None

            final_state, _ = jax.lax.scan(evolve, x, w)
            return cost_fn(final_state, controller.get_action(final_state))

        self.policy_loss = policy_loss

    def _updated_weights(self, weights, losses):
        """Multiplicative weights on the live experts, before births and deaths."""
        if not np.isfinite(losses).all():
            raise FloatingPointError("Nonfinite Adaptive expert loss")
        # One factor is always 1, even if every loss is large. Normalize
        # before flooring so an expert starting at eps can take the lead.
        updated = weights * np.exp(-self.eta * (losses - losses.min()))
        return np.clip(updated / updated.max(), self.eps, self.inf)

    def __call__(self, x, A, B):
        if self.t >= self.T:
            raise IndexError("Adaptive horizon exhausted")
        x = jnp.asarray(x)
        column = x.reshape(-1, 1)
        disturbance = column - self.A @ self.x - self.B @ self.u
        self.w = jnp.roll(self.w, -1, axis=0).at[-1].set(disturbance)
        self.u = self.learners[np.argmax(self.weights)].get_action(column)

        live = list(self.learners)
        losses = np.array([
            float(self.policy_loss(self.learners[i], A, B, column, self.w)) for i in live
        ])
        self.weights[live] = self._updated_weights(self.weights[live], losses)
        for learner in self.learners.values():
            learner.update(column, u=self.u)
            if isinstance(learner, GPC):
                # On the next arrival this is the transition that generated x.
                learner.A, learner.B = A, B

        self.t += 1
        if self.t < self.T:
            if self.t % self.expert_density == 0:
                self.alive[self.t] = True
                self.weights[self.t] = self.eps
                learner = self.base_controller(A, B, cost_fn=self.cost_fn)
                if isinstance(learner, GPC):
                    learner.state, learner.action = column, self.u
                else:
                    learner.x = column
                self.learners[self.t] = learner

            for i in np.flatnonzero(self.alive & (self.tod == self.t)):
                self.alive[i] = False
                del self.learners[i]
                self.weights[i] = 0

        # The leading expert may just have expired.
        self.weights /= min(1, np.max(self.weights))
        self.x, self.A, self.B = column, A, B
        return self.u.ravel() if x.ndim == 1 else self.u
