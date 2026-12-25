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
import gym
import jax
import jax.numpy as jnp
import numpy as np

from deluca.envs.classic._rendering import render_frame
from deluca.envs.core import Env
from deluca.utils import Random


@jax.jit
def angle_normalize(x):
    return ((x + jnp.pi) % (2 * jnp.pi)) - jnp.pi


def default_reward_fn(x, u):
    return -(jnp.sum(angle_normalize(x[0]) ** 2 + 0.1 * x[1] ** 2 + 0.001 * (u ** 2)))


class Pendulum(Env):
    max_speed = 8.0
    max_torque = 2.0  # gym 2.
    high = np.array([np.inf, max_speed], dtype=np.float32)

    action_space = gym.spaces.Box(low=-max_torque, high=max_torque, shape=(1,), dtype=np.float32)
    observation_space = gym.spaces.Box(low=-high, high=high, dtype=np.float32)

    def __init__(self, reward_fn=None, seed=0, horizon=50):
        self.reward_fn = reward_fn or default_reward_fn
        self.dt = 0.05
        self.viewer = None

        self.state_size = 2
        self.action_size = 1
        self.action_dim = 1

        self.H = horizon

        self.n, self.m = 2, 1
        self.angle_normalize = angle_normalize
        self.nsamples = 0

        self.random = Random(seed)

        self.reset()

        def _dynamics(state, action):
            action = jnp.asarray(action).reshape(())
            th, thdot = state
            g = 10.0
            m = 1.0
            ell = 1.0
            dt = self.dt

            # Apply torque and speed limits before integrating the angle.
            action = jnp.clip(action, -self.max_torque, self.max_torque)

            newthdot = (
                thdot + (-3 * g / (2 * ell) * jnp.sin(th + jnp.pi) + 3.0 / (m * ell ** 2) * action) * dt
            )
            newthdot = jnp.clip(newthdot, -self.max_speed, self.max_speed)
            newth = th + newthdot * dt

            return jnp.reshape(jnp.array([newth, newthdot]), (2,))

        @jax.jit
        def c(x, u):
            return -jnp.sum(self.reward_fn(x, u))

        self.c_ux = jax.jit(jax.jacfwd(jax.grad(c, 1), 0))
        self.dynamics = _dynamics
        self.f, self.f_x, self.f_u = (
                _dynamics,
                jax.jacfwd(_dynamics, argnums=0),
                jax.jacfwd(_dynamics, argnums=1),
            )
        self.c, self.c_x, self.c_u, self.c_xx, self.c_uu = (
                c,
                jax.grad(c, argnums=0),
                jax.grad(c, argnums=1),
                jax.hessian(c, argnums=0),
                jax.hessian(c, argnums=1),
            )

        for name in ("f_x", "f_u", "c_x", "c_u", "c_xx", "c_uu"):
            setattr(self, name, jax.jit(getattr(self, name)))

    def step(self, action):
        self.nsamples += 1
        return super().step(action)

    def reset(self):
        th = jax.random.uniform(self.random.generate_key(), minval=-jnp.pi, maxval=jnp.pi)
        thdot = jax.random.uniform(self.random.generate_key(), minval=-1.0, maxval=1.0)

        self.state = jnp.array([th, thdot])

        return self.state

    def render(self, mode="human"):
        def draw(ax, state):
            angle = state[0]
            ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
            ax.plot([0, -np.sin(angle)], [0, np.cos(angle)], color="indianred",
                    lw=20, solid_capstyle="round")
            ax.plot(0, 0, "o", color="black")

        return render_frame(self, mode, (500, 500), draw)
