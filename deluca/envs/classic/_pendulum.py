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
import numpy as np

from deluca.core import hessian, jacobian
from deluca.envs.classic._rendering import render_frame
from deluca.envs.core import Env
from deluca.utils import Random


def angle_normalize(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi


def default_reward_fn(x, u):
    return -(np.sum(angle_normalize(x[0]) ** 2 + 0.1 * x[1] ** 2 + 0.001 * (u ** 2)))


class Pendulum(Env):
    max_speed = 8.0
    max_torque = 2.0  # gym 2.
    high = np.array([np.inf, max_speed], dtype=np.float64)

    action_space = gym.spaces.Box(low=-max_torque, high=max_torque, shape=(1,), dtype=np.float64)
    observation_space = gym.spaces.Box(low=-high, high=high, dtype=np.float64)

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
            action = np.asarray(action).reshape(())
            th, thdot = state
            g = 10.0
            m = 1.0
            ell = 1.0
            dt = self.dt

            # Apply torque and speed limits before integrating the angle.
            action = np.clip(action, -self.max_torque, self.max_torque)

            newthdot = (
                thdot + (-3 * g / (2 * ell) * np.sin(th + np.pi) + 3.0 / (m * ell ** 2) * action) * dt
            )
            newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)
            newth = th + newthdot * dt

            return np.reshape(np.array([newth, newthdot]), (2,))

        def c(x, u):
            return -np.sum(self.reward_fn(x, u))

        self.f = self.dynamics = _dynamics
        self.f_x = lambda x, u: jacobian(lambda z: _dynamics(z, u), x)
        self.f_u = lambda x, u: jacobian(lambda v: _dynamics(x, v), u)
        self.c = c
        if self.reward_fn is default_reward_fn:
            self.c_x = lambda x, u: np.array([2 * angle_normalize(x[0]), 0.2 * x[1]])
            self.c_u = lambda x, u: 0.002 * np.asarray(u)
            self.c_xx = lambda x, u: np.diag([2.0, 0.2])
            self.c_uu = lambda x, u: 0.002 * np.ones(np.shape(u) * 2)
            self.c_ux = lambda x, u: np.zeros(np.shape(u) + np.shape(x))
        else:
            self.c_x = lambda x, u: jacobian(lambda z: c(z, u), x)
            self.c_u = lambda x, u: jacobian(lambda v: c(x, v), u)
            self.c_xx = lambda x, u: hessian(lambda z: c(z, u), x)
            self.c_uu = lambda x, u: hessian(lambda v: c(x, v), u)
            self.c_ux = lambda x, u: self.hessian(c, x, u)[1][0]

    def step(self, action):
        self.nsamples += 1
        return super().step(action)

    def reset(self):
        th = self.random.rng.uniform(-np.pi, np.pi)
        thdot = self.random.rng.uniform(-1.0, 1.0)
        self.state = np.array([th, thdot])

        return self.state

    def render(self, mode="human"):
        def draw(ax, state):
            angle = state[0]
            ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
            ax.plot([0, -np.sin(angle)], [0, np.cos(angle)], color="indianred",
                    lw=20, solid_capstyle="round")
            ax.plot(0, 0, "o", color="black")

        return render_frame(self, mode, (500, 500), draw)
