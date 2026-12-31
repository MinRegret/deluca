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
"""
@author: Olivier Sigaud
A merge between two sources:
* Adaptation of the MountainCar Environment from the "FAReinforcement" library
of Jose Antonio Martin H. (version 1.0), adapted by  'Tom Schaul, tom@idsia.ch'
and then modified by Arnaud de Broissia
* the OpenAI/gym MountainCar environment
itself from
http://incompleteideas.net/sutton/MountainCar/MountainCar1.cp
permalink: https://perma.cc/6Z2N-PFWC
"""
import math

import numpy as np
from gym import spaces

from deluca.core import jacobian
from deluca.envs.classic._rendering import render_frame
from deluca.envs.core import Env
from deluca.utils import Random


class MountainCar(Env):
    def __init__(self, goal_velocity=0, seed=0, horizon=50):
        self.min_action = -1.0
        self.max_action = 1.0
        self.min_position = -1.2
        self.max_position = 0.6
        self.max_speed = 0.07
        self.goal_position = 0.45  # was 0.5 in gym, 0.45 in Arnaud de Broissia's version
        self.goal_velocity = goal_velocity
        self.power = 0.0015
        self.H = horizon
        self.action_dim = 1
        self.random = Random(seed)

        self.low_state = np.array([self.min_position, -self.max_speed], dtype=np.float64)
        self.high_state = np.array([self.max_position, self.max_speed], dtype=np.float64)

        self.action_space = spaces.Box(
            low=self.min_action, high=self.max_action, shape=(1,), dtype=np.float64
        )
        self.observation_space = spaces.Box(
            low=self.low_state, high=self.high_state, dtype=np.float64
        )
        self.nsamples = 0
        self.viewer = None

        def _dynamics(state, action):
            action = np.asarray(action).reshape(())
            position = state[0]
            velocity = state[1]

            force = np.minimum(np.maximum(action, self.min_action), self.max_action)

            velocity += force * self.power - 0.0025 * np.cos(3 * position)
            velocity = np.clip(velocity, -self.max_speed, self.max_speed)

            position += velocity
            position = np.clip(position, self.min_position, self.max_position)
            reset_velocity = (position == self.min_position) & (velocity < 0)
            velocity = np.where(reset_velocity, 0.0, velocity)
            return np.reshape(np.array([position, velocity]), (2,))

        def c(x, u):
            # The goal bonus belongs to the transition that reaches the goal.
            position, velocity = _dynamics(x, u)
            done = (position >= self.goal_position) & (velocity >= self.goal_velocity)
            return -100.0 * done + 0.1 * np.sum(np.square(u))

        self.reward_fn = lambda x, u: -c(x, u)
        self.f = self.dynamics = _dynamics
        self.f_x = lambda x, u: jacobian(lambda z: _dynamics(z, u), x)
        self.f_u = lambda x, u: jacobian(lambda v: _dynamics(x, v), u)

        # The discrete goal bonus is locally constant away from the threshold.
        self.c = c
        self.c_x = lambda x, u: np.zeros_like(x)
        self.c_u = lambda x, u: 0.2 * np.asarray(u)
        self.c_xx = lambda x, u: np.zeros((2, 2))
        self.c_uu = lambda x, u: 0.2 * np.ones(np.shape(u) * 2)

        self.reset()

    def step(self, action):
        reward = self.reward_fn(self.state, action)
        self.state = self.dynamics(self.state, action)
        self.nsamples += 1
        done = (self.state[0] >= self.goal_position) & (self.state[1] >= self.goal_velocity)
        return self.state, reward, done, {}

    def reset(self):
        self.state = np.array([self.random.rng.uniform(-0.6, -0.4), 0.0])
        return self.state

    def _height(self, xs):
        return np.sin(3 * xs) * 0.45 + 0.55

    def render(self, mode="human"):
        def draw(ax, state):
            from matplotlib.patches import Circle, Rectangle
            from matplotlib.transforms import Affine2D

            xs = np.linspace(self.min_position, self.max_position, 200)
            ax.set(xlim=(self.min_position, self.max_position), ylim=(0, 1.2))
            ax.plot(xs, self._height(xs), color="slategray", lw=2)
            goal = self.goal_position
            top = float(self._height(goal)) + 0.15
            ax.plot([goal, goal], [top - 0.15, top], color="black")
            ax.fill([goal, goal + 0.08, goal], [top, top - 0.02, top - 0.04], color="gold")

            x = state[0]
            angle = math.atan(1.35 * math.cos(3 * x))
            pose = Affine2D().rotate(angle).translate(x, float(self._height(x))) + ax.transData
            ax.add_patch(Rectangle((-0.06, 0.025), 0.12, 0.06, transform=pose, color="teal"))
            for wheel in (-0.035, 0.035):
                ax.add_patch(Circle((wheel, 0.025), 0.024, transform=pose, color="black"))

        return render_frame(self, mode, (600, 400), draw)
