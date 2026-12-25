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

import jax
import jax.numpy as jnp
import numpy as np
from gym import spaces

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

        self.low_state = np.array([self.min_position, -self.max_speed], dtype=np.float32)
        self.high_state = np.array([self.max_position, self.max_speed], dtype=np.float32)

        self.action_space = spaces.Box(
            low=self.min_action, high=self.max_action, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=self.low_state, high=self.high_state, dtype=np.float32
        )
        self.nsamples = 0
        self.viewer = None

        def _dynamics(state, action):
            action = jnp.asarray(action).reshape(())
            position = state[0]
            velocity = state[1]

            force = jnp.minimum(jnp.maximum(action, self.min_action), self.max_action)

            velocity += force * self.power - 0.0025 * jnp.cos(3 * position)
            velocity = jnp.clip(velocity, -self.max_speed, self.max_speed)

            position += velocity
            position = jnp.clip(position, self.min_position, self.max_position)
            reset_velocity = (position == self.min_position) & (velocity < 0)
            velocity = jnp.where(reset_velocity, 0.0, velocity)
            return jnp.reshape(jnp.array([position, velocity]), (2,))

        @jax.jit
        def c(x, u):
            # The goal bonus belongs to the transition that reaches the goal.
            position, velocity = _dynamics(x, u)
            done = (position >= self.goal_position) & (velocity >= self.goal_velocity)
            return -100.0 * done + 0.1 * jnp.sum(jnp.square(u))

        self.reward_fn = lambda x, u: -c(x, u)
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

        self.reset()

    def step(self, action):
        reward = self.reward_fn(self.state, action)
        self.state = self.dynamics(self.state, action)
        self.nsamples += 1
        done = (self.state[0] >= self.goal_position) & (self.state[1] >= self.goal_velocity)
        return self.state, reward, done, {}

    def reset(self):
        self.state = jnp.array(
            [jax.random.uniform(self.random.generate_key(), minval=-0.6, maxval=-0.4), 0]
        )
        return self.state

    def _height(self, xs):
        return jnp.sin(3 * xs) * 0.45 + 0.55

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
