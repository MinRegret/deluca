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
import inspect
import logging

import numpy as np

from deluca.core import Object, hessian, jacobian

try:
    from gym import Env as _GymEnv
except ModuleNotFoundError as exc:
    if exc.name != "gym":
        raise
    _GymEnv = object

GYM_ENVS = ("Acrobot", "CartPole", "MountainCar", "Pendulum")
HAS_GYM = _GymEnv is not object
EnvRegistry = {}

logger = logging.getLogger(__name__)


def default_reward(state, action):
    return -(np.sum(np.square(state)) + np.sum(np.square(action)))


def _check_gym(name):
    if not HAS_GYM and name in GYM_ENVS:
        raise ImportError(
            f"{name} requires Gym. From the DeLuca checkout, run "
            "python -m pip install -e '.[environments]'"
        )


def make_env(cls, *args, **kwargs):
    if cls not in EnvRegistry:
        _check_gym(cls)
        raise ValueError(f"Env `{cls}` not found.")
    return EnvRegistry[cls](*args, **kwargs)


class Env(Object, _GymEnv):
    reward_range = (-float("inf"), float("inf"))
    action_space = None
    observation_space = None

    def __new__(cls, *args, **kwargs):
        """For avoiding super().__init__()"""
        obj = super().__new__(cls, *args, **kwargs)

        obj.__setattr__("reward_fn", default_reward)

        for kw, arg in kwargs.items():
            obj.__setattr__(kw, arg)

        return obj

    @classmethod
    def check_spaces(cls):
        if cls.action_space is None:
            raise AttributeError(f"Env `{cls.__name__}` missing action_space.")
        if cls.observation_space is None:
            raise AttributeError(f"Env `{cls.__name__}` missing observation_space.")

    @classmethod
    def __init_subclass__(cls, *args, **kwargs):
        """For avoiding a decorator for each subclass"""
        super().__init_subclass__(*args, **kwargs)
        if cls.__name__ not in EnvRegistry and not inspect.isabstract(cls):
            EnvRegistry[cls.__name__] = cls

    @property
    def observation(self):
        """
        NOTE: assume observations are fully observable
        """
        return self.state

    def reset(self):
        logger.warning(f"`reset` for agent `{self.name}` not implemented")

    def dynamics(self, state, action):
        return state

    def check_action(self, action):
        # TODO: Check performance penalty of this check
        if not self.action_space.contains(action):
            raise ValueError(f"Env `{self.name}` does not contain {action} in its action space.")

    def check_observation(self, observation):
        # TODO: Check performance penalty of this check
        if not self.observation_space.contains(observation):
            raise ValueError(
                f"Env `{self.name}` does not contain {self.state} in its observation space."
            )

    def step(self, action):
        reward = self.reward_fn(self.state, action)
        self.state = self.dynamics(self.state, action)

        return self.observation, reward, False, {}

    def jacobian(self, func, state, action):
        """Return the state and action derivatives, with any output axes first."""
        return (
            jacobian(lambda x: func(x, action), state),
            jacobian(lambda u: func(state, u), action),
        )

    def hessian(self, func, state, action):
        """Return ((Hxx, Hxu), (Hux, Huu)) for a smooth function of x and u."""
        x, u = np.asarray(state), np.asarray(action)

        def joint(z):
            return func(z[:x.size].reshape(x.shape), z[x.size:].reshape(u.shape))

        H = hessian(joint, np.concatenate((x.ravel(), u.ravel())))
        parts = [(slice(None, x.size), x.shape), (slice(x.size, None), u.shape)]
        return tuple(
            tuple(H[..., i, j].reshape(H.shape[:-2] + si + sj) for j, sj in parts)
            for i, si in parts
        )

    def close(self):
        if getattr(self, "viewer", None):
            self.viewer.close()
            self.viewer = None
