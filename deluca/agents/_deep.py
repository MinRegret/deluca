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
"""deluca.agents._deep"""
from numbers import Real

import numpy as np

from scipy.special import softmax

from deluca.agents.core import Agent
from deluca.utils import Random

# generic deep controller for 1-dimensional discrete non-negative action space
class Deep(Agent):
    """
    Episodic REINFORCE with a linear softmax policy.
    """

    def __init__(
        self,
        env_state_size,
        action_space,
        learning_rate: Real = 0.001,
        gamma: Real = 0.99,
        max_episode_length: int = 500,
        seed: int = 0,
    ) -> None:
        """
        Description: initializes the Deep agent

        Args:
            env (Env): a deluca environment
            learning_rate (Real):
            gamma (Real):
            max_episode_length (int):
            seed (int):

        Returns:
            None
        """
        self.env_state_size = int(env_state_size)
        self.action_space = np.asarray(action_space)
        self.max_episode_length = max_episode_length
        self.lr = learning_rate
        self.gamma = gamma

        self.random = Random(seed)
        self.reset()

    def reset(self) -> None:
        """
        Description: reset agent

        Args:
            None

        Returns:
            None
        """
        # Init weight
        self.W = self.random.rng.uniform(size=(self.env_state_size, len(self.action_space)))
        self.current_episode_length = 0
        self.current_episode_reward = 0
        self.episode_rewards = np.zeros(self.max_episode_length)
        self.episode_grads = np.zeros((self.max_episode_length, self.W.shape[0], self.W.shape[1]))

        self.state = np.zeros((self.env_state_size,))
        self.action_index = 0
        self.action = self.action_space[0]
        ones = np.ones((len(self.action_space),))
        self.probs = ones * 1/np.sum(ones)

    def policy(self, state: np.ndarray, w: np.ndarray) -> np.ndarray:
        """
        Description: Policy that maps state to action parameterized by w

        Args:
            state (np.ndarray):
            w (np.ndarray):
        """
        return softmax(np.dot(state, w))

    def softmax_grad(self, softmax: np.ndarray) -> np.ndarray:
        """
        Description: Vectorized softmax Jacobian

        Args:
            softmax (np.ndarray)
        """
        s = softmax.reshape(-1, 1)
        return np.diagflat(s) - np.dot(s, s.T)

    def __call__(self, state: np.ndarray):
        """
        Description: provide an action given a state

        Args:
            state (np.ndarray):

        Returns:
            np.ndarray: action to take
        """
        self.state = np.copy(state)
        self.probs = self.policy(state, self.W)
        self.action_index = self.random.rng.choice(len(self.action_space), p=self.probs)
        self.action = self.action_space[self.action_index]
        return self.action

    def feed(self, reward: Real) -> None:
        """
        Description: compute gradient and save with reward in memory for weight updates

        Args:
            reward (Real):

        Returns:
            None
        """
        # The score is indexed by category, even for labels such as [-1, 1].
        dlog = np.eye(len(self.action_space))[self.action_index] - self.probs
        grad = self.state.reshape(-1, 1) @ dlog.reshape(1, -1)

        self.episode_rewards[self.current_episode_length] = reward
        self.episode_grads[self.current_episode_length] = grad
        self.current_episode_length += 1

    def update(self) -> None:
        """
        Description: update weights

        Args:
            None

        Returns:
            None
        """
        # The score at each step is weighted by its discounted future return.
        future_return = 0.0
        for i in reversed(range(self.current_episode_length)):
            future_return = self.episode_rewards[i] + self.gamma * future_return
            self.W += self.lr * future_return * self.episode_grads[i]

        # reset episode length
        self.current_episode_length = 0
