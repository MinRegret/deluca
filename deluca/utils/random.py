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
"""Local, reproducible random streams backed by NumPy."""
import numpy as np

from deluca.core import Object


class Random(Object):
    """Sample from .rng or use generate_key() to start an independent stream."""

    def __init__(self, seed=0):
        self.set_key(seed)

    def set_key(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def get_key(self):
        return self.rng

    key = property(get_key, set_key)

    def generate_key(self):
        """Return a fresh generator, advancing the parent by one draw."""
        return np.random.default_rng(self.rng.integers(2**63, dtype=np.uint64))
