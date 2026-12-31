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
"""Shared object conventions and finite differences for smooth functions."""
import inspect
import pickle
from pathlib import Path

import numpy as np


def jacobian(func, x, *, rel_step=np.cbrt(np.finfo(float).eps)):
    """Centered differences with shape func(x).shape + x.shape.

    This also gives the gradient of a scalar function. Each coordinate's
    absolute step is rel_step times max(1, abs(x[i])).
    """
    x = np.asarray(x, dtype=float)
    columns = []
    for index in np.ndindex(x.shape):
        delta = np.zeros_like(x)
        h = rel_step * max(1.0, abs(x[index]))
        delta[index] = h
        columns.append((np.asarray(func(x + delta)) - np.asarray(func(x - delta))) / (2 * h))
    return np.stack(columns, axis=-1).reshape(columns[0].shape + x.shape)


def hessian(func, x):
    """Centered second derivatives of a scalar or array-valued function."""
    # A second derivative amplifies roundoff by 1/h². Balance this with
    # the O(h²) truncation error of the centered differences.
    step = np.finfo(float).eps ** 0.25
    return jacobian(lambda z: jacobian(func, z, rel_step=step), x, rel_step=step)


class Object:
    """Bind constructor arguments as fields before subclass initialization."""

    def __new__(cls, *args, **kwargs):
        obj = object.__new__(cls)
        # Pickle can call __new__ without supplying the constructor arguments.
        bound = inspect.signature(obj.__init__).bind_partial(*args, **kwargs)
        bound.apply_defaults()
        vars(obj).update(bound.arguments)
        return obj

    @property
    def name(self):
        return self.__class__.__name__

    @property
    def attrs(self):
        """Return the current data fields, excluding graphics and Gym spaces."""
        return {
            key: value for key, value in vars(self).items()
            if not key.endswith("_")
            and key not in ("viewer", "action_space", "observation_space")
            and not callable(value) and value is not None and not isinstance(value, str)
        }

    def __str__(self):
        return self.name

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path):
        """Load an object from a trusted pickle file."""
        with open(path, "rb") as file:
            return pickle.load(file)

    def throw(self, err, msg):
        raise err(f"Class {self.name}: {msg}")


# Historical import name.
JaxObject = Object
